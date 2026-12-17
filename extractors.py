"""
extractors.py

Turns PDF, DOCX, MP4 (and plain .txt reference files) into a list of text
"segments" with location metadata. Every segment looks like:

    {"text": "...", "page": 2, "start": None, "end": None}      # PDF / DOCX
    {"text": "...", "page": None, "start": 12.4, "end": 18.9}   # MP4 transcript

Bad files raise ExtractionError with a readable reason. The runner catches it,
logs a warning and moves on to the next file, so one broken upload never stops
the batch.
"""

import logging
import os
import re
import subprocess
import unicodedata

import numpy as np

logger = logging.getLogger(__name__)

# file extension -> modality used later in matching
SUPPORTED_TYPES = {
    ".pdf": "text",
    ".docx": "text",
    ".txt": "text",
    ".mp4": "audio",
}

SAMPLE_RATE = 16000          # Whisper expects 16 kHz mono audio
SILENCE_RMS_THRESHOLD = 0.001  # below this the audio is treated as silent


class ExtractionError(Exception):
    """Raised when a file cannot be turned into usable text."""


def normalize_text(text):
    """Basic cleanup: unicode normalisation, re-join hyphenated line breaks,
    collapse all whitespace to single spaces."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # "manage-\nment" -> "management"
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def check_not_empty(path):
    if os.path.getsize(path) == 0:
        raise ExtractionError("file is empty (0 bytes)")


# ---------------------------------------------------------------- PDF

def _line_key(line):
    # Replace digits so "Page 1 of 3" and "Page 2 of 3" become the same key
    return re.sub(r"\d+", "#", line.strip().lower())


def find_repeated_lines(pages_lines, edge_lines=3, min_page_ratio=0.5):
    """Find running headers/footers: lines near the top or bottom of a page
    that show up on at least half of the pages of the same PDF."""
    if len(pages_lines) < 2:
        return set()

    counts = {}
    for lines in pages_lines:
        edge = lines[:edge_lines] + lines[-edge_lines:]
        for key in set(_line_key(line) for line in edge):
            counts[key] = counts.get(key, 0) + 1

    min_pages = max(2, int(len(pages_lines) * min_page_ratio))
    return {key for key, count in counts.items() if count >= min_pages}


def extract_pdf(path):
    import pymupdf  # PyMuPDF

    check_not_empty(path)
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise ExtractionError(f"could not open PDF: {exc}")

    pages_lines = []
    for page in doc:
        lines = [line.strip() for line in page.get_text("text").splitlines()]
        pages_lines.append([line for line in lines if line])
    doc.close()

    repeated = find_repeated_lines(pages_lines)
    if repeated:
        logger.info("%s: stripping %d repeated header/footer line(s)",
                    os.path.basename(path), len(repeated))

    segments = []
    for page_num, lines in enumerate(pages_lines, start=1):
        kept = [line for line in lines if _line_key(line) not in repeated]
        text = normalize_text("\n".join(kept))
        if text:
            segments.append({"text": text, "page": page_num, "start": None, "end": None})

    if not segments:
        raise ExtractionError("no extractable text (scanned or image-only PDF?)")
    return segments


# ---------------------------------------------------------------- DOCX

def extract_docx(path):
    from docx import Document
    from docx.oxml.ns import qn

    check_not_empty(path)
    try:
        document = Document(path)
    except Exception as exc:
        raise ExtractionError(f"could not open DOCX: {exc}")

    # DOCX has no fixed pages (layout depends on the viewer). We count explicit
    # page breaks so a reviewer still gets a rough "page" reference.
    # document.paragraphs only covers the body, so Word headers/footers are
    # already excluded here.
    segments = []
    page = 1
    current = []
    for para in document.paragraphs:
        if para.text.strip():
            current.append(para.text)
        has_page_break = any(br.get(qn("w:type")) == "page"
                             for br in para._element.iter(qn("w:br")))
        if has_page_break:
            if current:
                segments.append({"text": normalize_text("\n".join(current)),
                                 "page": page, "start": None, "end": None})
            current = []
            page += 1

    # Table text is added to the last page we saw (simplification)
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                current.append(" | ".join(cells) + ".")

    if current:
        segments.append({"text": normalize_text("\n".join(current)),
                         "page": page, "start": None, "end": None})

    segments = [s for s in segments if s["text"]]
    if not segments:
        raise ExtractionError("document contains no text")
    return segments


# ---------------------------------------------------------------- TXT (reference corpus)

def extract_txt(path):
    check_not_empty(path)
    with open(path, encoding="utf-8", errors="replace") as f:
        text = normalize_text(f.read())
    if not text:
        raise ExtractionError("text file is blank")
    return [{"text": text, "page": None, "start": None, "end": None}]


# ---------------------------------------------------------------- MP4

def has_audio_stream(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "csv=p=0", path],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise ExtractionError(f"ffprobe could not read the file: {result.stderr.strip()[:200]}")
    return result.stdout.strip() != ""


def load_audio(path):
    """Decode the audio track to 16 kHz mono float32 using ffmpeg."""
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-i", path, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
         "-f", "f32le", "-"],
        capture_output=True,
    )
    if result.returncode != 0:
        raise ExtractionError("ffmpeg failed to decode the audio track")
    return np.frombuffer(result.stdout, dtype=np.float32)


class WhisperTranscriber:
    """Whisper through the Hugging Face transformers pipeline.
    Same OpenAI weights as the openai-whisper package, but downloaded from the
    HF hub, and it gives us segment timestamps directly."""

    def __init__(self, model_name="openai/whisper-base"):
        from transformers import pipeline

        logger.info("Loading ASR model %s", model_name)
        self.pipe = pipeline("automatic-speech-recognition", model=model_name, device="cpu")

    def transcribe(self, audio):
        output = self.pipe(
            {"raw": audio, "sampling_rate": SAMPLE_RATE},
            return_timestamps=True,
            chunk_length_s=30,
            generate_kwargs={"language": "en", "task": "transcribe"},
        )
        duration = len(audio) / SAMPLE_RATE
        segments = []
        for chunk in output.get("chunks", []):
            start, end = chunk["timestamp"]
            if end is None:  # last chunk sometimes has no end time
                end = duration
            text = normalize_text(chunk["text"])
            if text:
                segments.append({"text": text, "page": None,
                                 "start": float(start), "end": float(end)})
        return segments


def extract_mp4(path, get_transcriber):
    check_not_empty(path)
    if not has_audio_stream(path):
        raise ExtractionError("video has no audio track")

    audio = load_audio(path)
    if len(audio) == 0:
        raise ExtractionError("audio track decoded to zero samples")

    # Whisper tends to invent text ("Thank you.") on silence, so we check the
    # signal level ourselves before calling the model.
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < SILENCE_RMS_THRESHOLD:
        raise ExtractionError(f"audio track is silent (RMS={rms:.5f})")

    # the Whisper model is only loaded once we know there is real audio
    segments = get_transcriber().transcribe(audio)
    if not segments:
        raise ExtractionError("speech recognition returned no text")
    return segments


# ---------------------------------------------------------------- dispatcher

def extract_file(path, get_transcriber=None):
    """Extract one file. Always returns a dict and never raises, so the batch
    keeps going. status is "ok" or "failed"."""
    file_name = os.path.basename(path)
    ext = os.path.splitext(file_name)[1].lower()
    result = {
        "document_id": file_name,
        "path": path,
        "file_type": ext.lstrip("."),
        "modality": SUPPORTED_TYPES.get(ext),
        "segments": [],
        "status": "ok",
        "error": None,
    }

    try:
        if ext == ".pdf":
            result["segments"] = extract_pdf(path)
        elif ext == ".docx":
            result["segments"] = extract_docx(path)
        elif ext == ".txt":
            result["segments"] = extract_txt(path)
        elif ext == ".mp4":
            result["segments"] = extract_mp4(path, get_transcriber)
        else:
            raise ExtractionError(f"unsupported file type '{ext}'")
    except ExtractionError as exc:
        result["status"] = "failed"
        result["error"] = str(exc)
        logger.warning("Skipping %s: %s", file_name, exc)
    except Exception as exc:  # anything unexpected from a parser
        result["status"] = "failed"
        result["error"] = f"unexpected error: {type(exc).__name__}: {exc}"
        logger.exception("Unexpected error while reading %s", file_name)

    return result
