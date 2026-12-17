"""
generate_sample_data.py

Builds the synthetic test set:
  ./sample_submissions/   15 files (6 PDF, 5 DOCX, 4 MP4) + dataset_manifest.json
  ./reference_corpus/     3 encyclopedia-style texts used as the "web" source

All case content is invented (fictional company "VoltRide"). The reference
texts are written for this project in an encyclopedia style; nothing is copied
from Wikipedia or any other source.

Needs: reportlab, python-docx, ffmpeg and espeak-ng (offline text-to-speech
for the video pitches).
"""

import json
import os
import shutil
import subprocess
import tempfile

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

OUT_DIR = "sample_submissions"
REF_DIR = "reference_corpus"

# ---------------------------------------------------------------------------
# Shared case prompt (~150 words). Pasted at the top of 8 submissions.
# ---------------------------------------------------------------------------
CASE_PROMPT = [
    "CASE PROMPT: VoltRide Urban Mobility Challenge 2026.",
    "VoltRide is a mid-sized electric scooter sharing company operating in four Indian "
    "cities with a fleet of 12,000 scooters.",
    "Over the last two quarters ridership has grown 18 percent, but operating margins have "
    "fallen from 9 percent to 3 percent because of battery replacement costs, vandalism, "
    "and rising permit fees.",
    "The board is considering three options: expanding to two new tier-2 cities, launching "
    "a premium subscription plan for daily commuters, or partnering with a metro rail "
    "operator for last-mile integration.",
    "Your team has been hired as external consultants.",
    "In no more than 1,500 words, analyse the company's current position, recommend one "
    "strategic option, and justify your recommendation using financial, operational, and "
    "customer evidence.",
    "Clearly state your assumptions.",
    "Submissions will be evaluated on clarity of reasoning, quality of evidence, and "
    "feasibility of the implementation plan.",
    "Cite any external sources you use.",
]
CASE_PROMPT_TEXT = " ".join(CASE_PROMPT)

# submission_14 pasted a slightly edited version (US spelling, no comma in 1500)
CASE_PROMPT_VARIANT = CASE_PROMPT_TEXT.replace("1,500 words, analyse", "1500 words, analyze")

# ---------------------------------------------------------------------------
# Passages that are deliberately reused between files
# ---------------------------------------------------------------------------
COPIED_PARA_03 = (
    "Tier-2 cities offer a structural cost advantage that the current metro markets cannot "
    "match. Permit fees in Indore are roughly one third of what VoltRide pays in Bengaluru, "
    "warehouse rent for charging depots is cheaper, and local municipal bodies are actively "
    "looking for clean mobility partners to meet their smart city targets. Because traffic "
    "density is lower, the average trip is shorter and faster, so each scooter can complete "
    "more rides per battery charge. We estimate that a scooter in a tier-2 city would "
    "generate 22 rides per charge cycle compared with 16 in the existing markets. Combined "
    "with lower vandalism reported by other operators in these cities, this could bring the "
    "contribution margin per scooter to around 14 percent within the first year."
)

SPOKEN_PARA_06 = (
    "Battery replacement is the single biggest cost line, and most of it is avoidable. Our "
    "analysis of the fleet data shows that batteries charged above ninety percent every night "
    "wear out almost twice as fast. By capping the charge at eighty percent and swapping packs "
    "before they fall below twenty percent, VoltRide could extend battery life from fourteen "
    "months to about two years."
)

REF_BATTERY = [
    "Lithium-ion battery degradation",
    "Lithium-ion batteries lose capacity gradually over repeated charge and discharge cycles. "
    "The main mechanisms are the growth of the solid electrolyte interphase layer on the anode, "
    "loss of active lithium, and mechanical stress in electrode particles. Degradation is "
    "strongly influenced by temperature, depth of discharge, and the state of charge at which "
    "the battery is stored.",
    "Batteries kept at a high state of charge, particularly above 90 percent, experience faster "
    "calendar ageing because the high cell voltage accelerates side reactions in the "
    "electrolyte. For this reason many fleet operators limit the upper charge level to around "
    "80 percent for vehicles that are used daily.",
    "High ambient temperatures roughly double the rate of capacity fade for every ten degree "
    "Celsius increase above room temperature. In hot climates, shaded parking and active "
    "cooling during fast charging can noticeably extend service life.",
    "Deep discharges below 20 percent also increase wear. Shallow cycling, in which the battery "
    "is kept between 20 and 80 percent, can multiply the number of usable cycles several times "
    "compared with full cycles. A battery is usually considered to have reached end of life for "
    "vehicle use when it retains about 70 to 80 percent of its original capacity.",
]

REF_MICROMOBILITY = [
    "Shared micromobility",
    "Shared micromobility refers to short-term rental of small, lightweight vehicles such as "
    "bicycles and electric kick scooters, usually unlocked through a smartphone app. Dockless "
    "electric scooter services spread rapidly from 2017 onwards, first in the United States and "
    "then in Europe and Asia.",
    "Operators typically charge an unlock fee plus a per-minute rate. Fleet costs are dominated "
    "by vehicle depreciation, battery replacement, charging logistics and repairs. Early "
    "scooter models often lasted only a few months on the street, which made unit economics "
    "difficult.",
    "City governments regulate the sector through permits, fleet caps and designated parking "
    "zones. Vandalism and improper parking on footpaths are common complaints, and several "
    "cities have introduced fines or geofenced no-parking areas in response.",
    "Integration with public transport is often cited as the strongest use case. Studies of "
    "rider behaviour find that a large share of trips start or end near rail stations, where "
    "scooters fill the gap between the station and the final destination.",
]

REF_SUBSCRIPTION = [
    "Subscription pricing",
    "Subscription pricing is a business model in which customers pay a recurring fee, usually "
    "monthly or yearly, for continued access to a product or service. It is common in "
    "software, media streaming and, more recently, transport services.",
    "The main advantage for the seller is predictable recurring revenue, which investors "
    "usually value at a higher multiple than one-off sales. Subscriptions can also reduce "
    "customer churn, since a customer who has prepaid has an incentive to keep using the "
    "service.",
    "A known risk is adverse selection: the heaviest users are the most likely to subscribe, "
    "which can push the cost of serving subscribers above the fee. Providers often respond with "
    "usage caps, tiered plans or fair-use policies.",
]

# ---------------------------------------------------------------------------
# Submission content
# ---------------------------------------------------------------------------
SUB_01 = [
    "Recommendation: launch the VoltRide Commuter Pass.",
    "We think the subscription plan is the safest bet because it fixes the revenue problem "
    "without adding new fleet costs. Right now a typical commuter rides twice a day and pays per "
    "minute, which means VoltRide earns roughly Rs 60 per day from them but has no guarantee "
    "they come back tomorrow. A monthly pass priced at Rs 999 locks in about Rs 33 a day. That "
    "sounds lower, but our survey of 40 riders at two metro stations in Pune showed that 27 of "
    "them would ride more often with a flat pass, mostly for short trips they currently walk.",
    "The bigger point is predictability. Battery swaps can be scheduled around known commuter "
    "routes when you know who is riding and when. We assumed a 12 percent cut in swap trips "
    "because vans could follow fixed morning and evening loops instead of chasing random demand.",
    "Risks: heavy users could abuse the pass. We'd cap it at 60 minutes a day and charge per "
    "minute after that. We also don't know how price-sensitive students are, so we'd pilot in "
    "one city for three months before rolling out.",
    "Expected impact: if 15 percent of regular riders switch, monthly recurring revenue goes up "
    "by around Rs 1.1 crore, and margins move back towards 6 percent by the end of the year.",
]

SUB_02 = [
    "We recommend the metro rail partnership. Our reasoning is mostly operational. VoltRide's "
    "margin problem isn't demand, it's cost per ride, and the metro deal attacks cost directly.",
    "First, parking. Scooters left outside metro stations in designated bays get vandalised far "
    "less than ones dumped on footpaths. Hyderabad Metro already offers bays to bicycle "
    "operators for a nominal fee, so the precedent exists. Second, charging. Stations have grid "
    "connections and security guards around the clock. If VoltRide installs swap cabinets at 20 "
    "stations, field staff stop driving vans across the city at night.",
    "Third, ticketing. A single QR code for train plus scooter removes a step for the user. In "
    "our interviews, three of the five daily metro users we spoke to said the walk from the "
    "station to the office was the worst part of their commute.",
    "What could go wrong: government partners are slow. Approvals could take a year, and "
    "revenue sharing might eat into the gains. We'd negotiate a pilot at five stations first, "
    "with a fixed bay rent instead of a revenue share, and only expand after six months of data.",
]

SUB_03_PAGE1 = [
    "Our recommendation is to expand into Indore and Coimbatore before doing anything else.",
    "The existing four cities are crowded. Two well-funded competitors entered Bengaluru last "
    "year, and price wars there have pushed the average fare down by about 11 percent. Fighting "
    "for share in saturated markets is what is eating the margin, not the business model itself.",
    "We screened eight tier-2 cities on population density, college and office clusters, road "
    "quality and the attitude of the municipal corporation. Indore scored highest because of "
    "its compact centre and strong civic cleanliness programme, and Coimbatore came second "
    "thanks to a large student population and flat terrain.",
]
SUB_03_PAGE2 = [
    COPIED_PARA_03,
    "The main risk is that demand is unproven. We would start with 800 scooters per city, "
    "measure rides per scooter weekly, and move scooters back to existing markets if "
    "utilisation stays below eight rides a day after four months.",
]

SUB_04_PAGE1 = [
    "Having compared all three options, our team believes geographic expansion gives VoltRide "
    "the best return. Subscriptions mainly reshuffle revenue from the same riders, and a metro "
    "deal depends on slow public approvals that VoltRide cannot control.",
]
SUB_04_PAGE2 = [
    COPIED_PARA_03,
    "To execute this, VoltRide should hire a local operations manager in each city three months "
    "before launch, sign depot leases early, and run a student ambassador campaign during the "
    "first semester.",
]

SUB_06_PAGE1 = [
    "Before choosing any growth option, VoltRide needs to fix its unit economics. Expanding a "
    "business that loses money on every scooter only multiplies the loss.",
    "We looked at the cost structure described in the case. Revenue per ride is healthy, but "
    "three cost lines have grown faster than ridership: battery replacement, repairs after "
    "vandalism, and the night-time van operations used to collect and swap batteries. Together "
    "they explain almost all of the six point drop in operating margin.",
    "Our recommendation is therefore a cost programme first, followed by the metro partnership "
    "in year two once the fleet is profitable at the scooter level.",
]
SUB_06_PAGE2 = [
    SPOKEN_PARA_06,
    "For vandalism, every scooter already has GPS and a speaker. Triggering a loud alarm when a "
    "parked scooter is lifted or tipped, and banning riders whose trips end with damage, has cut "
    "repair tickets by a third for operators in other markets. These two changes need very "
    "little capital and can be rolled out within one quarter.",
]

SUB_07 = [
    "We back the premium subscription plan, and our argument rests on retention rather than "
    "pricing.",
    "Acquiring a new rider through referral credits and app-store ads costs VoltRide about Rs "
    "250, yet half of new riders stop using the service within a month. A subscriber who has "
    "already paid for the month has a strong reason to keep riding, which turns occasional users "
    "into habitual ones.",
    "Subscriptions also create a direct relationship with the customer. Once riders sign up with "
    "their office email, VoltRide can sell corporate packages to employers, who increasingly "
    "offer commute benefits to staff returning to offices.",
    "Finally, a subscriber base gives the company leverage with investors. Recurring revenue is "
    "valued far more highly than pay-per-ride income because it is easier to forecast.",
    "The main weakness of this plan is that it does not reduce operating costs on its own, so it "
    "should be paired with a stricter battery maintenance schedule.",
]

# Same arguments as SUB_07, reworded sentence by sentence
SUB_08 = [
    "Our team supports introducing the premium subscription, mainly because it keeps customers "
    "coming back, not because of the price point.",
    "Bringing in a fresh user via referral bonuses and app store advertising costs the company "
    "close to 250 rupees, but around fifty percent of these newcomers abandon the app inside "
    "thirty days. Someone who has prepaid for a whole month is motivated to continue using the "
    "scooters, so casual riders gradually become regular ones.",
    "A subscription model also lets VoltRide build a one-to-one link with its users. When people "
    "register using their work email address, the firm can pitch bulk commuting plans to "
    "companies, many of which now provide travel perks for employees coming back to the office.",
    "Lastly, having subscribers strengthens the firm's position with investors, since "
    "predictable monthly income is valued much more than per-trip earnings, which are hard to "
    "predict.",
    "The weak spot of this proposal is that it doesn't lower running costs by itself, so it "
    "ought to be combined with a tighter maintenance routine for batteries.",
]

# Written by an LLM (Claude) in default assistant style, on purpose
SUB_09 = [
    "Strategic Recommendation for VoltRide: Embracing Sustainable Growth Through Last-Mile "
    "Integration",
    "In today's rapidly evolving urban mobility landscape, VoltRide stands at a critical "
    "juncture. While the company has demonstrated impressive ridership growth, declining "
    "operating margins highlight the need for a strategic approach that balances expansion with "
    "operational efficiency. After carefully evaluating the available options, we recommend that "
    "VoltRide pursue a strategic partnership with a metro rail operator for last-mile "
    "integration.",
    "Firstly, a metro partnership offers a unique opportunity to tap into a large and consistent "
    "customer base. Metro commuters represent a reliable source of daily demand, which can help "
    "stabilize revenue and improve fleet utilization. Moreover, integrating with existing public "
    "transportation infrastructure positions VoltRide as an essential component of the urban "
    "mobility ecosystem.",
    "Secondly, this partnership can significantly reduce operational costs. By utilizing "
    "designated parking and charging facilities at metro stations, VoltRide can minimize "
    "vandalism, streamline battery management, and reduce the logistical complexity of fleet "
    "rebalancing.",
    "Furthermore, the partnership aligns with broader sustainability goals. Governments and "
    "municipal bodies are increasingly prioritizing green transportation solutions, and a "
    "collaboration of this nature can enhance VoltRide's brand reputation while unlocking "
    "potential regulatory support.",
    "However, it is important to acknowledge potential challenges. Negotiating revenue-sharing "
    "agreements and navigating bureaucratic approval processes may require significant time and "
    "resources. To mitigate these risks, VoltRide should begin with a carefully designed pilot "
    "program, establish clear performance metrics, and scale the initiative based on data-driven "
    "insights.",
    "In conclusion, a strategic partnership with a metro rail operator represents the most "
    "balanced and sustainable path forward. By combining reliable demand with cost efficiencies, "
    "VoltRide can restore profitability while reinforcing its position as a leader in urban "
    "mobility.",
]

# Copies three paragraphs of the battery reference text with small edits
SUB_10 = [
    "VoltRide's margin problem is really a battery problem, so our recommendation is to fix "
    "battery handling before spending money on any of the three growth options.",
    "Batteries kept at a high state of charge, particularly above 90 percent, experience faster "
    "calendar ageing because the high cell voltage accelerates side reactions in the "
    "electrolyte. For this reason many fleet operators limit the upper charge level to around "
    "80 percent for vehicles that are used daily.",
    "High ambient temperatures roughly double the rate of capacity fade for every ten degree "
    "Celsius increase above room temperature. In hot Indian cities, shaded parking and active "
    "cooling during fast charging can noticeably extend service life.",
    "Deep discharges below 20 percent also increase wear. Shallow cycling, where the battery is "
    "kept between 20 and 80 percent, can multiply the number of usable cycles several times "
    "compared with full cycles.",
    "If VoltRide follows these practices across the fleet, we expect battery spend to fall by "
    "roughly a third, which on its own would recover about two points of operating margin.",
]

SUB_14_PAGE1 = [
    "We recommend a phased tier-2 expansion, starting with Nagpur only and adding a second city "
    "after one year if the first one works.",
    "Our view is that launching two cities at once doubles the execution risk for a company that "
    "is already under margin pressure. Nagpur has wide roads, a new metro line that is still "
    "short on feeder services, and a state government that announced an electric vehicle "
    "subsidy in its last budget.",
]
SUB_14_TABLE = [
    ["Option", "Upfront cost", "Payback", "Main risk"],
    ["Tier-2 expansion (1 city)", "Rs 9 crore", "20 months", "Unproven demand"],
    ["Commuter subscription", "Rs 2 crore", "12 months", "Heavy-user abuse"],
    ["Metro partnership", "Rs 5 crore", "30 months", "Slow approvals"],
]
SUB_14_PAGE2 = [
    "The table shows why we did not pick the cheapest option. A subscription pays back fast but "
    "does not grow the rider base, while a single new city gives VoltRide a second engine of "
    "growth at a cost the balance sheet can carry.",
    "For the first six months we would track three numbers every week: rides per scooter per "
    "day, repair tickets per hundred scooters, and the share of rides that start within 300 "
    "metres of a metro station. If rides per scooter stay above seven, we would commit to the "
    "second city.",
]

PITCH_05_SPEECH = "Hi, we are team Nova, and here is our main finding. " + SPOKEN_PARA_06

PITCH_13_SPEECH = (
    "Hello, we are team Delta. Our pitch is simple. VoltRide should stop competing on price and "
    "start competing on reliability. Riders tell us the worst moment is walking to a scooter "
    "that shows a full charge in the app but turns out to be dead. We would add a live battery "
    "health check before every ride, and refund the unlock fee automatically if the scooter "
    "fails. Trust is what brings riders back."
)


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------
def write_pdf(path, pages, running_header=None, table=None):
    """pages: list of pages, each a list of paragraph strings."""
    styles = getSampleStyleSheet()
    story = []
    for page_num, paragraphs in enumerate(pages):
        if page_num > 0:
            story.append(PageBreak())
        for text in paragraphs:
            story.append(Paragraph(text, styles["BodyText"]))
            story.append(Spacer(1, 0.3 * cm))
        if table and page_num == 0:
            t = Table(table)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, "grey"),
                                   ("BACKGROUND", (0, 0), (-1, 0), "#dddddd")]))
            story.append(t)

    total_pages = len(pages)

    def decorate(canvas, doc):
        if not running_header:
            return
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawString(2 * cm, A4[1] - 1.2 * cm, running_header)
        canvas.drawString(2 * cm, 1.2 * cm, f"Page {doc.page} of {total_pages}")
        canvas.restoreState()

    doc = SimpleDocTemplate(path, pagesize=A4)
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)


def write_docx(path, pages):
    document = Document()
    for page_num, paragraphs in enumerate(pages):
        if page_num > 0:
            document.add_page_break()
        for text in paragraphs:
            document.add_paragraph(text)
    document.save(path)


def write_txt(path, paragraphs):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(paragraphs) + "\n")


def run(cmd):
    subprocess.run(cmd, check=True, capture_output=True)


def write_spoken_mp4(path, speech):
    """espeak-ng -> wav, then a plain coloured video with that audio track."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "speech.wav")
        run(["espeak-ng", "-v", "en-us", "-s", "150", "-w", wav, speech])
        run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=navy:s=640x360:r=10",
             "-i", wav, "-shortest", "-c:v", "libx264", "-tune", "stillimage",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", path])


def write_silent_mp4(path, seconds=12):
    run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=640x360:r=10",
         "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", str(seconds),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", path])


def write_no_audio_mp4(path, seconds=10):
    run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=gray:s=640x360:r=10",
         "-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p", path])


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------
MANIFEST = {
    "description": "Synthetic VoltRide case-competition submissions with known relationships.",
    "case_prompt_files": ["submission_01.pdf", "submission_02.docx", "submission_03.pdf",
                          "submission_04.docx", "submission_06.pdf", "submission_07.docx",
                          "submission_08.docx", "submission_14.pdf"],
    "plagiarism_pairs": [
        {"files": ["submission_03.pdf", "submission_04.docx"], "type": "exact_copy",
         "note": "submission_04 page 2 copies a 120-word paragraph from submission_03 page 2"},
        {"files": ["pitch_05.mp4", "submission_06.pdf"], "type": "cross_modal",
         "note": "the video reads submission_06 page 2, first paragraph, word for word"},
        {"files": ["submission_07.docx", "submission_08.docx"], "type": "paraphrase",
         "note": "submission_08 rewrites every sentence of submission_07 with new wording"},
    ],
    "external_copies": [
        {"file": "submission_10.docx", "source": "lithium_ion_battery_degradation.txt",
         "note": "three reference paragraphs copied with small edits"},
    ],
    "files": [
        {"file": "submission_01.pdf", "category": "original", "ai_generated": False,
         "expected_status": "ok", "note": "case prompt + original subscription analysis"},
        {"file": "submission_02.docx", "category": "original", "ai_generated": False,
         "expected_status": "ok", "note": "case prompt + original metro analysis"},
        {"file": "submission_03.pdf", "category": "copy_source", "ai_generated": False,
         "expected_status": "ok", "note": "2 pages; page 2 paragraph copied by submission_04"},
        {"file": "submission_04.docx", "category": "exact_copy", "ai_generated": False,
         "expected_status": "ok", "note": "page break before the copied paragraph"},
        {"file": "pitch_05.mp4", "category": "cross_modal_copy", "ai_generated": False,
         "expected_status": "ok", "note": "~25 s TTS speech reading submission_06 page 2"},
        {"file": "submission_06.pdf", "category": "copy_source", "ai_generated": False,
         "expected_status": "ok", "note": "2 pages; source of the spoken paragraph"},
        {"file": "submission_07.docx", "category": "paraphrase_source", "ai_generated": False,
         "expected_status": "ok", "note": "original retention argument"},
        {"file": "submission_08.docx", "category": "paraphrase", "ai_generated": False,
         "expected_status": "ok", "note": "reworded version of submission_07"},
        {"file": "submission_09.pdf", "category": "ai_generated", "ai_generated": True,
         "expected_status": "ok", "note": "LLM-style essay on the metro option, no case prompt"},
        {"file": "submission_10.docx", "category": "external_copy", "ai_generated": False,
         "expected_status": "ok", "note": "copies the battery reference text"},
        {"file": "submission_11.pdf", "category": "corrupted", "ai_generated": False,
         "expected_status": "failed", "note": "0-byte PDF"},
        {"file": "pitch_12.mp4", "category": "corrupted", "ai_generated": False,
         "expected_status": "failed", "note": "12 s video with a silent audio track"},
        {"file": "pitch_13.mp4", "category": "original", "ai_generated": False,
         "expected_status": "ok", "note": "original spoken pitch"},
        {"file": "submission_14.pdf", "category": "original", "ai_generated": False,
         "expected_status": "ok",
         "note": "heavily formatted: running header/footer, table, edited copy of case prompt"},
        {"file": "pitch_15.mp4", "category": "corrupted", "ai_generated": False,
         "expected_status": "failed", "note": "video with no audio stream at all"},
    ],
}


def main():
    for tool in ("ffmpeg", "espeak-ng"):
        if shutil.which(tool) is None:
            raise SystemExit(f"'{tool}' not found on PATH; install it first (see README)")

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(REF_DIR, exist_ok=True)

    def out(name):
        return os.path.join(OUT_DIR, name)

    header = [CASE_PROMPT_TEXT]

    write_pdf(out("submission_01.pdf"), [header + SUB_01])
    write_docx(out("submission_02.docx"), [header + SUB_02])
    write_pdf(out("submission_03.pdf"), [header + SUB_03_PAGE1, SUB_03_PAGE2])
    write_docx(out("submission_04.docx"), [header + SUB_04_PAGE1, SUB_04_PAGE2])
    write_spoken_mp4(out("pitch_05.mp4"), PITCH_05_SPEECH)
    write_pdf(out("submission_06.pdf"), [header + SUB_06_PAGE1, SUB_06_PAGE2])
    write_docx(out("submission_07.docx"), [header + SUB_07])
    write_docx(out("submission_08.docx"), [header + SUB_08])
    write_pdf(out("submission_09.pdf"), [SUB_09])
    write_docx(out("submission_10.docx"), [SUB_10])
    open(out("submission_11.pdf"), "wb").close()            # 0-byte file
    write_silent_mp4(out("pitch_12.mp4"))
    write_spoken_mp4(out("pitch_13.mp4"), PITCH_13_SPEECH)
    write_pdf(out("submission_14.pdf"), [[CASE_PROMPT_VARIANT] + SUB_14_PAGE1, SUB_14_PAGE2],
              running_header="Team Orion | VoltRide Strategy Challenge 2026 | Confidential",
              table=SUB_14_TABLE)
    write_no_audio_mp4(out("pitch_15.mp4"))

    with open(out("dataset_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(MANIFEST, f, indent=2)

    write_txt(os.path.join(REF_DIR, "lithium_ion_battery_degradation.txt"), REF_BATTERY)
    write_txt(os.path.join(REF_DIR, "shared_micromobility.txt"), REF_MICROMOBILITY)
    write_txt(os.path.join(REF_DIR, "subscription_pricing.txt"), REF_SUBSCRIPTION)

    print(f"Case prompt length: {len(CASE_PROMPT_TEXT.split())} words")
    print(f"Wrote {len(MANIFEST['files'])} submissions to {OUT_DIR}/ "
          f"and 3 reference texts to {REF_DIR}/")


if __name__ == "__main__":
    main()
