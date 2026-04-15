"""Generate the synthetic policy PDFs under data/policies/.

These are deliberately small, structured documents: numbered clauses, real
section headings, watermark on every page. Run this once after install:

    python scripts/generate_policies.py

The clause texts here are also the ground truth for tests/test_eval.py — keep
them in sync with data/eval/gold_qa.jsonl.
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib.colors import Color, black
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"

WATERMARK = Color(0.85, 0.85, 0.85, alpha=0.4)


def _watermark(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica-Bold", 60)
    canvas.setFillColor(WATERMARK)
    canvas.translate(LETTER[0] / 2, LETTER[1] / 2)
    canvas.rotate(30)
    canvas.drawCentredString(0, 0, "NOT A REAL POLICY")
    canvas.restoreState()


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title", parent=base["Title"], fontSize=18, spaceAfter=18, textColor=black
        ),
        "h1": ParagraphStyle(
            "h1", parent=base["Heading1"], fontSize=13, spaceBefore=14, spaceAfter=6
        ),
        "body": ParagraphStyle(
            "body", parent=base["BodyText"], fontSize=10.5, leading=14, spaceAfter=4
        ),
    }


def _build(filename: str, title: str, sections: list[tuple[str, list[str]]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / filename
    doc = SimpleDocTemplate(
        str(path),
        pagesize=LETTER,
        leftMargin=0.9 * inch,
        rightMargin=0.9 * inch,
        topMargin=0.9 * inch,
        bottomMargin=0.9 * inch,
        title=title,
    )
    s = _styles()
    flow = [Paragraph(title, s["title"]), Spacer(1, 6)]
    # Force ~3 sections per page so chunking has multiple pages to demonstrate.
    for i, (heading, paragraphs) in enumerate(sections):
        flow.append(Paragraph(heading, s["h1"]))
        for p in paragraphs:
            flow.append(Paragraph(p, s["body"]))
        if (i + 1) % 3 == 0 and i != len(sections) - 1:
            flow.append(PageBreak())
    doc.build(flow, onFirstPage=_watermark, onLaterPages=_watermark)


AUTO = [
    (
        "1. Liability Coverage",
        [
            "We will pay damages for bodily injury or property damage for which any insured "
            "becomes legally responsible because of an auto accident, up to the limit of "
            "liability shown on the declarations page. Settlement of any claim or suit is at our discretion.",
        ],
    ),
    (
        "2. Collision Coverage",
        [
            "Collision coverage pays for direct and accidental loss to your covered auto caused "
            "by impact with another vehicle or object, or by upset of your covered auto, less the "
            "applicable deductible shown on the declarations page.",
        ],
    ),
    (
        "3. Comprehensive Coverage",
        [
            "Comprehensive coverage pays for direct and accidental loss to your covered auto from "
            "perils other than collision, including fire, theft, vandalism, falling objects, hail, "
            "and impact with an animal. Flood damage is included only if specifically endorsed; "
            "absent that endorsement, flood loss is not covered under this section.",
        ],
    ),
    (
        "4. Exclusions",
        [
            "Coverage does not apply to loss caused intentionally by an insured, to any vehicle "
            "used in organized racing or speed contests, to any vehicle used as a public or livery "
            "conveyance, or to loss arising from the operation of the vehicle for commercial delivery "
            "of goods unless a commercial endorsement is in force.",
        ],
    ),
    (
        "5. Deductibles",
        [
            "The deductible shown on the declarations page is applied separately to each covered "
            "loss. For collision claims the deductible is five hundred dollars; for comprehensive "
            "claims the deductible is two hundred and fifty dollars unless a different amount is "
            "elected at policy issuance.",
        ],
    ),
    (
        "6. Roadside Assistance",
        [
            "Roadside assistance covers towing to the nearest qualified repair facility up to one "
            "hundred miles, jump-starts, lockout service, and delivery of fuel sufficient to reach "
            "the nearest service station. Service is limited to four events per twelve-month period.",
        ],
    ),
    (
        "7. Rental Reimbursement",
        [
            "If your covered auto is disabled by a covered loss, we will reimburse the cost of a "
            "rental vehicle of similar class up to thirty-five dollars per day for a maximum of "
            "thirty days. Rental reimbursement begins on the day repairs are authorized.",
        ],
    ),
]

AUTO_ADDENDUM = [
    (
        "1. Rideshare Endorsement",
        [
            "When this endorsement is in force, liability and physical damage coverage extend to "
            "periods during which the covered auto is logged into a transportation network company "
            "application but has not yet accepted a passenger trip. Coverage does not apply once a "
            "passenger has entered the vehicle; the network company's commercial policy applies thereafter.",
        ],
    ),
    (
        "2. Glass Coverage Waiver",
        [
            "Repair or replacement of damaged windshield glass is covered with no deductible when "
            "the repair is performed by a network glass shop. Replacement at a non-network shop is "
            "subject to the comprehensive deductible shown on the declarations page.",
        ],
    ),
    (
        "3. New Car Replacement",
        [
            "If your covered auto is declared a total loss within the first two model years and "
            "before fifteen thousand miles of use, we will pay the cost to replace it with a new "
            "vehicle of the same make, model, and trim, less any applicable deductible.",
        ],
    ),
    (
        "4. Gap Coverage",
        [
            "Gap coverage pays the difference between the actual cash value of your covered auto "
            "at the time of total loss and the outstanding balance of the loan or lease, excluding "
            "any past-due payments, late fees, or extended warranty charges added after origination.",
        ],
    ),
]

HOME = [
    (
        "1. Dwelling Coverage",
        [
            "We cover direct physical loss to the dwelling on the residence premises shown on the "
            "declarations page, including structures attached to the dwelling, up to the dwelling "
            "limit of liability. Settlement is on a replacement-cost basis when the insured-to-value "
            "requirement is met at the time of loss.",
        ],
    ),
    (
        "2. Personal Property",
        [
            "Personal property owned or used by an insured is covered anywhere in the world, up to "
            "the personal property limit. Sub-limits apply: jewelry and watches are limited to one "
            "thousand five hundred dollars for theft losses, firearms to two thousand five hundred "
            "dollars, and business property on the residence premises to two thousand five hundred dollars.",
        ],
    ),
    (
        "3. Personal Liability",
        [
            "If a claim is made or a suit is brought against an insured for damages because of "
            "bodily injury or property damage caused by an occurrence to which this coverage applies, "
            "we will pay up to our limit of liability for the damages for which the insured is legally liable.",
        ],
    ),
    (
        "4. Loss of Use",
        [
            "When a covered loss makes the residence premises uninhabitable, we will pay the "
            "necessary increase in living expenses incurred so that the household can maintain its "
            "normal standard of living, for the shortest time required to repair or replace the "
            "premises, not to exceed twelve months.",
        ],
    ),
    (
        "5. Perils Insured Against",
        [
            "We insure against direct physical loss to the dwelling caused by fire or lightning, "
            "windstorm or hail, explosion, riot, aircraft, vehicles, smoke, vandalism, theft, "
            "falling objects, weight of ice or snow, accidental discharge of water from a plumbing "
            "system, and freezing of plumbing.",
        ],
    ),
    (
        "6. Exclusions",
        [
            "We do not cover loss caused directly or indirectly by flood, surface water, waves, "
            "tidal water, or overflow of any body of water; by earth movement including earthquake, "
            "landslide, or sinkhole; by neglect of the insured to use reasonable means to save and "
            "preserve property; or by intentional loss.",
        ],
    ),
    (
        "7. Deductibles",
        [
            "A flat deductible of one thousand dollars applies to each loss, except that a separate "
            "windstorm or hail deductible of two percent of the dwelling limit applies in counties "
            "designated as coastal on the declarations page.",
        ],
    ),
]

HEALTH = [
    (
        "1. Annual Deductible",
        [
            "The annual deductible is the amount the member must pay for covered services in a "
            "calendar year before the plan begins paying. The in-network deductible is one thousand "
            "five hundred dollars per individual and three thousand dollars per family. Preventive "
            "care services do not apply to the deductible.",
        ],
    ),
    (
        "2. Out-of-Pocket Maximum",
        [
            "The out-of-pocket maximum is the most a member will pay for covered in-network services "
            "in a calendar year. Once reached, the plan pays one hundred percent of the allowed amount "
            "for covered in-network services for the remainder of the year. The maximum is six "
            "thousand dollars per individual and twelve thousand dollars per family.",
        ],
    ),
    (
        "3. Preventive Care",
        [
            "Preventive care services received from in-network providers are covered at one hundred "
            "percent with no member cost share, including annual physicals, recommended immunizations, "
            "screenings included on the United States Preventive Services Task Force A and B list, "
            "and routine well-child visits.",
        ],
    ),
    (
        "4. Emergency Services",
        [
            "Emergency room services for the treatment of an emergency medical condition are covered "
            "regardless of network status. The member is responsible for a copayment of three hundred "
            "fifty dollars per emergency room visit; the copayment is waived if the member is admitted "
            "as an inpatient directly from the emergency room.",
        ],
    ),
    (
        "5. Prescription Drug Coverage",
        [
            "Prescription drugs are covered under a four-tier formulary. Tier one generics are "
            "subject to a ten dollar copay, tier two preferred brands to a thirty-five dollar copay, "
            "tier three non-preferred brands to a seventy dollar copay, and tier four specialty drugs "
            "to twenty percent coinsurance up to a maximum of two hundred fifty dollars per fill.",
        ],
    ),
    (
        "6. Mental Health Services",
        [
            "Outpatient mental health and substance use disorder services are covered on the same "
            "terms as outpatient medical services. Prior authorization is required for inpatient "
            "admissions and for partial hospitalization programs but is not required for routine "
            "outpatient therapy visits.",
        ],
    ),
    (
        "7. Exclusions",
        [
            "The plan does not cover services that are cosmetic in nature except as required to "
            "correct a congenital anomaly or to restore function following a covered accident or "
            "illness; experimental or investigational treatments; custodial care; or services "
            "provided by an immediate family member of the patient.",
        ],
    ),
]

LIFE = [
    (
        "1. Death Benefit",
        [
            "Upon receipt of due proof that the insured died while this policy was in force, we "
            "will pay the death benefit shown on the declarations page to the named beneficiary. "
            "Payment is made in a lump sum unless an alternative settlement option is elected by "
            "the beneficiary in writing.",
        ],
    ),
    (
        "2. Premium Schedule",
        [
            "Premiums are payable in advance for the term selected. The premium amount is level "
            "for the duration of the initial term shown on the declarations page. After the initial "
            "term, the policy may be renewed annually at attained-age rates without evidence of "
            "insurability through the policy anniversary nearest the insured's eightieth birthday.",
        ],
    ),
    (
        "3. Beneficiary Designation",
        [
            "The owner may change the beneficiary at any time during the lifetime of the insured "
            "by written notice satisfactory to us. The change takes effect on the date the notice "
            "is signed, subject to any payment made or action taken by us before the notice is recorded at our home office.",
        ],
    ),
    (
        "4. Suicide Clause",
        [
            "If the insured dies by suicide, while sane or insane, within two years from the policy "
            "issue date, our liability is limited to the return of premiums paid, less any policy "
            "loans and accrued interest. The two-year period restarts upon any reinstatement of the policy.",
        ],
    ),
    (
        "5. Conversion Privilege",
        [
            "At any time before the policy anniversary nearest the insured's seventieth birthday, "
            "and while the policy is in force, the owner may convert this policy to any permanent "
            "life insurance plan we then offer for conversions, without evidence of insurability, "
            "for a face amount up to the current death benefit.",
        ],
    ),
    (
        "6. Accelerated Death Benefit",
        [
            "If the insured is diagnosed with a terminal illness with a life expectancy of twelve "
            "months or less as certified by a licensed physician, the owner may request an advance "
            "of up to fifty percent of the death benefit, not to exceed two hundred fifty thousand "
            "dollars. The remaining death benefit is reduced accordingly.",
        ],
    ),
    (
        "7. Exclusions",
        [
            "We will not pay the death benefit if death results from war, declared or undeclared, "
            "or any act of war while the insured is serving in the military forces of any country "
            "at war; or from the insured's commission of, or attempt to commit, a felony.",
        ],
    ),
]


def main() -> None:
    _build("auto_personal_policy.pdf", "Personal Auto Policy", AUTO)
    _build("auto_endorsement_addendum.pdf", "Auto Policy Endorsements", AUTO_ADDENDUM)
    _build("home_owners_policy.pdf", "Homeowners Policy HO-3", HOME)
    _build("health_basic_plan.pdf", "Health Plan Summary of Benefits", HEALTH)
    _build("life_term_policy.pdf", "Term Life Insurance Policy", LIFE)
    print(f"Wrote 5 policies to {OUT_DIR}")


if __name__ == "__main__":
    main()
