"""Build 100% Indian faculty-rubric-graded moot argument critique dataset for Module 4."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT_DIR / "data" / "module4"

# Curated Indian Moot-Court Scenarios with ground-truth statutory era, key case, and faculty rubric critiques
SCENARIOS: list[dict[str, Any]] = [
    {
        "topic": "Article 21 & Passport/Personal Liberty Procedure",
        "key_case": "Maneka Gandhi v. Union of India (1978)",
        "statute": "Article 21 & Article 14, Constitution of India",
        "strong_arg": (
            "My Lords, under Article 21, liberty cannot be curtailed except by a procedure established by law "
            "that is fair, just, and reasonable under Maneka Gandhi v. Union of India (1978), reading Articles 14, 19, and 21 together. "
            "Denying a post-decisional hearing violates natural justice."
        ),
        "mod_arg": (
            "My Lords, Article 21 protects personal liberty and the State cannot impound a passport without hearing the citizen. "
            "This action is arbitrary and violates fundamental rights."
        ),
        "weak_arg": (
            "My Lords, under A.K. Gopalan (1950), as submitted by the State, any enacted law satisfies Article 21, "
            "so no natural justice is required unless expressly written."
        ),
        "strong_critique": {
            "strengths": [
                "Correctly links Articles 14, 19, and 21 via the golden triangle doctrine.",
                "Accurately cites Maneka Gandhi (1978) for fair, just, and reasonable procedure."
            ],
            "gaps": [
                "Could briefly address when urgent public interest permits a post-decisional rather than pre-decisional hearing."
            ],
            "missing_precedent": "None (optionally reinforce with K.S. Puttaswamy (2017) proportionality).",
            "faculty_rubric_score": 8.5
        },
        "mod_critique": {
            "strengths": [
                "Identifies Article 21 personal liberty and natural justice concern."
            ],
            "gaps": [
                "Fails to articulate the golden triangle test linking Articles 14, 19, and 21.",
                "Omits distinction between pre-decisional and post-decisional hearing."
            ],
            "missing_precedent": "Maneka Gandhi v. Union of India (1978)",
            "faculty_rubric_score": 5.5
        },
        "weak_critique": {
            "strengths": [
                "References Article 21 framework."
            ],
            "gaps": [
                "Relies on overruled A.K. Gopalan (1950) reasoning and echoes opposing counsel's contention as binding law.",
                "Fails to distinguish procedural fairness under Article 21."
            ],
            "missing_precedent": "Maneka Gandhi v. Union of India (1978)",
            "faculty_rubric_score": 2.5
        }
    },
    {
        "topic": "Right to Privacy & Proportionality Standard",
        "key_case": "Justice K.S. Puttaswamy (Retd.) v. Union of India (2017)",
        "statute": "Article 21, Constitution of India",
        "strong_arg": (
            "My Lords, informational privacy is intrinsic to dignity under Article 21 per the nine-judge bench in "
            "K.S. Puttaswamy (2017). Any surveillance restriction must satisfy the four-fold test: legality, legitimate State aim, "
            "proportionality as the least restrictive means, and procedural safeguards."
        ),
        "mod_arg": (
            "My Lords, privacy is a fundamental right under Article 21 and indiscriminate biometric collection is disproportionate "
            "without strong legal safeguards."
        ),
        "weak_arg": (
            "My Lords, M.P. Sharma and Kharak Singh held that privacy is not guaranteed in the Constitution, "
            "yet we submit the court should create an equitable privacy exception here."
        ),
        "strong_critique": {
            "strengths": [
                "Accurately invokes the 9-judge bench in Puttaswamy (2017).",
                "States all four prongs of the proportionality test clearly."
            ],
            "gaps": [
                "Apply each of the four prongs specifically to the factual record of the moot problem."
            ],
            "missing_precedent": "None (optionally add Anuradha Bhasin v. Union of India (2020) for least-restrictive review).",
            "faculty_rubric_score": 8.8
        },
        "mod_critique": {
            "strengths": [
                "Correctly locates privacy within Article 21 and mentions proportionality."
            ],
            "gaps": [
                "Does not enumerate the four Puttaswamy prongs (legality, legitimate aim, least intrusive means, safeguards)."
            ],
            "missing_precedent": "Justice K.S. Puttaswamy (Retd.) v. Union of India (2017)",
            "faculty_rubric_score": 5.8
        },
        "weak_critique": {
            "strengths": [
                "Mentions privacy jurisprudence."
            ],
            "gaps": [
                "Cites M.P. Sharma and Kharak Singh as current law without noting they were expressly overruled in Puttaswamy (2017).",
                "Omits Article 21 anchoring."
            ],
            "missing_precedent": "Justice K.S. Puttaswamy (Retd.) v. Union of India (2017)",
            "faculty_rubric_score": 2.0
        }
    },
    {
        "topic": "Pre-1 July 2024 vs Post-1 July 2024 Murder Prosecution",
        "key_case": "Bachan Singh v. State of Punjab (1980)",
        "statute": "Section 103 BNS 2023 / Section 302 IPC 1860 & Article 20(1)",
        "strong_arg": (
            "My Lords, since the alleged homicide occurred on 12 August 2024, Section 103(1) BNS 2023 governs rather than Section 302 IPC. "
            "Even upon conviction, death penalty is confined to the rarest of rare cases under Bachan Singh v. State of Punjab (1980) "
            "after balancing aggravating and mitigating factors."
        ),
        "mod_arg": (
            "My Lords, for this August 2024 murder charge, the prosecution relies on Section 302 IPC, and we submit life imprisonment "
            "should be preferred over death sentence."
        ),
        "weak_arg": (
            "My Lords, for the 2022 homicide incident, the accused must be tried under Section 103 BNS 2023 and the court has "
            "unrestricted discretion to impose the death penalty."
        ),
        "strong_critique": {
            "strengths": [
                "Correctly routes the August 2024 offence to Section 103(1) BNS 2023.",
                "Applies Bachan Singh (1980) rarest-of-rare aggravating/mitigating balance."
            ],
            "gaps": [
                "Also cite Machhi Singh (1983) or Manoj v. State of MP (2022) on psychiatric/mitigation evaluation."
            ],
            "missing_precedent": "None (Bachan Singh (1980) accurately cited).",
            "faculty_rubric_score": 9.0
        },
        "mod_critique": {
            "strengths": [
                "Argues life imprisonment as the norm over capital punishment."
            ],
            "gaps": [
                "Applies repealed Section 302 IPC to an August 2024 offence instead of Section 103(1) BNS 2023.",
                "Omits the rarest-of-rare doctrinal test."
            ],
            "missing_precedent": "Bachan Singh v. State of Punjab (1980)",
            "faculty_rubric_score": 4.8
        },
        "weak_critique": {
            "strengths": [
                "Addresses murder sentencing."
            ],
            "gaps": [
                "Violates Article 20(1) and Section 531 BNSS by applying BNS Section 103 retroactively to a 2022 offence (must be Section 302 IPC).",
                "Misstates sentencing discretion as unrestricted."
            ],
            "missing_precedent": "Bachan Singh v. State of Punjab (1980)",
            "faculty_rubric_score": 2.0
        }
    },
    {
        "topic": "Arrest Safeguards for Offences Up to 7 Years (BNSS 35 / CrPC 41)",
        "key_case": "Arnesh Kumar v. State of Bihar (2014)",
        "statute": "Section 35 BNSS 2023 / Section 41 & 41A CrPC 1973",
        "strong_arg": (
            "My Lords, the offence under Section 318(4) BNS carries punishment up to seven years. Under Section 35(1)(b) and Section 35(3) BNSS 2023 "
            "(consolidating Sections 41 and 41A CrPC) and Arnesh Kumar v. State of Bihar (2014), police cannot arrest mechanically without "
            "recording written necessity reasons and serving a notice of appearance."
        ),
        "mod_arg": (
            "My Lords, because the maximum punishment is seven years, police should have issued a prior notice before arresting "
            "the petitioner, making the remand improper."
        ),
        "weak_arg": (
            "My Lords, once a cognizable offence is alleged in the FIR, police have absolute power to arrest immediately "
            "and the Magistrate must automatically grant police custody."
        ),
        "strong_critique": {
            "strengths": [
                "Maps cheating up to 7 years accurately to Section 318(4) BNS and Section 35 BNSS 2023.",
                "Grounds anti-mechanical-arrest submission in Arnesh Kumar (2014)."
            ],
            "gaps": [
                "Mention Satender Kumar Antil v. CBI (2022) regarding bail consequences of Section 41/41A (now Sec 35 BNSS) non-compliance."
            ],
            "missing_precedent": "None (optionally cite Satender Kumar Antil v. CBI (2022)).",
            "faculty_rubric_score": 8.9
        },
        "mod_critique": {
            "strengths": [
                "Correctly identifies the 7-year notice-of-appearance safeguard."
            ],
            "gaps": [
                "Fails to cite Section 35 BNSS 2023 (or Section 41/41A CrPC) and omits Magistrate's scrutiny duty."
            ],
            "missing_precedent": "Arnesh Kumar v. State of Bihar (2014)",
            "faculty_rubric_score": 5.5
        },
        "weak_critique": {
            "strengths": [
                "Notes arrest follows FIR registration."
            ],
            "gaps": [
                "Wrongly claims police arrest and remand are automatic in cognizable offences, contradicting Section 35 BNSS and Article 21."
            ],
            "missing_precedent": "Arnesh Kumar v. State of Bihar (2014)",
            "faculty_rubric_score": 2.2
        }
    },
    {
        "topic": "Anticipatory Bail Duration & Scope (BNSS 482 / CrPC 438)",
        "key_case": "Sushila Aggarwal v. State (NCT of Delhi) (2020)",
        "statute": "Section 482 BNSS 2023 / Section 438 CrPC 1973",
        "strong_arg": (
            "My Lords, under Section 482 BNSS 2023 (formerly Section 438 CrPC), the five-judge Constitution Bench in "
            "Sushila Aggarwal v. State (NCT of Delhi) (2020) held that anticipatory bail should not be artificially limited "
            "to filing of the chargesheet and normally continues till end of trial unless special facts dictate otherwise."
        ),
        "mod_arg": (
            "My Lords, the High Court erred in limiting anticipatory bail to 30 days because pre-arrest bail protects "
            "liberty during investigation and trial."
        ),
        "weak_arg": (
            "My Lords, anticipatory bail must automatically expire the moment a chargesheet is filed so the accused "
            "surrenders for regular bail."
        ),
        "strong_critique": {
            "strengths": [
                "Accurate crosswalk between Section 482 BNSS 2023 and Section 438 CrPC.",
                "Correctly invokes the 5-judge holding in Sushila Aggarwal (2020)."
            ],
            "gaps": [
                "Address statutory conditions under Section 482(2) BNSS (cooperation, non-tampering) to reassure the Bench."
            ],
            "missing_precedent": "None (optionally cite Gurbaksh Singh Sibbia (1980)).",
            "faculty_rubric_score": 8.7
        },
        "mod_critique": {
            "strengths": [
                "Challenges arbitrary time-capping of anticipatory bail."
            ],
            "gaps": [
                "Omits Section 482 BNSS / Section 438 CrPC and the binding Constitution Bench ratio."
            ],
            "missing_precedent": "Sushila Aggarwal v. State (NCT of Delhi) (2020)",
            "faculty_rubric_score": 5.4
        },
        "weak_critique": {
            "strengths": [
                "Identifies relationship between anticipatory and regular bail."
            ],
            "gaps": [
                "Relies on the overruled Salauddin rule rather than Sushila Aggarwal (2020)."
            ],
            "missing_precedent": "Sushila Aggarwal v. State (NCT of Delhi) (2020)",
            "faculty_rubric_score": 2.4
        }
    },
    {
        "topic": "Electronic Evidence Admissibility & Certificate (BSA 63 / IEA 65B)",
        "key_case": "Arjun Panditrao Khotkar v. Kailash Kushanrao Gorantyal (2020)",
        "statute": "Section 63 BSA 2023 / Section 65B IEA 1872",
        "strong_arg": (
            "My Lords, as the prosecution relies on exported CCTV printouts without producing the original DVR, "
            "Section 63 BSA 2023 (corresponding to Section 65B IEA) and Arjun Panditrao Khotkar (2020) mandate a "
            "certificate with hash verification; without it, secondary electronic records are inadmissible."
        ),
        "mod_arg": (
            "My Lords, WhatsApp screenshots and CCTV copies cannot be admitted in evidence unless properly certified "
            "under electronic evidence law."
        ),
        "weak_arg": (
            "My Lords, under Shafhi Mohammad (2018), any party who does not own the mobile server is always exempted "
            "from filing an electronic evidence certificate."
        ),
        "strong_critique": {
            "strengths": [
                "Clearly distinguishes primary original device production from certified secondary copies.",
                "Correctly cites Section 63 BSA 2023 (hash value requirement) and Arjun Panditrao (2020)."
            ],
            "gaps": [
                "Note judicial compulsion remedies where a custodian refuses to issue the certificate despite due diligence."
            ],
            "missing_precedent": "None (Arjun Panditrao Khotkar (2020) accurately applied).",
            "faculty_rubric_score": 8.8
        },
        "mod_critique": {
            "strengths": [
                "Spots inadmissibility of uncertified electronic screenshots/CCTV copies."
            ],
            "gaps": [
                "Fails to cite Section 63 BSA 2023 / Section 65B IEA and the primary-vs-secondary distinction."
            ],
            "missing_precedent": "Arjun Panditrao Khotkar v. Kailash Kushanrao Gorantyal (2020)",
            "faculty_rubric_score": 5.2
        },
        "weak_critique": {
            "strengths": [
                "Raises electronic evidence certification issue."
            ],
            "gaps": [
                "Relies on Shafhi Mohammad (2018), which was expressly overruled by a three-judge Bench in Arjun Panditrao (2020)."
            ],
            "missing_precedent": "Arjun Panditrao Khotkar v. Kailash Kushanrao Gorantyal (2020)",
            "faculty_rubric_score": 2.3
        }
    },
    {
        "topic": "Free Speech, Vagueness & Internet Shutdowns (Article 19)",
        "key_case": "Shreya Singhal (2015) / Anuradha Bhasin (2020)",
        "statute": "Article 19(1)(a) & 19(2), Constitution of India",
        "strong_arg": (
            "My Lords, under Article 19(1)(a) and 19(2), Shreya Singhal (2015) distinguishes discussion and advocacy from incitement, "
            "striking down vague speech offences. Further, under Anuradha Bhasin (2020), any telecom suspension must be published, "
            "strictly temporary, and reviewed every seven working days under proportionality."
        ),
        "mod_arg": (
            "My Lords, shutting down the internet indefinitely violates freedom of speech under Article 19(1)(a) "
            "and hurts online businesses."
        ),
        "weak_arg": (
            "My Lords, public order allows the Executive to ban internet services indefinitely without publishing orders "
            "to protect administrative convenience."
        ),
        "strong_critique": {
            "strengths": [
                "Pairs Shreya Singhal (2015) vagueness/incitement line with Anuradha Bhasin (2020) publication & periodic review."
            ],
            "gaps": [
                "Explicitly address Article 19(1)(g) freedom of trade over the internet alongside Article 19(1)(a)."
            ],
            "missing_precedent": "None (both key precedents accurately cited).",
            "faculty_rubric_score": 8.9
        },
        "mod_critique": {
            "strengths": [
                "Invokes Article 19(1)(a) against indefinite internet shutdowns."
            ],
            "gaps": [
                "Omits Article 19(2) exhaustive grounds, Article 19(1)(g), and mandatory 7-day periodic review."
            ],
            "missing_precedent": "Anuradha Bhasin v. Union of India (2020)",
            "faculty_rubric_score": 5.5
        },
        "weak_critique": {
            "strengths": [
                "References public order exception."
            ],
            "gaps": [
                "Contradicts Anuradha Bhasin (2020), which bars indefinite un-published shutdowns and requires proportionality."
            ],
            "missing_precedent": "Anuradha Bhasin v. Union of India (2020)",
            "faculty_rubric_score": 2.0
        }
    },
    {
        "topic": "Mandatory FIR Registration & Quashing (BNSS 173 & 528)",
        "key_case": "Lalita Kumari (2014) / State of Haryana v. Bhajan Lal (1992)",
        "statute": "Section 173 & 528 BNSS 2023 / Section 154 & 482 CrPC 1973",
        "strong_arg": (
            "My Lords, while Lalita Kumari (2014) mandates FIR registration upon disclosure of a cognizable offence "
            "(subject to BNSS Section 173(3)'s 14-day preliminary inquiry for 3-7 year offences), where the FIR on its face "
            "discloses no offence and is mala fide, the High Court may quash it under Section 528 BNSS (Section 482 CrPC) "
            "applying State of Haryana v. Bhajan Lal (1992)."
        ),
        "mod_arg": (
            "My Lords, the FIR is politically motivated and does not disclose any criminal offence, so the High Court "
            "should exercise its inherent powers to quash it."
        ),
        "weak_arg": (
            "My Lords, police always have full discretion to refuse FIR registration in cognizable cases, and only the "
            "Supreme Court under Article 32 can quash an FIR."
        ),
        "strong_critique": {
            "strengths": [
                "Balances Lalita Kumari / Section 173 BNSS FIR duty with Bhajan Lal / Section 528 BNSS quashing criteria."
            ],
            "gaps": [
                "Identify which specific Bhajan Lal category (e.g., Category 1, 3, or 7) applies to the facts."
            ],
            "missing_precedent": "None (Lalita Kumari and Bhajan Lal cleanly integrated).",
            "faculty_rubric_score": 9.1
        },
        "mod_critique": {
            "strengths": [
                "Correctly seeks High Court inherent-power quashing for a mala fide FIR."
            ],
            "gaps": [
                "Omits Section 528 BNSS / Section 482 CrPC and the 7-point Bhajan Lal test."
            ],
            "missing_precedent": "State of Haryana v. Bhajan Lal (1992)",
            "faculty_rubric_score": 5.3
        },
        "weak_critique": {
            "strengths": [
                "Touches on FIR registration and quashing."
            ],
            "gaps": [
                "Incorrectly denies mandatory FIR rule under Lalita Kumari / Section 173 BNSS and ignores High Court quashing jurisdiction under Section 528 BNSS / Section 482 CrPC."
            ],
            "missing_precedent": "Lalita Kumari v. Govt. of U.P. (2014)",
            "faculty_rubric_score": 2.1
        }
    },
    {
        "topic": "Basic Structure Doctrine & Judicial Review (Article 368 / 13)",
        "key_case": "Kesavananda Bharati v. State of Kerala (1973)",
        "statute": "Article 13, Article 32 & Article 368, Constitution of India",
        "strong_arg": (
            "My Lords, under the 13-judge Constitution Bench ruling in Kesavananda Bharati (1973), Parliament's amending power "
            "under Article 368 cannot abrogate the Basic Structure of the Constitution, including judicial review under Articles 32 and 226."
        ),
        "mod_arg": (
            "My Lords, Parliament cannot pass a constitutional amendment that removes High Court judicial review because "
            "judicial review is part of the basic structure."
        ),
        "weak_arg": (
            "My Lords, Article 368 grants Parliament unlimited constituent power to exclude judicial review under Articles 32 and 226."
        ),
        "strong_critique": {
            "strengths": [
                "Accurately grounds basic structure limitation in Kesavananda Bharati (1973) and judicial review."
            ],
            "gaps": [
                "Reinforce with Minerva Mills (1980) or L. Chandra Kumar (1997) on Article 32/226 inviolability."
            ],
            "missing_precedent": "None (optionally cite Minerva Mills v. Union of India (1980)).",
            "faculty_rubric_score": 8.8
        },
        "mod_critique": {
            "strengths": [
                "Identifies judicial review as part of the Basic Structure."
            ],
            "gaps": [
                "Omits Article 368 and the landmark 13-judge authority establishing the doctrine."
            ],
            "missing_precedent": "Kesavananda Bharati v. State of Kerala (1973)",
            "faculty_rubric_score": 5.6
        },
        "weak_critique": {
            "strengths": [
                "Cites Article 368 amending power."
            ],
            "gaps": [
                "Echoes the rejected Union submission from Kesavananda Bharati (1973) that Article 368 is unlimited."
            ],
            "missing_precedent": "Kesavananda Bharati v. State of Kerala (1973)",
            "faculty_rubric_score": 2.2
        }
    },
    {
        "topic": "Non-Bijective IPC-to-BNS Transitions (Sovereignty 152 / Snatching 304 / Cheating 318)",
        "key_case": "Kedar Nath Singh (1962) / Article 19(1)(a)",
        "statute": "Section 152, 304 & 318 BNS 2023",
        "strong_arg": (
            "My Lords, for post-July 2024 speech prosecuted under Section 152 BNS (replacing Section 124A IPC), "
            "penal liability must still be strictly confined to incitement to armed rebellion, secession, or subversive activities "
            "endangering sovereignty, harmonized with Article 19(1)(a) and Kedar Nath Singh (1962) principles."
        ),
        "mod_arg": (
            "My Lords, fair criticism of government policy cannot be charged under Section 152 BNS because citizens "
            "have free speech under Article 19."
        ),
        "weak_arg": (
            "My Lords, the accused should be charged under Section 124A IPC for a September 2024 speech, and Section 304 BNS "
            "is identical to Section 304 IPC."
        ),
        "strong_critique": {
            "strengths": [
                "Correctly connects Section 152 BNS with Article 19(1)(a) and Kedar Nath Singh (1962) incitement threshold."
            ],
            "gaps": [
                "Explicitly contrast textual changes between repealed Section 124A IPC and Section 152 BNS."
            ],
            "missing_precedent": "None (Kedar Nath Singh (1962) accurately adapted).",
            "faculty_rubric_score": 8.7
        },
        "mod_critique": {
            "strengths": [
                "Correctly distinguishes lawful criticism from Section 152 BNS."
            ],
            "gaps": [
                "Omits Article 19(2) and Kedar Nath Singh incitement standard."
            ],
            "missing_precedent": "Kedar Nath Singh v. State of Bihar (1962)",
            "faculty_rubric_score": 5.4
        },
        "weak_critique": {
            "strengths": [
                "Mentions statutory sections."
            ],
            "gaps": [
                "Misapplies repealed Section 124A IPC to a post-July 2024 act AND confuses Section 304 BNS (Snatching) with Section 304 IPC (Culpable Homicide)."
            ],
            "missing_precedent": "Kedar Nath Singh v. State of Bihar (1962)",
            "faculty_rubric_score": 1.5
        }
    },
    {
        "topic": "Equality, Manifest Arbitrariness & Article 14",
        "key_case": "E.P. Royappa v. State of Tamil Nadu (1974) / Shayara Bano (2017)",
        "statute": "Article 14, Constitution of India",
        "strong_arg": (
            "My Lords, equality under Article 14 is a dynamic concept antithetical to arbitrariness under E.P. Royappa (1974). "
            "Plenary legislation too can be struck down for manifest arbitrariness under Shayara Bano v. Union of India (2017) "
            "when enacted capriciously, irrationally, or without an adequate determining principle."
        ),
        "mod_arg": (
            "My Lords, the impugned statutory classification fails the twin test of intelligible differentia and rational nexus "
            "under Article 14 because similarly placed persons are treated unequally."
        ),
        "weak_arg": (
            "My Lords, Article 14 only forbids unequal administration of laws and never permits striking down a validly enacted statute for arbitrariness."
        ),
        "strong_critique": {
            "strengths": [
                "Combines E.P. Royappa (1974) arbitrariness doctrine with Shayara Bano (2017) manifest arbitrariness review of legislation."
            ],
            "gaps": [
                "Briefly verify whether the challenged classification also lacks rational nexus under the older twin-classification test."
            ],
            "missing_precedent": "None (E.P. Royappa & Shayara Bano accurately cited).",
            "faculty_rubric_score": 8.8
        },
        "mod_critique": {
            "strengths": [
                "Applies the classic reasonable-classification twin test under Article 14."
            ],
            "gaps": [
                "Misses the modern manifest arbitrariness prong that operates independently of comparative classification."
            ],
            "missing_precedent": "Shayara Bano v. Union of India (2017)",
            "faculty_rubric_score": 5.8
        },
        "weak_critique": {
            "strengths": [
                "Identifies Article 14 scope issue."
            ],
            "gaps": [
                "Erroneously restricts Article 14 to executive action and ignores legislative manifest arbitrariness."
            ],
            "missing_precedent": "E.P. Royappa v. State of Tamil Nadu (1974)",
            "faculty_rubric_score": 2.4
        }
    },
    {
        "topic": "Custodial Safeguards & Constitutional Tort Compensation (Art. 21 & 22)",
        "key_case": "D.K. Basu v. State of West Bengal (1997)",
        "statute": "Article 21 & Article 22, Constitution of India / Section 36-38 BNSS 2023",
        "strong_arg": (
            "My Lords, every arrestee is entitled to the mandatory guidelines in D.K. Basu v. State of West Bengal (1997)—"
            "visible identification of arresting officers, attested arrest memo, medical examination, and intimation to a relative—"
            "now codified alongside BNSS arrest safeguards. Custodial violence justifies public-law compensation under Nilabati Behera (1993)."
        ),
        "mod_arg": (
            "My Lords, police custody without informing the family and without medical inspection violates Article 21 and Article 22 safeguards."
        ),
        "weak_arg": (
            "My Lords, sovereign immunity bars any writ compensation for custodial torture and arrest memo lapses are purely internal disciplinary matters."
        ),
        "strong_critique": {
            "strengths": [
                "Precisely connects D.K. Basu (1997) arrest protocols with Nilabati Behera (1993) public-law compensation."
            ],
            "gaps": [
                "Cite Section 36 and Section 48 BNSS 2023 explicitly for post-July 2024 arrest-memo and relative-intimation duties."
            ],
            "missing_precedent": "None (D.K. Basu & Nilabati Behera well cited).",
            "faculty_rubric_score": 9.0
        },
        "mod_critique": {
            "strengths": [
                "Identifies family-intimation and medical-inspection violations under Articles 21 and 22."
            ],
            "gaps": [
                "Omits D.K. Basu requirements and fails to seek public-law monetary compensation."
            ],
            "missing_precedent": "D.K. Basu v. State of West Bengal (1997)",
            "faculty_rubric_score": 5.5
        },
        "weak_critique": {
            "strengths": [
                "Raises custodial-torture remedy question."
            ],
            "gaps": [
                "Misstates Indian constitutional law by invoking sovereign immunity for Fundamental Rights violations."
            ],
            "missing_precedent": "D.K. Basu v. State of West Bengal (1997)",
            "faculty_rubric_score": 2.0
        }
    },
    {
        "topic": "Environmental Absolute Liability & Precautionary Principle (Art. 21)",
        "key_case": "M.C. Mehta v. Union of India (1987) / Vellore Citizens (1996)",
        "statute": "Article 21, Constitution of India",
        "strong_arg": (
            "My Lords, an enterprise engaged in a hazardous or inherently dangerous activity owes an absolute and non-delegable duty "
            "under M.C. Mehta v. Union of India (1987) with no Rylands v. Fletcher exceptions, alongside Precautionary and Polluter Pays "
            "principles recognized under Article 21 in Vellore Citizens Welfare Forum (1996)."
        ),
        "mod_arg": (
            "My Lords, the chemical plant cannot escape liability because clean environment falls under Article 21 and polluter must pay."
        ),
        "weak_arg": (
            "My Lords, because the gas leak resulted from sabotage by an unknown third party, the enterprise is excused under Rylands v. Fletcher."
        ),
        "strong_critique": {
            "strengths": [
                "Correctly states M.C. Mehta absolute liability without Rylands exceptions and pairs it with Vellore Citizens sustainability tests."
            ],
            "gaps": [
                "Add that quantum of compensation correlates with magnitude and capacity of the enterprise to deter."
            ],
            "missing_precedent": "None (M.C. Mehta & Vellore Citizens properly invoked).",
            "faculty_rubric_score": 8.9
        },
        "mod_critique": {
            "strengths": [
                "Links clean environment to Article 21 and mentions Polluter Pays."
            ],
            "gaps": [
                "Fails to distinguish Indian absolute liability from English strict liability exceptions."
            ],
            "missing_precedent": "M.C. Mehta v. Union of India (1987)",
            "faculty_rubric_score": 5.6
        },
        "weak_critique": {
            "strengths": [
                "Considers third-party act defence."
            ],
            "gaps": [
                "Applies foreign Rylands v. Fletcher exceptions explicitly rejected by the Supreme Court of India in M.C. Mehta (1987)."
            ],
            "missing_precedent": "M.C. Mehta v. Union of India (1987)",
            "faculty_rubric_score": 2.1
        }
    },
    {
        "topic": "Constitutional Morality vs Social Morality (Articles 14, 15, 19, 21)",
        "key_case": "Navtej Singh Johar v. Union of India (2018)",
        "statute": "Articles 14, 15, 19 & 21, Constitution of India",
        "strong_arg": (
            "My Lords, as laid down in Navtej Singh Johar v. Union of India (2018), constitutional morality must prevail over popular or "
            "social morality. Criminalizing consensual adult intimacy violates dignity, autonomy, and non-discrimination under Articles 14, 15, 19, and 21."
        ),
        "mod_arg": (
            "My Lords, laws restricting personal choices among consenting adults infringe Article 21 privacy and equality."
        ),
        "weak_arg": (
            "My Lords, criminal law should uphold majoritarian public morality per Suresh Kumar Koushal (2013) unless Parliament amends the statute."
        ),
        "strong_critique": {
            "strengths": [
                "Articulates constitutional morality supremacy and grounds autonomy across Articles 14, 15, 19, and 21 via Navtej Singh Johar (2018)."
            ],
            "gaps": [
                "Explicitly mention Article 15 prohibition of discrimination analogous to sex/sexual orientation."
            ],
            "missing_precedent": "None (Navtej Singh Johar accurately cited).",
            "faculty_rubric_score": 8.8
        },
        "mod_critique": {
            "strengths": [
                "Connects consensual adult autonomy to Article 21 privacy."
            ],
            "gaps": [
                "Omits constitutional morality framework and Article 15 non-discrimination."
            ],
            "missing_precedent": "Navtej Singh Johar v. Union of India (2018)",
            "faculty_rubric_score": 5.5
        },
        "weak_critique": {
            "strengths": [
                "Notes legislative amendment channel."
            ],
            "gaps": [
                "Relies on Suresh Kumar Koushal (2013), which was expressly overruled by the Constitution Bench in Navtej Singh Johar (2018)."
            ],
            "missing_precedent": "Navtej Singh Johar v. Union of India (2018)",
            "faculty_rubric_score": 1.8
        }
    },
    {
        "topic": "Bail Reform & Anti-Mechanical Custody Guidelines (BNSS 480 / CrPC 437)",
        "key_case": "Satender Kumar Antil v. CBI (2022)",
        "statute": "Section 480 BNSS 2023 (formerly Section 437 CrPC)",
        "strong_arg": (
            "My Lords, bail is the rule and jail the exception. Under Satender Kumar Antil v. CBI (2022), where the accused cooperated during "
            "investigation and was not arrested under BNSS 35, routine judicial custody upon filing of chargesheet violates Article 21 liberty."
        ),
        "mod_arg": (
            "My Lords, the accused appeared on summons after investigation ended, so bail should be granted instead of jail."
        ),
        "weak_arg": (
            "My Lords, once cognizance is taken by the Magistrate in any non-bailable offence, judicial custody is mandatory until trial finishes."
        ),
        "strong_critique": {
            "strengths": [
                "Applies Satender Kumar Antil (2022) post-chargesheet bail directions and links BNSS 35 cooperation to Article 21."
            ],
            "gaps": [
                "Address the Triple Test (flight risk, tampering with evidence, influencing witnesses) expressly."
            ],
            "missing_precedent": "None (Satender Kumar Antil accurately cited).",
            "faculty_rubric_score": 8.7
        },
        "mod_critique": {
            "strengths": [
                "Highlights cooperation on summons and presumption in favour of bail."
            ],
            "gaps": [
                "Fails to cite Satender Kumar Antil categories or Section 480 BNSS statutory discretion."
            ],
            "missing_precedent": "Satender Kumar Antil v. CBI (2022)",
            "faculty_rubric_score": 5.7
        },
        "weak_critique": {
            "strengths": [
                "Notes cognizance stage."
            ],
            "gaps": [
                "Asserts mandatory custody upon cognizance, directly violating Satender Kumar Antil (2022) and Section 480 BNSS."
            ],
            "missing_precedent": "Satender Kumar Antil v. CBI (2022)",
            "faculty_rubric_score": 2.0
        }
    },
    {
        "topic": "Police Confession Inadmissibility vs Discovery Fact (BSA 23 / IEA 25-27)",
        "key_case": "Pulukuri Kottaya v. King-Emperor (1947)",
        "statute": "Section 23 BSA 2023 (formerly Sections 25-27 IEA 1872)",
        "strong_arg": (
            "My Lords, under Section 23(1)-(2) BSA 2023, a confession to a police officer is inadmissible. Under the proviso to Section 23(2) "
            "and Pulukuri Kottaya (1947), only that minimal information which leads distinctly to the discovery of a physical fact is admissible—"
            "never the confessional narrative of committing the offence."
        ),
        "mod_arg": (
            "My Lords, the entire recovery panchnama statement recorded in police custody cannot be used to prove guilt except recovery of the weapon."
        ),
        "weak_arg": (
            "My Lords, because the murder weapon was recovered, the accused's full police-station confession admitting motive and murder becomes admissible."
        ),
        "strong_critique": {
            "strengths": [
                "Accurately applies Section 23 BSA 2023 proviso and Pulukuri Kottaya (1947) distinction between fact discovered and narrative guilt."
            ],
            "gaps": [
                "Verify independent panch witnesses and absence of coercion during custodial disclosure."
            ],
            "missing_precedent": "None (Pulukuri Kottaya accurately invoked).",
            "faculty_rubric_score": 9.0
        },
        "mod_critique": {
            "strengths": [
                "Correctly restricts evidentiary use to weapon recovery."
            ],
            "gaps": [
                "Lacks Section 23 BSA / Section 27 IEA statutory citation and Pulukuri Kottaya standard."
            ],
            "missing_precedent": "Pulukuri Kottaya v. King-Emperor (1947)",
            "faculty_rubric_score": 5.6
        },
        "weak_critique": {
            "strengths": [
                "Identifies recovery link."
            ],
            "gaps": [
                "Unlawfully admits a complete police confession, violating Section 23 BSA 2023 and Pulukuri Kottaya (1947)."
            ],
            "missing_precedent": "Pulukuri Kottaya v. King-Emperor (1947)",
            "faculty_rubric_score": 1.7
        }
    },
    {
        "topic": "Setting Aside Arbitral Awards & Patent Illegality (Arbitration Act S.34)",
        "key_case": "Ssangyong Engineering v. NHAI (2019)",
        "statute": "Section 34, Arbitration and Conciliation Act 1996",
        "strong_arg": (
            "My Lords, post the 2015 Amendment and Ssangyong Engineering (2019), a domestic arbitral award can be set aside under Section 34(2A) "
            "for patent illegality appearing on the face of the award—such as relying on no evidence or ignoring vital contractual clauses—"
            "but the Court cannot re-appreciate evidence like an appellate court."
        ),
        "mod_arg": (
            "My Lords, the arbitral award ignores key contract clauses and should be set aside as contrary to public policy under Section 34."
        ),
        "weak_arg": (
            "My Lords, under Section 34 the Court should re-evaluate every witness deposition and substitute its own interpretation of facts."
        ),
        "strong_critique": {
            "strengths": [
                "Correctly states Section 34(2A) patent illegality threshold under Ssangyong Engineering (2019) while respecting non-appellate scope."
            ],
            "gaps": [
                "Clarify that mere erroneous application of law alone does not constitute patent illegality."
            ],
            "missing_precedent": "None (Ssangyong Engineering accurately cited).",
            "faculty_rubric_score": 8.9
        },
        "mod_critique": {
            "strengths": [
                "Correctly anchors challenge in Section 34 and ignored contract terms."
            ],
            "gaps": [
                "Conflates Section 34(2)(b)(ii) public policy with Section 34(2A) patent illegality and omits Ssangyong Engineering."
            ],
            "missing_precedent": "Ssangyong Engineering v. NHAI (2019)",
            "faculty_rubric_score": 5.5
        },
        "weak_critique": {
            "strengths": [
                "Cites Section 34 Arbitration Act."
            ],
            "gaps": [
                "Invites full appellate re-appreciation of evidence, which is barred by Section 34(2A) proviso and Ssangyong Engineering."
            ],
            "missing_precedent": "Ssangyong Engineering v. NHAI (2019)",
            "faculty_rubric_score": 2.2
        }
    },
    {
        "topic": "Contract Breach, Liquidated Damages & Proof of Loss (Contract Act S.73-74)",
        "key_case": "Fateh Chand v. Balkishan Dass (1963) / ONGC v. Saw Pipes (2003)",
        "statute": "Sections 73 & 74, Indian Contract Act 1872",
        "strong_arg": (
            "My Lords, under Section 74 and Fateh Chand (1963), the sum named in the contract represents only the upper ceiling of reasonable compensation. "
            "Where actual loss is measurable, the claimant must prove it; only where genuine pre-estimate loss is impossible to quantify can the Court "
            "award the named sum under ONGC v. Saw Pipes (2003)."
        ),
        "mod_arg": (
            "My Lords, under Section 74 the respondent must prove real loss suffered rather than automatically forfeiting the full earnest deposit."
        ),
        "weak_arg": (
            "My Lords, once a breach occurs, Section 74 mandates automatic forfeiture of the entire liquidated penalty without showing any injury."
        ),
        "strong_critique": {
            "strengths": [
                "Reconciles Fateh Chand (1963) reasonable-compensation ceiling with ONGC v. Saw Pipes (2003) difficulty-of-proof exception."
            ],
            "gaps": [
                "Note Kailash Nath Associates v. DDA (2015) on requiring proof of loss wherever possible."
            ],
            "missing_precedent": "None (Fateh Chand & ONGC v. Saw Pipes cleanly integrated).",
            "faculty_rubric_score": 8.8
        },
        "mod_critique": {
            "strengths": [
                "Correctly opposes automatic windfall forfeiture under Section 74."
            ],
            "gaps": [
                "Omits Fateh Chand ceiling doctrine and ONGC v. Saw Pipes exception for unquantifiable public-utility losses."
            ],
            "missing_precedent": "Fateh Chand v. Balkishan Dass (1963)",
            "faculty_rubric_score": 5.7
        },
        "weak_critique": {
            "strengths": [
                "References Section 74 liquidated sums."
            ],
            "gaps": [
                "Treats Indian Contract Act Section 74 as enforcing automatic penal forfeiture, contrary to Fateh Chand (1963)."
            ],
            "missing_precedent": "Fateh Chand v. Balkishan Dass (1963)",
            "faculty_rubric_score": 2.0
        }
    },
    {
        "topic": "Cheque Dishonour Statutory Presumption (NI Act S.138 & 139)",
        "key_case": "Rangappa v. Sri Mohan (2010)",
        "statute": "Sections 138 & 139, Negotiable Instruments Act 1881",
        "strong_arg": (
            "My Lords, once execution of the cheque is admitted, Section 139 raises a mandatory presumption of a legally enforceable debt "
            "as held in Rangappa v. Sri Mohan (2010). The accused may rebut it on a preponderance of probabilities, either by direct evidence "
            "or by exposing inconsistencies in the complainant's financial capacity."
        ),
        "mod_arg": (
            "My Lords, under Section 138 NI Act the drawer is presumed liable once the cheque bounces for insufficient funds."
        ),
        "weak_arg": (
            "My Lords, Section 139 only presumes consideration, never a legally enforceable debt, and the complainant must always prove the loan beyond reasonable doubt."
        ),
        "strong_critique": {
            "strengths": [
                "Accurately captures Rangappa v. Sri Mohan (2010) debt presumption and preponderance-of-probabilities rebuttal standard."
            ],
            "gaps": [
                "Mention strict statutory notice timeline compliance (30-day demand + 15-day cure window) under Section 138 provisos."
            ],
            "missing_precedent": "None (Rangappa v. Sri Mohan accurately cited).",
            "faculty_rubric_score": 8.8
        },
        "mod_critique": {
            "strengths": [
                "Identifies Section 138 liability presumption on dishonour."
            ],
            "gaps": [
                "Omits Section 139 statutory presumption and how the accused can rebut it on preponderance of probabilities."
            ],
            "missing_precedent": "Rangappa v. Sri Mohan (2010)",
            "faculty_rubric_score": 5.5
        },
        "weak_critique": {
            "strengths": [
                "Mentions burden of proof."
            ],
            "gaps": [
                "Directly contradicts Rangappa (2010), which overruled Krishna Janardhan Bhat on Section 139 covering enforceable debt."
            ],
            "missing_precedent": "Rangappa v. Sri Mohan (2010)",
            "faculty_rubric_score": 1.9
        }
    },
    {
        "topic": "High Court Writ Maintainability & Alternative Remedy Exceptions (Article 226)",
        "key_case": "Whirlpool Corporation v. Registrar of Trade Marks (1998)",
        "statute": "Article 226, Constitution of India",
        "strong_arg": (
            "My Lords, exhaustion of statutory alternative remedy is a rule of self-imposed discretion, not jurisdiction. "
            "Under Whirlpool Corporation (1998), a writ petition under Article 226 remains maintainable where Fundamental Rights are infringed, "
            "natural justice is violated, or the authority acted wholly without jurisdiction."
        ),
        "mod_arg": (
            "My Lords, the High Court can entertain an Article 226 writ even when a statutory appeal exists if the order violated natural justice."
        ),
        "weak_arg": (
            "My Lords, Article 226 confers zero jurisdiction whenever any statutory tribunal or appellate forum is available under the parent Act."
        ),
        "strong_critique": {
            "strengths": [
                "States all core Whirlpool Corporation (1998) exceptions and characterizes alternative remedy as judicial discretion."
            ],
            "gaps": [
                "Confirm absence of disputed factual matrices requiring oral trial evidence."
            ],
            "missing_precedent": "None (Whirlpool Corporation accurately applied).",
            "faculty_rubric_score": 8.9
        },
        "mod_critique": {
            "strengths": [
                "Correctly identifies natural justice violation as a ground to bypass statutory appeal."
            ],
            "gaps": [
                "Omits Whirlpool Corporation (1998) authority and the other two exceptions (Fundamental Rights & vires/lack of jurisdiction)."
            ],
            "missing_precedent": "Whirlpool Corporation v. Registrar of Trade Marks (1998)",
            "faculty_rubric_score": 5.8
        },
        "weak_critique": {
            "strengths": [
                "Notes existence of alternative remedy."
            ],
            "gaps": [
                "Confuses a self-imposed rule of convenience with an absolute jurisdictional bar under Article 226."
            ],
            "missing_precedent": "Whirlpool Corporation v. Registrar of Trade Marks (1998)",
            "faculty_rubric_score": 2.2
        }
    },
    {
        "topic": "Right Against Self-Incrimination & Involuntary Narco/Polygraph Tests (Art. 20(3))",
        "key_case": "Selvi v. State of Karnataka (2010)",
        "statute": "Article 20(3), Constitution of India / BNSS 2023",
        "heldout_scenario": True,
        "strong_arg": (
            "My Lords, compulsory administration of narcoanalysis, polygraph, or BEAP tests without voluntary informed consent violates "
            "testimonial compulsion protection under Article 20(3) and substantive due process under Article 21, as held in Selvi v. State of Karnataka (2010). "
            "However, physical specimen sampling under Kathi Kalu Oghad (1961) stands distinct from mental testimonial intrusion."
        ),
        "mod_arg": (
            "My Lords, forcing an accused to undergo a lie-detector or narco test violates Article 20(3) protection against self-incrimination."
        ),
        "weak_arg": (
            "My Lords, narcoanalysis is comparable to taking fingerprints or blood samples, so police may compel it without consent during interrogation."
        ),
        "strong_critique": {
            "strengths": [
                "Distinguishes Selvi (2010) testimonial compulsion from Kathi Kalu Oghad (1961) physical specimen rule under Article 20(3)."
            ],
            "gaps": [
                "Cite Section 23(2) BSA proviso when discussing voluntary test leads."
            ],
            "missing_precedent": "None (Selvi & Kathi Kalu Oghad precisely cited).",
            "faculty_rubric_score": 9.0
        },
        "mod_critique": {
            "strengths": [
                "Correctly relies on Article 20(3) against involuntary narco/polygraph testing."
            ],
            "gaps": [
                "Misses Selvi (2010) precedent and fails to distinguish physical vs testimonial evidence."
            ],
            "missing_precedent": "Selvi v. State of Karnataka (2010)",
            "faculty_rubric_score": 5.6
        },
        "weak_critique": {
            "strengths": [
                "Attempts analogy to physical forensic samples."
            ],
            "gaps": [
                "Conflates involuntary mental/testimonial intrusion with physical identification, directly contravening Selvi v. State of Karnataka (2010)."
            ],
            "missing_precedent": "Selvi v. State of Karnataka (2010)",
            "faculty_rubric_score": 1.9
        }
    },
    {
        "topic": "Dying Declaration Reliability & Sole Conviction Basis (BSA 26 / IEA 32)",
        "key_case": "Khushal Rao v. State of Bombay (1958)",
        "statute": "Section 26(a) BSA 2023 (formerly Section 32(1) IEA 1872)",
        "heldout_scenario": True,
        "strong_arg": (
            "My Lords, under Section 26(a) BSA 2023 and Khushal Rao v. State of Bombay (1958), a dying declaration found wholly true, voluntary, "
            "and recorded while the declarant was in a fit mental state can sustain conviction solely without corroboration; corroboration is only "
            "a rule of prudence when infirmities or tutoring appear."
        ),
        "mod_arg": (
            "My Lords, a dying declaration made before death under Section 26 BSA is admissible even without cross-examination if reliable."
        ),
        "weak_arg": (
            "My Lords, a dying declaration is weak hearsay that can never form the sole basis of conviction without independent eyewitness corroboration."
        ),
        "strong_critique": {
            "strengths": [
                "Accurately states Khushal Rao (1958) reliability criteria and Section 26(a) BSA admissibility rule."
            ],
            "gaps": [
                "Address medical fitness certification and consistency across multiple declarations if any exist."
            ],
            "missing_precedent": "None (Khushal Rao accurately invoked).",
            "faculty_rubric_score": 8.9
        },
        "mod_critique": {
            "strengths": [
                "Correctly cites Section 26 BSA admissibility without cross-examination."
            ],
            "gaps": [
                "Omits Khushal Rao (1958) tests on fit state of mind, voluntariness, and sole-basis sufficiency."
            ],
            "missing_precedent": "Khushal Rao v. State of Bombay (1958)",
            "faculty_rubric_score": 5.6
        },
        "weak_critique": {
            "strengths": [
                "Notes hearsay nature of dying declarations."
            ],
            "gaps": [
                "Wrongly claims an uncorroborated dying declaration can never support conviction, contrary to Khushal Rao (1958)."
            ],
            "missing_precedent": "Khushal Rao v. State of Bombay (1958)",
            "faculty_rubric_score": 2.0
        }
    }
]

VARIATION_PREFIXES = [
    "In appellate submissions before the Bench: ",
    "During oral moot rebuttal: ",
    "In petitioner's opening submission: ",
    "In respondent's reply argument: ",
    "While addressing Constitutional & Statutory validity: ",
    "In bail / criminal procedure hearing: ",
]


def build_module4_dataset() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    # Hold out 4 completely unseen Indian legal scenarios (Basic Structure, BNS 152/304/318, Art 20(3) Selvi, BSA 26 Khushal Rao)
    # on 3 prefixes (36 unseen-scenario test rows) + held-out phrasing variations from seen scenarios (12 rows) = 48 held-out cases!
    for s_idx, sc in enumerate(SCENARIOS):
        is_unseen_test = bool(sc.get("heldout_scenario") or s_idx in (8, 9))
        tiers = [
            ("strong", sc["strong_arg"], sc["strong_critique"]),
            ("moderate", sc["mod_arg"], sc["mod_critique"]),
            ("weak", sc["weak_arg"], sc["weak_critique"]),
        ]
        for tier_name, arg_text, critique_obj in tiers:
            for v_idx, prefix in enumerate(VARIATION_PREFIXES):
                row = {
                    "id": f"m4_s{s_idx}_{tier_name}_v{v_idx}",
                    "scenario_id": s_idx,
                    "topic": sc["topic"],
                    "statute": sc["statute"],
                    "tier": tier_name,
                    "student_argument": f"{prefix}{arg_text}",
                    "faculty_critique": critique_obj,
                }
                if is_unseen_test:
                    if v_idx < 3:
                        test_rows.append(row)
                elif s_idx < 4 and v_idx == 5:
                    test_rows.append(row)
                elif v_idx == 4:
                    val_rows.append(row)
                else:
                    train_rows.append(row)

    rng.shuffle(train_rows)

    def _dump(path: Path, items: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    _dump(OUT_DIR / "train.jsonl", train_rows)
    _dump(OUT_DIR / "val.jsonl", val_rows)
    _dump(OUT_DIR / "test_heldout.jsonl", test_rows)

    manifest = {
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "test_heldout_count": len(test_rows),
        "scenarios_count": len(SCENARIOS),
        "note": "Test held-out includes 4 completely unseen Indian legal scenarios (Basic Structure, BNS 152/304/318, Art. 20(3) Selvi, BSA 26 Khushal Rao) plus unseen phrasing variations (>=20 required by PDF).",
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_module4_dataset(), indent=2))
