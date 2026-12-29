"""Multi-format Indian legal corpus loader (Bare Acts JSON, Judgments TXT/PDF, HTML, CSV, Transcripts)."""

from __future__ import annotations

from pathlib import Path

from chunker import (
    LegalChunk,
    chunk_bare_act_json,
    chunk_csv_qa,
    chunk_html_commentary,
    chunk_judgment_text,
    chunk_lecture_transcript,
    chunk_pdf_bytes,
    chunk_plain_fixed,
)

JUDGMENT_META: dict[str, tuple[str, str, str]] = {
    "maneka_gandhi_1978": ("Maneka Gandhi v. Union of India (1978)", "Maneka Gandhi (1978) / Article 21", "constitutional"),
    "puttaswamy_2017": ("Justice K.S. Puttaswamy v. Union of India (2017)", "K.S. Puttaswamy (2017) / Article 21", "constitutional"),
    "arnesh_kumar_2014": ("Arnesh Kumar v. State of Bihar (2014)", "Arnesh Kumar (2014) / Section 41 CrPC / Section 35 BNSS", "cross_era"),
    "bachan_singh_1980": ("Bachan Singh v. State of Punjab (1980)", "Bachan Singh (1980) / Section 302 IPC / Section 103 BNS", "cross_era"),
    "lalita_kumari_2014": ("Lalita Kumari v. Govt. of U.P. (2014)", "Lalita Kumari (2014) / Section 154 CrPC / Section 173 BNSS", "cross_era"),
    "arjun_panditrao_2020": ("Arjun Panditrao Khotkar v. Kailash Kushanrao Gorantyal (2020)", "Arjun Panditrao (2020) / Section 65B IEA / Section 63 BSA", "cross_era"),
    "kesavananda_bharati_1973": ("Kesavananda Bharati v. State of Kerala (1973)", "Kesavananda Bharati (1973) / Article 368", "constitutional"),
    "shreya_singhal_2015": ("Shreya Singhal v. Union of India (2015)", "Shreya Singhal (2015) / Article 19(1)(a)", "constitutional"),
    "sushila_aggarwal_2020": ("Sushila Aggarwal v. State (NCT of Delhi) (2020)", "Sushila Aggarwal (2020) / Section 438 CrPC / Section 482 BNSS", "cross_era"),
    "anuradha_bhasin_2020": ("Anuradha Bhasin v. Union of India (2020)", "Anuradha Bhasin (2020) / Article 19(1)(a)", "constitutional"),
}


def load_corpus_chunks(corpus_dir: Path, *, plain_baseline: bool = False) -> list[LegalChunk]:
    """Load and chunk all multi-format Indian legal sources under corpus_dir."""
    chunks: list[LegalChunk] = []

    # 1. Bare Acts (JSON)
    for fp in sorted((corpus_dir / "bare_acts").glob("*.json")):
        raw = fp.read_text(encoding="utf-8")
        if plain_baseline:
            chunks.extend(
                chunk_plain_fixed(
                    raw,
                    source_id=fp.stem,
                    source_type="bare_act",
                    file_format="json",
                    title=fp.stem,
                    citation_ref=fp.stem,
                )
            )
        else:
            chunks.extend(chunk_bare_act_json(raw, source_id=fp.stem, file_format="json"))

    # 2. Judgments (TXT & PDF)
    for fp in sorted((corpus_dir / "judgments").glob("*")):
        title, cit_ref, era = JUDGMENT_META.get(fp.stem, (fp.stem, fp.stem, "cross_era"))
        if fp.suffix.lower() == ".txt":
            raw = fp.read_text(encoding="utf-8")
            if plain_baseline:
                chunks.extend(
                    chunk_plain_fixed(
                        raw,
                        source_id=fp.stem,
                        source_type="judgment",
                        file_format="txt",
                        title=title,
                        citation_ref=cit_ref,
                        code_era=era,
                    )
                )
            else:
                chunks.extend(
                    chunk_judgment_text(
                        raw,
                        source_id=fp.stem,
                        title=title,
                        citation_ref=cit_ref,
                        code_era=era,
                        file_format="txt",
                    )
                )
        elif fp.suffix.lower() == ".pdf":
            pdf_bytes = fp.read_bytes()
            if plain_baseline:
                import pymupdf

                doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
                raw = "\n".join(p.get_text("text") for p in doc)
                chunks.extend(
                    chunk_plain_fixed(
                        raw,
                        source_id=fp.stem,
                        source_type="judgment",
                        file_format="pdf",
                        title=title,
                        citation_ref=cit_ref,
                        code_era=era,
                    )
                )
            else:
                chunks.extend(
                    chunk_pdf_bytes(
                        pdf_bytes,
                        source_id=fp.stem,
                        source_type="judgment",
                        title=title,
                        citation_ref=cit_ref,
                        code_era=era,
                    )
                )

    # 3. Commentary Web Pages (HTML)
    for fp in sorted((corpus_dir / "commentary").glob("*.html")):
        raw = fp.read_text(encoding="utf-8")
        if plain_baseline:
            chunks.extend(
                chunk_plain_fixed(
                    raw,
                    source_id=fp.stem,
                    source_type="commentary",
                    file_format="html",
                    title=fp.stem,
                    citation_ref="Indian Legal Commentary",
                )
            )
        else:
            chunks.extend(
                chunk_html_commentary(
                    raw,
                    source_id=fp.stem,
                    title=fp.stem.replace("_", " ").title(),
                    citation_ref="BNS/BNSS/BSA & Constitutional Commentary",
                    code_era="cross_era",
                )
            )

    # 4. Q&A Spreadsheets (CSV)
    for fp in sorted((corpus_dir / "qa_records").glob("*.csv")):
        raw = fp.read_text(encoding="utf-8")
        if plain_baseline:
            chunks.extend(
                chunk_plain_fixed(
                    raw,
                    source_id=fp.stem,
                    source_type="qa_record",
                    file_format="csv",
                    title=fp.stem,
                    citation_ref="BNS/BNSS/BSA QA",
                )
            )
        else:
            chunks.extend(chunk_csv_qa(raw, source_id=fp.stem, title="Indian Legal QA (BNS/BNSS/BSA)"))

    # 5. Lecture Transcripts (TXT)
    for fp in sorted((corpus_dir / "lecture_transcripts").glob("*.txt")):
        raw = fp.read_text(encoding="utf-8")
        if plain_baseline:
            chunks.extend(
                chunk_plain_fixed(
                    raw,
                    source_id=fp.stem,
                    source_type="lecture_transcript",
                    file_format="txt",
                    title=fp.stem,
                    citation_ref="Moot Procedure Lecture",
                )
            )
        else:
            chunks.extend(
                chunk_lecture_transcript(
                    raw,
                    source_id=fp.stem,
                    title="Indian Moot-Court & Criminal Procedure Workshop",
                    citation_ref="Procedure Lecture (BNSS/BSA/Article 141)",
                    code_era="cross_era",
                )
            )

    return chunks
