import json
import zipfile
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from contract_analyzer.core.errors import ProviderError, ProviderOutputError
from contract_analyzer.core.prompts import EXTRACTION_PROMPT_VERSION
from contract_analyzer.core.terms import QuotedNumber, QuotedText, ground_terms
from contract_analyzer.core.usage import Usage
from contract_analyzer.embeddings.hashing import HashingEmbedder
from contract_analyzer.embeddings.types import Embeddings, EmbeddingTask
from contract_analyzer.llm.scripted import ScriptedChatModel
from contract_analyzer.services.extraction import ExtractionLimits
from evals import report
from evals.cuad import CATEGORIES, Case, GoldSpan, load_cases, load_dev_cases
from evals.graders import (
    gold_dates,
    gold_days,
    grade_case,
    graded_labels,
    party_matches,
    regrade,
    wilson_interval,
)
from evals.regrade import main as regrade_main
from evals.run import main, run_extraction, run_retrieval
from tests.factories import CONTRACT_TEXT, terms_payload

LABELS = {
    "parties": ["Acme Corporation", "Globex LLC"],
    "agreement_date": ["March 1, 2024"],
    "expiration_date": ["The initial term ends on February 28, 2027."],
    "governing_law": ["This Agreement is governed by the laws of the State of New York."],
    "auto_renewal": ["This Agreement renews automatically for successive one-year terms"],
    "renewal_notice_days": [
        "written notice of non-renewal at least sixty (60) days before the end"
    ],
    "termination_for_convenience": ["Buyer may terminate this Agreement for convenience"],
    "anti_assignment": ["Neither party may assign this Agreement"],
    "change_of_control": ["without the prior written consent of the other party"],
    "liability_cap": ["4. Limitation of Liability"],
}
LONG_CONTRACT = CONTRACT_TEXT + "".join(
    f"\n{n}. Records {n}\nEach party keeps records of matter {n} for three years for audit.\n"
    for n in range(6, 160)
)
LIMITS = ExtractionLimits(max_input_tokens=2_000, max_output_tokens=1_000)
SCRIPTED_RUN = f"scripted / scripted-1 / {EXTRACTION_PROMPT_VERSION}"


class BilledEmbedder(HashingEmbedder):
    """Bills one token per text, so token accounting is visible."""

    async def embed(self, texts: Sequence[str], task: EmbeddingTask) -> Embeddings:
        embedded = await super().embed(texts, task)
        return Embeddings(embedded.vectors, billed_tokens=len(texts))


def gold_for(text: str, labels: dict[str, list[str]]) -> dict[str, list[GoldSpan]]:
    def span(label: str) -> GoldSpan:
        start = text.index(label)
        return GoldSpan(label, start, start + len(label))

    return {field: [span(label) for label in labels.get(field, [])] for field in CATEGORIES}


def cuad_document(title: str, text: str, labels: dict[str, list[str]]) -> dict[str, Any]:
    qas = [
        {
            "id": f"{title}__{category}",
            "answers": [
                {"text": label, "answer_start": text.index(label)}
                for label in labels.get(field, [])
            ],
        }
        for field, category in CATEGORIES.items()
    ]
    return {"title": title, "paragraphs": [{"context": text, "qas": qas}]}


def write_cuad(directory: Path, documents: list[dict[str, Any]]) -> tuple[Path, Path]:
    data = directory / "data.zip"
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("test.json", json.dumps({"version": "test", "data": documents}))
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({"contracts": [d["title"] for d in documents]}))
    return data, manifest


def write_cuad_archive(
    directory: Path, every: list[dict[str, Any]], test: list[dict[str, Any]]
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    data = directory / "data.zip"
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("CUADv1.json", json.dumps({"version": "v1", "data": every}))
        archive.writestr("test.json", json.dumps({"version": "test", "data": test}))
    return data


def label(text: str) -> list[GoldSpan]:
    return [GoldSpan(text, 0, len(text))]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("March 1, 2024", {date(2024, 3, 1)}),
        ("Oct. 11, 1996", {date(1996, 10, 11)}),
        ("May 3,2006", {date(2006, 5, 3)}),
        ("July 11 , 2006", {date(2006, 7, 11)}),
        ("31st day of March, 2000", {date(2000, 3, 31)}),
        ("20t h day of November, 2018", {date(2018, 11, 20)}),
        ("(1st)  day of January, 1996", {date(1996, 1, 1)}),
        ("The Joint Venture shall commence on the 1st of March, 2003,", {date(2003, 3, 1)}),
        ("will begin on February 1, 1998 and end on the first anniversary", {date(1998, 2, 1)}),
        ("25/05/2008", {date(2008, 5, 25)}),
        ("3/4/11", {date(2011, 3, 4), date(2011, 4, 3), date(1911, 3, 4), date(1911, 4, 3)}),
    ],
)
def test_a_label_naming_one_date_is_read_as_the_dates_it_may_mean(
    text: str, expected: set[date]
) -> None:
    assert gold_dates(label(text)) == frozenset(expected)


def test_labels_that_write_one_date_twice_name_that_date() -> None:
    labels = [GoldSpan("June 1, 2003", 0, 12), GoldSpan("6/1/03", 40, 46)]

    assert gold_dates(labels) == frozenset({date(2003, 6, 1)})


@pytest.mark.parametrize(
    "text",
    [
        "This Agreement shall become effective on the date of execution",
        "______ day of ______________, 2015.",
        "effective as of November 1, 2002, and shall remain in force until October 31, 2012",
        "February 30, 2020",
    ],
)
def test_a_label_without_exactly_one_date_is_not_graded(text: str) -> None:
    assert gold_dates(label(text)) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("notice must be given not less than fifteen (15) days before the end of the term", 15),
        (
            "renewed for successive three (3) year terms unless either party gives notice "
            "no later than ninety (90) days prior the end of the term",
            90,
        ),
        (
            "extended for an additional one (1) year period unless either party notifies the "
            "other not less than six (6) months before the end of the term",
            180,
        ),
        ("written notice at least 30 business days in advance", 30),
        ("unless either party gives notice sixty (60) days before the end of the term", 60),
        ("on at least two (2) weeks' notice", 14),
    ],
)
def test_the_notice_period_is_read_rather_than_the_term_length(text: str, expected: int) -> None:
    assert gold_days(label(text)) == expected


def test_a_label_without_a_notice_period_is_not_graded() -> None:
    text = "renewed for one (1) month periods unless either party gives notice of its intention"
    assert gold_days(label(text)) is None


def test_wilson_interval_for_19_of_20_spans_76_to_99_percent() -> None:
    low, high = wilson_interval(19, 20)
    assert (round(low, 2), round(high, 2)) == (0.76, 0.99)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_each_field_is_graded_on_presence_value_and_where_its_quote_points() -> None:
    case = Case("Supply", CONTRACT_TEXT, gold_for(CONTRACT_TEXT, LABELS))
    terms = ground_terms(terms_payload(), CONTRACT_TEXT).terms

    grades = {
        grade.field: (grade.labelled, grade.found, grade.value_correct, grade.evidence_agrees)
        for grade in grade_case(case, terms)
    }

    assert grades == {
        "agreement_date": (True, True, True, True),
        "effective_date": (False, True, None, None),
        "expiration_date": (True, True, None, True),
        "governing_law": (True, True, True, True),
        "auto_renewal": (True, True, None, True),
        "renewal_notice_days": (True, True, True, True),
        "termination_for_convenience": (True, True, None, True),
        "anti_assignment": (True, True, None, True),
        "change_of_control": (True, False, None, None),
        "non_compete": (False, False, None, None),
        "exclusivity": (False, False, None, None),
        "liability_cap": (True, True, None, False),
    }


@pytest.mark.parametrize(
    ("field", "wrong"),
    [
        (
            "agreement_date",
            QuotedText(
                value="2024-01-03", quote="This Supply Agreement is made as of March 1, 2024"
            ),
        ),
        (
            "renewal_notice_days",
            QuotedNumber(
                value=90,
                quote="written notice of non-renewal at least sixty (60) days before the end",
            ),
        ),
        (
            "governing_law",
            QuotedText(
                value="Delaware",
                quote='between Acme Corporation, a Delaware corporation ("Supplier")',
            ),
        ),
    ],
)
def test_a_wrong_value_is_graded_wrong(field: str, wrong: QuotedText | QuotedNumber) -> None:
    case = Case("Supply", CONTRACT_TEXT, gold_for(CONTRACT_TEXT, LABELS))
    terms = ground_terms(terms_payload(**{field: wrong}), CONTRACT_TEXT).terms

    grade = next(grade for grade in grade_case(case, terms) if grade.field == field)

    assert grade.value_correct is False


def test_a_grade_keeps_the_value_and_quote_next_to_the_lawyers_text() -> None:
    case = Case("Supply", CONTRACT_TEXT, gold_for(CONTRACT_TEXT, LABELS))
    terms = ground_terms(terms_payload(), CONTRACT_TEXT).terms

    grade = next(grade for grade in grade_case(case, terms) if grade.field == "agreement_date")

    assert (grade.value, grade.quote, grade.labels) == (
        "2024-03-01",
        "This Supply Agreement is made as of March 1, 2024",
        ("March 1, 2024",),
    )


@pytest.mark.parametrize("value", ["2011-03-04", "2011-04-03"])
def test_a_numeric_date_counts_in_either_order(value: str) -> None:
    text = f"{CONTRACT_TEXT}\nSigned on 3/4/11 by both parties.\n"
    case = Case("Supply", text, gold_for(text, {**LABELS, "agreement_date": ["3/4/11"]}))
    signed = QuotedText(value=value, quote="Signed on 3/4/11 by both parties.")
    terms = ground_terms(terms_payload(agreement_date=signed), text).terms

    grade = next(grade for grade in grade_case(case, terms) if grade.field == "agreement_date")

    assert grade.value_correct is True


BLANK_DATED = f"{CONTRACT_TEXT}\nThis Addendum is dated this ______ day of ______________, 2015.\n"
BLANK_DATE = "______ day of ______________, 2015."


@pytest.mark.parametrize(
    ("reported", "found"),
    [
        (QuotedText(value=None, quote=None), False),
        (QuotedText(value="2024-03-01", quote="made as of March 1, 2024"), True),
    ],
)
def test_a_date_the_lawyers_marked_as_a_blank_counts_as_not_marked(
    reported: QuotedText, found: bool
) -> None:
    case = Case("Supply", BLANK_DATED, gold_for(BLANK_DATED, {"agreement_date": [BLANK_DATE]}))
    terms = ground_terms(terms_payload(agreement_date=reported), BLANK_DATED).terms

    grade = next(grade for grade in grade_case(case, terms) if grade.field == "agreement_date")

    assert (grade.labelled, grade.found, grade.value_correct, grade.evidence_agrees) == (
        False,
        found,
        None,
        None,
    )
    assert grade.labels == (BLANK_DATE,)


@pytest.mark.parametrize(
    ("field", "labels", "counts"),
    [
        ("agreement_date", ["______ day of ______________, 2015."], False),
        ("agreement_date", ["this day of , 2012"], False),
        ("effective_date", ["February ____, 2017"], False),
        ("agreement_date", ["March 1, 2024", "Date: ______________"], True),
        ("agreement_date", ["the date of the Closing"], True),
        ("liability_cap", ["shall not exceed $__________ in total"], True),
    ],
)
def test_only_a_date_left_blank_counts_as_not_marked(
    field: str, labels: list[str], counts: bool
) -> None:
    spans = [GoldSpan(text, 0, len(text)) for text in labels]

    assert (graded_labels(field, spans) == spans) is counts


def test_a_saved_grade_is_worked_out_again_from_the_value_it_recorded() -> None:
    text = f"{CONTRACT_TEXT}\nSigned on 3/4/11 by both parties.\n"
    case = Case("Supply", text, gold_for(text, {"agreement_date": ["3/4/11"]}))
    recorded = {
        "field": "agreement_date",
        "labelled": True,
        "found": True,
        "status": "found",
        "value_correct": False,
        "evidence_agrees": True,
        "value": "2011-04-03",
        "quote": "Signed on 3/4/11 by both parties.",
        "labels": ["3/4/11"],
    }

    assert regrade(case, [recorded]) == [{**recorded, "value_correct": True}]


def test_a_saved_blank_date_is_no_longer_labelled_even_without_its_value() -> None:
    case = Case("Supply", BLANK_DATED, gold_for(BLANK_DATED, {"agreement_date": [BLANK_DATE]}))
    recorded = {
        "field": "agreement_date",
        "labelled": True,
        "found": True,
        "status": "found",
        "value_correct": None,
        "evidence_agrees": True,
    }

    assert regrade(case, [recorded]) == [{**recorded, "labelled": False, "evidence_agrees": None}]


def test_a_saved_value_grade_without_its_value_is_kept() -> None:
    case = Case("Supply", CONTRACT_TEXT, gold_for(CONTRACT_TEXT, LABELS))
    recorded = {
        "field": "agreement_date",
        "labelled": True,
        "found": True,
        "status": "found",
        "value_correct": False,
        "evidence_agrees": True,
    }

    assert regrade(case, [recorded]) == [recorded]


def test_saved_results_are_graded_again_in_place(tmp_path: Path) -> None:
    document = cuad_document("Supply", BLANK_DATED, {"agreement_date": [BLANK_DATE]})
    data = write_cuad_archive(tmp_path, [document], [document])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"contracts": ["Supply"]}))
    recorded = {
        "field": "agreement_date",
        "labelled": True,
        "found": False,
        "status": "absent",
        "value_correct": False,
        "evidence_agrees": None,
    }
    retrieval = {"kind": "retrieval", "title": "Supply", "field": "agreement_date"}
    results = tmp_path / "results.jsonl"
    results.write_text(
        json.dumps({"kind": "extraction", "title": "Supply", "grades": [recorded]})
        + "\n"
        + json.dumps(retrieval)
        + "\n"
    )

    assert regrade_main([str(results), "--data", str(data), "--manifest", str(manifest)]) == 0

    extraction, unchanged = (json.loads(line) for line in results.read_text().splitlines())
    assert extraction["grades"] == [{**recorded, "labelled": False, "value_correct": None}]
    assert unchanged == retrieval


def test_party_precision_counts_extracted_names_the_lawyers_also_named() -> None:
    case = Case("Supply", CONTRACT_TEXT, gold_for(CONTRACT_TEXT, {"parties": ["Acme Corporation"]}))
    terms = ground_terms(terms_payload(), CONTRACT_TEXT).terms

    assert party_matches(case, terms) == (1, 2)


def test_cases_are_loaded_in_manifest_order_with_their_labels(tmp_path: Path) -> None:
    data, manifest = write_cuad(
        tmp_path,
        [
            cuad_document("Supply", CONTRACT_TEXT, LABELS),
            cuad_document("Bare", "A contract with no labelled clauses at all.", {}),
        ],
    )

    cases = load_cases(data, manifest)

    assert [case.title for case in cases] == ["Supply", "Bare"]
    assert cases[0].gold == gold_for(CONTRACT_TEXT, LABELS)
    assert all(not spans for spans in cases[1].gold.values())
    assert [case.title for case in load_cases(data, manifest, limit=1)] == ["Supply"]


def test_the_split_can_be_read_from_test_json_directly(tmp_path: Path) -> None:
    data, manifest = write_cuad(tmp_path, [cuad_document("Supply", CONTRACT_TEXT, LABELS)])
    with zipfile.ZipFile(data) as archive:
        archive.extract("test.json", tmp_path)

    assert load_cases(tmp_path / "test.json", manifest)[0].title == "Supply"


def test_a_manifest_contract_missing_from_the_data_is_an_error(tmp_path: Path) -> None:
    data, manifest = write_cuad(tmp_path, [cuad_document("Supply", CONTRACT_TEXT, LABELS)])
    manifest.write_text(json.dumps({"contracts": ["Supply", "Lease"]}))

    with pytest.raises(ValueError, match=r"1 manifest contract\(s\) not found, e\.g\. 'Lease'"):
        load_cases(data, manifest)


def test_a_label_whose_offset_does_not_match_its_text_is_an_error(tmp_path: Path) -> None:
    document = cuad_document("Supply", CONTRACT_TEXT, LABELS)
    document["paragraphs"][0]["qas"][1]["answers"][0]["answer_start"] += 1
    data, manifest = write_cuad(tmp_path, [document])

    with pytest.raises(ValueError, match="Supply: a Agreement Date answer does not match"):
        load_cases(data, manifest)


def test_the_development_set_is_fixed_and_leaves_the_test_set_out(tmp_path: Path) -> None:
    documents = [cuad_document(f"Contract {n}", CONTRACT_TEXT, LABELS) for n in range(8)]
    data = write_cuad_archive(tmp_path / "a", documents, documents[:3])
    reordered = write_cuad_archive(tmp_path / "b", documents[::-1], documents[:3])

    chosen = [case.title for case in load_dev_cases(data, size=4)]

    assert len(chosen) == 4
    assert [case.title for case in load_dev_cases(reordered, size=4)] == chosen
    every = {case.title for case in load_dev_cases(data, size=100)}
    assert every == {f"Contract {n}" for n in range(3, 8)}


def test_a_development_set_needs_the_file_with_every_contract(tmp_path: Path) -> None:
    data, _ = write_cuad(tmp_path, [cuad_document("Supply", CONTRACT_TEXT, LABELS)])

    with pytest.raises(ValueError, match=r"no CUADv1\.json"):
        load_dev_cases(data)


def test_test_contracts_missing_from_the_full_file_are_refused(tmp_path: Path) -> None:
    documents = [cuad_document(f"Contract {n}", CONTRACT_TEXT, LABELS) for n in range(3)]
    data = write_cuad_archive(tmp_path, documents[1:], documents[:2])

    with pytest.raises(ValueError, match="the sets could overlap"):
        load_dev_cases(data)


async def test_extraction_run_grades_short_contracts_whole_and_long_ones_from_excerpts() -> None:
    cases = [
        Case("Short", CONTRACT_TEXT, gold_for(CONTRACT_TEXT, LABELS)),
        Case("Long", LONG_CONTRACT, gold_for(LONG_CONTRACT, LABELS)),
    ]
    chat = ScriptedChatModel()
    chat.structured.extend([terms_payload(), terms_payload()])

    rows = await run_extraction(cases, chat, BilledEmbedder(64), LIMITS, concurrency=1)

    assert [(row["title"], row["strategy"]) for row in rows] == [
        ("Short", "full_text"),
        ("Long", "excerpts"),
    ]
    assert rows[0]["embedding_tokens"] == 0
    assert rows[1]["embedding_tokens"] > 0
    for row in rows:
        assert row["prompt_version"] == EXTRACTION_PROMPT_VERSION
        assert row["cost_usd"] is None
        assert (row["parties_matched"], row["parties_extracted"]) == (2, 2)
        assert len(row["grades"]) == 12


async def test_a_provider_failure_is_recorded_for_its_contract_and_the_run_goes_on() -> None:
    cases = [
        Case("Fails", CONTRACT_TEXT, gold_for(CONTRACT_TEXT, LABELS)),
        Case("Works", CONTRACT_TEXT, gold_for(CONTRACT_TEXT, LABELS)),
    ]
    chat = ScriptedChatModel()
    chat.structured.extend([ProviderError("rate limited", transient=True), terms_payload()])

    rows = await run_extraction(cases, chat, HashingEmbedder(64), LIMITS, concurrency=1)

    assert rows[0]["error"] == "ProviderError: rate limited"
    assert "grades" in rows[1]


async def test_a_retry_keeps_each_rejected_quote_and_why() -> None:
    case = Case("Short", CONTRACT_TEXT, gold_for(CONTRACT_TEXT, LABELS))
    invented = QuotedText(value="2024-03-01", quote="signed on the first of March 2024 in Paris")
    chat = ScriptedChatModel()
    chat.structured.extend([terms_payload(agreement_date=invented), terms_payload()])

    [row] = await run_extraction([case], chat, HashingEmbedder(64), LIMITS, concurrency=1)

    saved = json.loads(json.dumps(row))
    assert saved["attempts"] == 2
    first, second = saved["replies"]
    assert first["issues"] == [
        {
            "field": "agreement_date",
            "reason": "the quote is not in the contract",
            "quote": invented.quote,
        }
    ]
    assert first["payload"]["agreement_date"] == {"value": "2024-03-01", "quote": invented.quote}
    assert second["issues"] == []


async def test_an_invalid_reply_is_kept_with_its_error_and_its_tokens_counted() -> None:
    case = Case("Short", CONTRACT_TEXT, gold_for(CONTRACT_TEXT, LABELS))
    chat = ScriptedChatModel()
    cut_off = ProviderOutputError("the reply was cut off", usage=Usage(500, 100))
    chat.structured.extend([cut_off, terms_payload()])

    [row] = await run_extraction([case], chat, HashingEmbedder(64), LIMITS, concurrency=1)

    invalid, valid = json.loads(json.dumps(row))["replies"]
    assert invalid == {"invalid": "the reply was cut off"}
    assert valid["issues"] == []
    assert (row["input_tokens"], row["output_tokens"]) == (1500, 300)


async def test_a_contract_that_fails_still_records_what_its_replies_cost() -> None:
    case = Case("Short", CONTRACT_TEXT, gold_for(CONTRACT_TEXT, LABELS))
    chat = ScriptedChatModel(model="gpt-5.4-mini")
    chat.structured.extend(
        [
            ProviderOutputError("cut off", usage=Usage(1000, 200)),
            ProviderOutputError("cut off again", usage=Usage(1000, 200)),
        ]
    )

    [row] = await run_extraction([case], chat, HashingEmbedder(64), LIMITS, concurrency=1)

    assert row["error"] == "ProviderOutputError: cut off again"
    assert (row["input_tokens"], row["output_tokens"]) == (2000, 400)
    assert row["cost_usd"] == pytest.approx(0.0033)


async def test_retrieval_run_scores_every_labelled_field() -> None:
    case = Case("Long", LONG_CONTRACT, gold_for(LONG_CONTRACT, LABELS))

    rows = await run_retrieval([case], HashingEmbedder(64))

    assert sorted(row["field"] for row in rows) == sorted(LABELS)
    assert all(isinstance(row["recall@3"], bool) and "recall@8" in row for row in rows)


async def test_the_cost_of_a_run_includes_contracts_that_failed() -> None:
    case = Case("Short", CONTRACT_TEXT, gold_for(CONTRACT_TEXT, LABELS))
    chat = ScriptedChatModel(model="gpt-5.4-mini")
    cut_off = ProviderOutputError("cut off", usage=Usage(1000, 200))
    chat.structured.extend([terms_payload(), cut_off, cut_off])
    rows = await run_extraction([case, case], chat, HashingEmbedder(64), LIMITS, concurrency=1)

    summary = report.summarize(rows)

    [failed] = [row for row in rows if "error" in row]
    assert failed["cost_usd"] == pytest.approx(0.0033)
    total = sum(row["cost_usd"] for row in rows)
    assert f" {total:.4f} |" in summary


async def test_report_summarises_extraction_errors_and_retrieval(tmp_path: Path) -> None:
    case = Case("Short", CONTRACT_TEXT, gold_for(CONTRACT_TEXT, LABELS))
    chat = ScriptedChatModel()
    chat.structured.extend([terms_payload(), ProviderError("timed out")])
    rows = await run_extraction([case, case], chat, HashingEmbedder(64), LIMITS, concurrency=1)
    rows += await run_retrieval([case], HashingEmbedder(64))

    summary = report.summarize(rows)

    assert f"### Extraction, test set: {SCRIPTED_RUN}" in summary
    assert "| agreement_date " in summary
    assert "1.00 (1/1)" in summary
    assert "### Retrieval, test set: hashing" in summary
    assert "| all " in summary
    assert report.summarize([]) == "No results."
    assert "### Extraction" in report.summarize(rows[1:2])

    results = tmp_path / "results.jsonl"
    results.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert report.main([str(results)]) == 0


async def test_the_report_keeps_the_development_and_test_sets_apart() -> None:
    case = Case("Short", CONTRACT_TEXT, gold_for(CONTRACT_TEXT, LABELS))
    chat = ScriptedChatModel()
    chat.structured.extend([terms_payload(), terms_payload()])
    rows = await run_extraction([case, case], chat, HashingEmbedder(64), LIMITS, concurrency=1)

    summary = report.summarize([rows[0], rows[1] | {"set": "dev"}])

    assert f"### Extraction, test set: {SCRIPTED_RUN}" in summary
    assert f"### Extraction, dev set: {SCRIPTED_RUN}" in summary


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["extraction", "--data", "missing.zip"], "make eval-data"),
        (["extraction", "--set", "train"], "invalid choice: 'train'"),
        (["extraction", "--concurrency", "0"], "must be 1 or more"),
        (["retrieval", "--limit", "many"], "not a whole number"),
    ],
)
def test_bad_arguments_stop_before_any_provider_is_called(
    arguments: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(arguments)

    assert stopped.value.code == 2
    assert message in capsys.readouterr().err
