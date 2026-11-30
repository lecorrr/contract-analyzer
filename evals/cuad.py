"""Evaluation cases from CUAD: real commercial contracts labelled by lawyers.

CUAD v1 (The Atticus Project, CC BY 4.0) marks, for 41 clause categories, the exact
passages a lawyer would review. Thirteen of them line up with the fields this service
extracts; the mapping is CATEGORIES below.
"""

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CATEGORIES: dict[str, str] = {
    "parties": "Parties",
    "agreement_date": "Agreement Date",
    "effective_date": "Effective Date",
    "expiration_date": "Expiration Date",
    "governing_law": "Governing Law",
    "auto_renewal": "Renewal Term",
    "renewal_notice_days": "Notice Period To Terminate Renewal",
    "termination_for_convenience": "Termination For Convenience",
    "anti_assignment": "Anti-Assignment",
    "change_of_control": "Change Of Control",
    "non_compete": "Non-Compete",
    "exclusivity": "Exclusivity",
    "liability_cap": "Cap On Liability",
}
DEFAULT_DATA = Path(__file__).with_name("data") / "cuad_data.zip"
DEFAULT_MANIFEST = Path(__file__).with_name("cuad_manifest.json")
TEST_FILE = "test.json"
# Every contract, one question per category; train_separate_questions.json splits
# answers into separate questions, so the train split is taken from here instead.
ALL_FILE = "CUADv1.json"
DEV_SIZE = 50
_DEV_SEED = "2026"


@dataclass(frozen=True, slots=True)
class GoldSpan:
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Case:
    title: str
    text: str
    gold: dict[str, list[GoldSpan]]


def load_cases(
    data: Path, manifest: Path = DEFAULT_MANIFEST, limit: int | None = None
) -> list[Case]:
    """Read the contracts named in the manifest from CUAD's data.zip (or its test.json)."""
    titles: list[str] = json.loads(manifest.read_text())["contracts"]
    documents = {document["title"]: document for document in _read_split(data)}
    missing = [title for title in titles if title not in documents]
    if missing:
        raise ValueError(
            f"{data}: {len(missing)} manifest contract(s) not found, e.g. {missing[0]!r}"
        )
    return [_case(documents[title]) for title in titles[:limit]]


def load_dev_cases(data: Path, size: int = DEV_SIZE, limit: int | None = None) -> list[Case]:
    """A fixed sample of contracts outside the test split, for tuning prompts.

    The set is the first `size` contracts of CUADv1.json that are not in test.json, ordered
    by the SHA-256 of a fixed seed and the title, so it never changes and never overlaps
    the test set.
    """
    with zipfile.ZipFile(data) as archive:
        names = archive.namelist()
        if ALL_FILE not in names:
            raise ValueError(f"{data}: no {ALL_FILE} to draw a development set from: {names}")
        test_titles = {document["title"] for document in _documents(archive.read(TEST_FILE))}
        documents = _documents(archive.read(ALL_FILE))
    missing = test_titles - {document["title"] for document in documents}
    if missing:
        raise ValueError(
            f"{data}: {len(missing)} test contract(s) are not in {ALL_FILE}, e.g. "
            f"{sorted(missing)[0]!r}, so the sets could overlap"
        )
    candidates = sorted(
        (document for document in documents if document["title"] not in test_titles),
        key=lambda document: hashlib.sha256(f"{_DEV_SEED}:{document['title']}".encode()).digest(),
    )
    return [_case(document) for document in candidates[:size][:limit]]


def _read_split(data: Path) -> list[dict[str, Any]]:
    if data.suffix == ".zip":
        with zipfile.ZipFile(data) as archive:
            raw = archive.read(TEST_FILE)
    else:
        raw = data.read_bytes()
    return _documents(raw)


def _documents(raw: bytes) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = json.loads(raw)["data"]
    return documents


def _case(document: dict[str, Any]) -> Case:
    paragraph = document["paragraphs"][0]
    context: str = paragraph["context"]
    by_category = {qa["id"].rsplit("__", 1)[-1]: qa for qa in paragraph["qas"]}
    gold: dict[str, list[GoldSpan]] = {}
    for field, category in CATEGORIES.items():
        answers = by_category[category]["answers"]
        spans = [
            GoldSpan(
                answer["text"], answer["answer_start"], answer["answer_start"] + len(answer["text"])
            )
            for answer in answers
        ]
        mismatched = [span for span in spans if context[span.start : span.end] != span.text]
        if mismatched:
            raise ValueError(f"{document['title']}: a {category} answer does not match its offsets")
        gold[field] = spans
    return Case(document["title"], context, gold)
