"""Prepare reproducible development and test splits for FinanceBench."""

import json
import random
from pathlib import Path


DATASET_DIR = Path(__file__).resolve().parent
DATASET_PATH = DATASET_DIR / "financebench_open_source.jsonl"

RANDOM_SEED = 42
DEV_RATIO = 2 / 3


def load_dataset(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def save_dataset(records: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_source_documents(record: dict) -> set[str]:
    return {record["doc_name"]} | {
        evidence["doc_name"]
        for evidence in record["evidence"]
    }


def split_dataset(records: list[dict]) -> tuple[list[dict], list[dict]]:
    groups = []

    for record in records:
        documents = get_source_documents(record)
        matching = [
            group for group in groups
            if group[0] & documents
        ]

        merged_records = [record]

        for group in matching:
            documents.update(group[0])
            merged_records.extend(group[1])
            groups.remove(group)

        groups.append((documents, merged_records))

    random.Random(RANDOM_SEED).shuffle(groups)

    target = len(records) * DEV_RATIO
    dev, test = [], []

    for _, group_records in groups:
        if len(dev) < target:
            dev.extend(group_records)
        else:
            test.extend(group_records)

    return dev, test


def prepare_dataset() -> None:
    records = load_dataset(DATASET_PATH)
    dev, test = split_dataset(records)

    dev_documents = set().union(
        *(get_source_documents(row) for row in dev)
    )
    test_documents = set().union(
        *(get_source_documents(row) for row in test)
    )

    if not dev or not test:
        raise ValueError("Both splits must contain records.")

    if dev_documents & test_documents:
        raise ValueError("Document overlap detected.")

    save_dataset(dev, DATASET_DIR / "dev.jsonl")
    save_dataset(test, DATASET_DIR / "test.jsonl")

    print(f"Total questions: {len(records)}")
    print(f"Development questions: {len(dev)}")
    print(f"Test questions: {len(test)}")
    print(f"Development documents: {len(dev_documents)}")
    print(f"Test documents: {len(test_documents)}")
    print("Document overlap: 0")


if __name__ == "__main__":
    prepare_dataset()