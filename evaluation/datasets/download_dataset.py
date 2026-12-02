import json
from pathlib import Path
from urllib.request import urlretrieve


BASE_URL = (
    "https://raw.githubusercontent.com/"
    "patronus-ai/financebench/main"
)

DATASET_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = DATASET_DIR / "documents"

FILES = (
    "financebench_open_source.jsonl",
    "financebench_document_information.jsonl",
)


def download_file(url: str, destination: Path) -> None:
    if destination.exists():
        print(f"Already downloaded: {destination.name}")
        return

    temporary_path = destination.with_suffix(".tmp")
    urlretrieve(url, temporary_path)
    temporary_path.replace(destination)

    print(f"Downloaded: {destination.name}")


def download_dataset() -> None:
    for filename in FILES:
        download_file(
            f"{BASE_URL}/data/{filename}",
            DATASET_DIR / filename,
        )


def download_documents() -> None:
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset_path = DATASET_DIR / FILES[0]

    with dataset_path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]

    document_names = {row["doc_name"] for row in records}

    document_names.update(
        evidence["doc_name"]
        for row in records
        for evidence in row["evidence"]
    )

    print(f"Required documents: {len(document_names)}")

    for name in sorted(document_names):
        filename = f"{name}.pdf"

        download_file(
            f"{BASE_URL}/pdfs/{filename}",
            DOCUMENTS_DIR / filename,
        )


if __name__ == "__main__":
    download_dataset()
    download_documents()