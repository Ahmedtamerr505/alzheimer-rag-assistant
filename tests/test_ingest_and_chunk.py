
import json
from pathlib import Path

from src.ingest_and_chunk import extract_and_chunk


def test_extract_and_chunk():
    chunks = extract_and_chunk(
        data_dir="data",
        chunk_size=800,
        chunk_overlap=150
    )

    # Make sure chunks were created
    assert len(chunks) > 0

    # Make sure every chunk has non-empty text
    assert all(
        isinstance(chunk["text"], str) and chunk["text"].strip()
        for chunk in chunks
    )

    # Make sure every chunk has valid metadata
    for chunk in chunks:
        assert chunk["metadata"]["source"]
        assert isinstance(chunk["metadata"]["page"], int)
        assert chunk["metadata"]["page"] >= 1

    # Make sure no chunk exceeds the configured size
    assert all(len(chunk["text"]) <= 800 for chunk in chunks)

    # Make sure all expected PDF files were processed
    expected_sources = {
        "caregiver_guide.pdf",
        "early_signs_stages.pdf",
        "reducing_the_Risk_of_Cognitive_Decline_and_Dementia.pdf",
        "understanding_alzheimers.pdf"
    }

    actual_sources = {
        chunk["metadata"]["source"]
        for chunk in chunks
    }

    assert actual_sources == expected_sources


def test_saved_chunks_file():
    file_path = Path("data/processed/chunks.json")

    # Make sure the JSON file exists
    assert file_path.exists()

    # Load saved chunks
    with file_path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    # Make sure the file contains valid chunks
    assert isinstance(chunks, list)
    assert len(chunks) > 0

    for chunk in chunks:
        assert isinstance(chunk["text"], str)
        assert chunk["text"].strip()

        assert isinstance(chunk["metadata"], dict)
        assert chunk["metadata"]["source"]
        assert isinstance(chunk["metadata"]["page"], int)
        assert chunk["metadata"]["page"] >= 1

    print(f"\nVerified {len(chunks)} chunks successfully!")
