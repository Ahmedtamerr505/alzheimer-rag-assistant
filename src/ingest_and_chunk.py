import json
from pathlib import Path
import re
import pymupdf

from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text):
    """
    Clean extracted PDF text while preserving its meaning.
    """

    if not text:
        return ""

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Replace tabs with spaces
    text = text.replace("\t", " ")

    # Remove repeated spaces
    text = re.sub(r"[ ]{2,}", " ", text)

    # Remove spaces around line breaks
    text = re.sub(r" *\n *", "\n", text)

    # Remove excessive empty lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def extract_pages(pdf_path):
    """
    Extract text from a PDF page by page.

    Returns a list of dictionaries containing:
    - text
    - metadata (source and page)
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages = []

    with pymupdf.open(str(pdf_path)) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            # Extract text from the current page
            raw_text = page.get_text("text")

            # Clean extracted text
            text = clean_text(raw_text)

            # Store text and metadata
            page_data = {
                "text": text,
                "metadata": {
                    "source": pdf_path.name,
                    "page": page_number
                }
            }

            pages.append(page_data)

    return pages


def chunk_pages(pages, chunk_size=800, chunk_overlap=150):
    """
    Split extracted pages into smaller chunks.

    Each chunk keeps the original PDF filename
    and page number.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size."
        )

    # Create the text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = []

    # Process each page separately
    for page_data in pages:

        text = page_data["text"]

        # Skip empty pages
        if not text.strip():
            continue

        # Split the page text
        page_chunks = text_splitter.split_text(text)

        # Store each chunk with its original metadata
        for chunk_text in page_chunks:

            if not chunk_text.strip():
                continue
            # Skip chunks that contain only page numbers
            if chunk_text.strip().isdigit():
                continue
            chunk_data = {
                "text": chunk_text,
                "metadata": page_data["metadata"].copy()
            }

            chunks.append(chunk_data)

    return chunks


def extract_and_chunk(
    data_dir="data",
    chunk_size=800,
    chunk_overlap=150
):
    """
    Extract, clean, and split all PDF files in a directory.

    Returns all chunks with their source and page metadata.
    """

    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    pdf_files = sorted(data_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in directory: {data_dir}"
        )

    all_chunks = []

    # Process every PDF file
    for pdf_path in pdf_files:

        print(f"Processing: {pdf_path.name}")

        # Extract text page by page
        pages = extract_pages(pdf_path)

        # Split extracted pages into chunks
        file_chunks = chunk_pages(
            pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        all_chunks.extend(file_chunks)

        print(f"Pages extracted: {len(pages)}")
        print(f"Chunks created: {len(file_chunks)}")

    return all_chunks


def save_chunks(chunks, output_path="data/processed/chunks.json"):
    """
    Save chunks and their metadata to a JSON file.
    """
    output_path = Path(output_path)

    # Create the output directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save chunks using UTF-8 to preserve Arabic and special characters
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"Saved {len(chunks)} chunks to: {output_path}")
