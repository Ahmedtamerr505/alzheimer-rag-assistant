from src.ingest_and_chunk import extract_and_chunk, save_chunks

# Extract text from PDFs and split it into chunks
chunks = extract_and_chunk(
    data_dir="data",
    chunk_size=800,
    chunk_overlap=150
)

# Save all chunks into a JSON file
save_chunks(chunks)

print("Export completed successfully!")
