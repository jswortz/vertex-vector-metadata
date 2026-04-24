"""Step 2: Read docs from GCS, chunk, extract metadata, embed, write JSONL."""

import json
import re

import vertexai
from google import genai
from google.cloud import storage
from google.genai.types import GenerateContentConfig
from langchain_text_splitters import RecursiveCharacterTextSplitter
from vertexai.language_models import TextEmbeddingInput, TextEmbeddingModel

from config import (
    BUCKET,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    GCS_CHUNKS_PREFIX,
    GCS_DOCUMENTS_PREFIX,
    GCS_EMBEDDINGS_PREFIX,
    GEMINI_MODEL,
    PROJECT_ID,
    REGION,
)

METADATA_PROMPT = """Extract metadata from this document chunk as JSON with exactly these fields:
- "category": one of "api-reference", "guide", "tutorial", "troubleshooting"
- "entities": list of 3-8 key technical terms, product names, or concepts mentioned
- "summary": a single sentence summarizing this chunk

Respond with ONLY valid JSON, no markdown fences.

Chunk:
{text}"""


def download_documents() -> list[dict]:
    client = storage.Client(project=PROJECT_ID)
    bucket = client.bucket(BUCKET)
    blobs = list(bucket.list_blobs(prefix=GCS_DOCUMENTS_PREFIX))
    docs = []
    for blob in blobs:
        if blob.name.endswith(".md"):
            text = blob.download_as_text()
            filename = blob.name.split("/")[-1]
            docs.append({"filename": filename, "text": text})
            print(f"Downloaded: {filename} ({len(text)} chars)")
    return docs


def extract_title(text: str) -> str:
    match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    return match.group(1).strip() if match else "Untitled"


def chunk_documents(docs: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = []
    for doc in docs:
        title = extract_title(doc["text"])
        splits = splitter.create_documents(
            [doc["text"]],
            metadatas=[{"source_file": doc["filename"], "doc_title": title}],
        )
        for i, split in enumerate(splits):
            chunk_id = f"{doc['filename'].replace('.md', '')}_chunk_{i}"
            chunks.append(
                {
                    "id": chunk_id,
                    "text": split.page_content,
                    "source_file": doc["filename"],
                    "doc_title": title,
                    "chunk_index": i,
                    "char_offset": split.metadata.get("start_index", 0),
                    "total_chunks": len(splits),
                }
            )
    print(f"\nChunked {len(docs)} documents into {len(chunks)} chunks")
    return chunks


def extract_metadata_gemini(chunks: list[dict]) -> list[dict]:
    client = genai.Client(vertexai=True, project=PROJECT_ID, location=REGION)
    for i, chunk in enumerate(chunks):
        prompt = METADATA_PROMPT.format(text=chunk["text"][:2000])
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=GenerateContentConfig(temperature=0.0),
            )
            raw = response.text.strip()
            raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            metadata = json.loads(raw)
            chunk["category"] = metadata.get("category", "guide")
            chunk["entities"] = metadata.get("entities", [])
            chunk["summary"] = metadata.get("summary", "")
        except Exception as e:
            print(f"  Warning: Gemini extraction failed for {chunk['id']}: {e}")
            chunk["category"] = "guide"
            chunk["entities"] = []
            chunk["summary"] = ""
        if (i + 1) % 5 == 0:
            print(f"  Extracted metadata for {i + 1}/{len(chunks)} chunks")
    print(f"Metadata extraction complete for {len(chunks)} chunks")
    return chunks


def generate_embeddings(chunks: list[dict]) -> list[dict]:
    vertexai.init(project=PROJECT_ID, location=REGION)
    model = TextEmbeddingModel.from_pretrained(EMBEDDING_MODEL)

    for batch_start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[batch_start : batch_start + EMBEDDING_BATCH_SIZE]
        inputs = [TextEmbeddingInput(text=c["text"], task_type="RETRIEVAL_DOCUMENT") for c in batch]
        embeddings = model.get_embeddings(inputs)
        for chunk, emb in zip(batch, embeddings):
            chunk["embedding"] = emb.values
        print(f"  Embedded {min(batch_start + EMBEDDING_BATCH_SIZE, len(chunks))}/{len(chunks)} chunks")

    print(f"Embedding complete: {len(chunks)} chunks, dim={len(chunks[0]['embedding'])}")
    return chunks


def build_jsonl_record(chunk: dict) -> dict:
    restricts = [
        {"namespace": "source_file", "allow": [chunk["source_file"]]},
        {"namespace": "category", "allow": [chunk["category"]]},
    ]
    if chunk.get("entities"):
        restricts.append({"namespace": "entity", "allow": chunk["entities"]})

    numeric_restricts = [
        {"namespace": "chunk_index", "value_int": chunk["chunk_index"]},
        {"namespace": "char_offset", "value_int": chunk["char_offset"]},
        {"namespace": "total_chunks", "value_int": chunk["total_chunks"]},
    ]

    return {
        "id": chunk["id"],
        "embedding": chunk["embedding"],
        "restricts": restricts,
        "numeric_restricts": numeric_restricts,
    }


def upload_results(chunks: list[dict]):
    client = storage.Client(project=PROJECT_ID)
    bucket = client.bucket(BUCKET)

    # Upload JSONL for Vector Search ingestion
    jsonl_lines = [json.dumps(build_jsonl_record(c)) for c in chunks]
    jsonl_content = "\n".join(jsonl_lines)
    blob = bucket.blob(f"{GCS_EMBEDDINGS_PREFIX}embeddings.json")
    blob.upload_from_string(jsonl_content, content_type="application/jsonl")
    print(f"Uploaded JSONL ({len(chunks)} records) to gs://{BUCKET}/{GCS_EMBEDDINGS_PREFIX}embeddings.json")

    # Upload chunk text + metadata as a lookup table for query results
    chunk_lookup = {}
    for c in chunks:
        chunk_lookup[c["id"]] = {
            "text": c["text"],
            "source_file": c["source_file"],
            "doc_title": c["doc_title"],
            "category": c["category"],
            "entities": c.get("entities", []),
            "summary": c.get("summary", ""),
            "chunk_index": c["chunk_index"],
            "char_offset": c["char_offset"],
        }
    blob = bucket.blob(f"{GCS_CHUNKS_PREFIX}chunk_lookup.json")
    blob.upload_from_string(json.dumps(chunk_lookup, indent=2), content_type="application/json")
    print(f"Uploaded chunk lookup to gs://{BUCKET}/{GCS_CHUNKS_PREFIX}chunk_lookup.json")


def main():
    print("=" * 60)
    print("Step 2: Chunk, Extract Metadata, Embed")
    print("=" * 60)

    print("\n--- Downloading documents from GCS ---")
    docs = download_documents()

    print("\n--- Chunking documents ---")
    chunks = chunk_documents(docs)

    print("\n--- Extracting metadata with Gemini ---")
    chunks = extract_metadata_gemini(chunks)

    print("\n--- Generating embeddings ---")
    chunks = generate_embeddings(chunks)

    print("\n--- Uploading results to GCS ---")
    upload_results(chunks)

    print("\n--- Sample record ---")
    sample = build_jsonl_record(chunks[0])
    sample_display = {k: v for k, v in sample.items() if k != "embedding"}
    sample_display["embedding"] = f"[{len(sample['embedding'])} dimensions]"
    print(json.dumps(sample_display, indent=2))

    print(f"\nDone! {len(chunks)} chunks ready for indexing.")


if __name__ == "__main__":
    main()
