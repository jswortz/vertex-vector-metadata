"""Step 1: Upload sample documents from data/documents/ to GCS."""

import glob
import os

from google.cloud import storage

from config import BUCKET, GCS_DOCUMENTS_PREFIX, PROJECT_ID


def ensure_bucket(client: storage.Client, bucket_name: str) -> storage.Bucket:
    bucket = client.bucket(bucket_name)
    if not bucket.exists():
        bucket = client.create_bucket(bucket_name, location="us-central1")
        print(f"Created bucket: gs://{bucket_name}")
    return bucket


def upload_documents():
    client = storage.Client(project=PROJECT_ID)
    bucket = ensure_bucket(client, BUCKET)

    docs_dir = os.path.join(os.path.dirname(__file__), "data", "documents")
    files = glob.glob(os.path.join(docs_dir, "*.md"))

    if not files:
        print(f"No .md files found in {docs_dir}")
        return

    for filepath in sorted(files):
        filename = os.path.basename(filepath)
        blob = bucket.blob(f"{GCS_DOCUMENTS_PREFIX}{filename}")
        blob.upload_from_filename(filepath)
        print(f"Uploaded: {filename} -> gs://{BUCKET}/{GCS_DOCUMENTS_PREFIX}{filename}")

    print(f"\n{len(files)} documents uploaded to gs://{BUCKET}/{GCS_DOCUMENTS_PREFIX}")


if __name__ == "__main__":
    upload_documents()
