PROJECT_ID = "wortz-project-352116"
REGION = "us-central1"
BUCKET = "vertex-vector-metadata-demo"

EMBEDDING_MODEL = "text-embedding-005"
EMBEDDING_DIMENSIONS = 768
EMBEDDING_BATCH_SIZE = 250

INDEX_DISPLAY_NAME = "doc-metadata-index"
ENDPOINT_DISPLAY_NAME = "doc-metadata-endpoint"
DEPLOYED_INDEX_ID = "doc_metadata_v1"

PSC_ENDPOINT_DISPLAY_NAME = "doc-metadata-endpoint-psc"
PSC_DEPLOYED_INDEX_ID = "doc_metadata_psc_v1"
PROJECT_NUMBER = "679926387543"
PSC_NETWORK = f"projects/{PROJECT_NUMBER}/global/networks/default"

GCS_DOCUMENTS_PREFIX = "documents/"
GCS_EMBEDDINGS_PREFIX = "embeddings/"
GCS_CHUNKS_PREFIX = "chunks/"

GEMINI_MODEL = "gemini-2.0-flash"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
