# Vertex AI Vector Search with Metadata Filtering

End-to-end demo showing how to ingest documents into Vertex AI Vector Search with rich metadata, then retrieve them using semantic search combined with metadata filters.

![Architecture](diagrams/architecture_diagram.png)

## What This Demonstrates

1. **Document ingestion**: Upload markdown docs to GCS
2. **Chunking + metadata extraction**: Split documents into chunks, extract structured metadata using both heuristics and Gemini Flash
3. **Embedding**: Generate 768-dimensional embeddings with `text-embedding-005`
4. **Vector Search index**: Create and deploy an index with token and numeric metadata
5. **Filtered retrieval**: Query semantically with metadata filters via the Python SDK
6. **Metadata retrieval via SDK**: Get all stored metadata back from query results using `return_full_datapoint=True` — no external lookup table needed

## Metadata Schema

Each chunk carries two types of metadata, stored as Vector Search `restricts` and `numeric_restricts`:

### Token Filters (`restricts`)

| Namespace | Type | Example | Use Case |
|-----------|------|---------|----------|
| `source_file` | Token | `acme_auth_api.md` | Scope search to a specific document |
| `category` | Token | `api-reference`, `troubleshooting` | Filter by document type |
| `entity` | Token | `OAuth 2.0`, `JWT`, `Rate Limits` | Find chunks mentioning specific concepts |

### Numeric Filters (`numeric_restricts`)

| Namespace | Type | Example | Use Case |
|-----------|------|---------|----------|
| `chunk_index` | Integer | `0`, `1`, `2` | Limit to early/late sections of a doc |
| `char_offset` | Integer | `0`, `1500` | Positional filtering |
| `total_chunks` | Integer | `4`, `5` | Filter by document length |

### JSONL Record Format

```json
{
  "id": "acme_auth_api_chunk_0",
  "embedding": [0.1, 0.2, ...],
  "restricts": [
    {"namespace": "source_file", "allow": ["acme_auth_api.md"]},
    {"namespace": "category", "allow": ["api-reference"]},
    {"namespace": "entity", "allow": ["OAuth 2.0", "JWT", "API Key"]}
  ],
  "numeric_restricts": [
    {"namespace": "chunk_index", "value_int": 0},
    {"namespace": "char_offset", "value_int": 0},
    {"namespace": "total_chunks", "value_int": 4}
  ]
}
```

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager
- GCP project with Vertex AI API enabled
- Application Default Credentials configured (`gcloud auth application-default login`)

## Quick Start

```bash
# Install dependencies
uv sync --no-install-project

# Edit config.py with your project ID and bucket name
vi config.py

# Run the full pipeline
make upload    # Upload sample docs to GCS
make embed     # Chunk, extract metadata, embed, write JSONL
make index     # Create Vector Search index (~5 min)
make deploy    # Deploy index to endpoint (~15-20 min)
make query     # Run demo queries with metadata filters
```

## Pipeline Steps

### Step 1: Upload Documents (`upload_docs.py`)

Uploads 4 synthetic ACME platform docs from `data/documents/` to GCS.

```
$ python upload_docs.py
Created bucket: gs://vertex-vector-metadata-demo
Uploaded: acme_auth_api.md -> gs://vertex-vector-metadata-demo/documents/acme_auth_api.md
...
4 documents uploaded
```

### Step 2: Chunk, Extract Metadata, Embed (`chunk_and_embed.py`)

The core pipeline step:
1. Downloads docs from GCS
2. Chunks with `RecursiveCharacterTextSplitter` (1000 chars, 200 overlap)
3. Extracts metadata per chunk:
   - **Heuristic**: source file, chunk index, character offset, document title
   - **Gemini Flash**: category, entities, summary (structured JSON extraction)
4. Generates embeddings with `text-embedding-005` (768 dimensions)
5. Writes JSONL with `restricts` and `numeric_restricts` to GCS

![Chunk and Embed](screenshots/01_upload_and_embed.png)

### Step 3: Create Index (`create_index.py`)

Creates a Vector Search tree-AH index from the JSONL embeddings in GCS.

### Step 4: Deploy Index (`deploy_index.py`)

Creates a public endpoint and deploys the index to it.

### Step 5: Query with Metadata Filters (`query.py`)

Runs 7 demo queries showing different filter combinations:

| Demo | Query | Filters | What It Shows |
|------|-------|---------|---------------|
| 1 | "How do I authenticate with OAuth?" | None | Pure semantic search across all docs |
| 2 | "How do I authenticate with OAuth?" | `category=api-reference` | Same query, restricted to API docs only |
| 3 | "token expiration and refresh" | `entity=JWT` | Only chunks where Gemini extracted "JWT" as an entity |
| 4 | "error handling and debugging" | `source_file=acme_troubleshooting.md` | Scoped to a single document |
| 5 | "getting started with the SDK" | `chunk_index<=2` | Only the first 3 chunks (introductory content) |
| 6 | "rate limiting errors" | `category=troubleshooting` + `chunk_index<=3` | Combined token + numeric filters |
| 7 | "How do I handle rate limits?" | `return_full_datapoint=True` | **Retrieve metadata directly from SDK response** |

![Token Filters](screenshots/02_query_token_filters.png)
![Numeric Filters](screenshots/03_query_numeric_combined.png)

### Demo 7: Retrieving Metadata Directly from the SDK

By default, `find_neighbors()` only returns the datapoint ID and distance score — the `restricts` and `numeric_restricts` on each `MatchNeighbor` are empty. To get metadata back without an external lookup table, pass **`return_full_datapoint=True`**:

```python
results = endpoint.find_neighbors(
    deployed_index_id="doc_metadata_v1",
    queries=[query_embedding],
    num_neighbors=5,
    return_full_datapoint=True,  # THIS is the key
)

for neighbor in results[0]:
    print(neighbor.id)              # "acme_auth_api_chunk_0"
    print(neighbor.distance)        # 0.6687

    # Token metadata returned by the SDK
    for ns in neighbor.restricts:
        print(ns.name, ns.allow_tokens)
        # "category" ["api-reference"]
        # "entity"   ["OAuth 2.0", "JWT"]

    # Numeric metadata returned by the SDK
    for ns in neighbor.numeric_restricts:
        print(ns.name, ns.value_int)
        # "chunk_index" 0

    # Full embedding vector also returned
    print(len(neighbor.feature_vector))  # 768
```

This means you can store all your chunk metadata as Vector Search `restricts`/`numeric_restricts` during ingestion and retrieve it at query time without maintaining a separate database or lookup table.

![SDK Metadata Retrieval](screenshots/04_sdk_metadata_retrieval.png)

### Step 4b–5b: Private Service Connect (PSC) Deployment

For private network access, you can deploy the same index behind a PSC endpoint:

```bash
make deploy-psc   # Create PSC endpoint + deploy index (~15-30 min)
make query-psc    # Run PSC demo queries
```

#### SDK Limitation: Metadata Retrieval via PSC

**`find_neighbors(return_full_datapoint=True)` does not work for PSC endpoints.**

The Python SDK silently delegates `find_neighbors()` to the gRPC `.match()` method for all private/PSC endpoints. The `.match()` proto has no `return_full_datapoint` field, so `neighbor.restricts`, `neighbor.numeric_restricts`, and `neighbor.feature_vector` all come back as `None`.

#### gRPC Data Plane Workaround

To retrieve metadata behind PSC, bypass the SDK and call the data-plane gRPC `Match` RPC directly with `embedding_enabled=True`:

```python
import grpc
from google.cloud.aiplatform.matching_engine._protos import (
    match_service_pb2,
    match_service_pb2_grpc,
)

# Connect directly to the PSC data-plane IP (port 10000)
channel = grpc.insecure_channel("10.128.0.98:10000")
stub = match_service_pb2_grpc.MatchServiceStub(channel)

# Build request with embedding_enabled=True (the key flag)
match_req = match_service_pb2.MatchRequest(
    deployed_index_id="doc_metadata_psc_v1",
    float_val=query_embedding,      # list[float], 768 dims
    num_neighbors=5,
    embedding_enabled=True,         # THIS returns metadata
)

response = stub.Match(match_req)

# Response has TWO parallel lists — join on id:
#   response.neighbor    → [{id, distance}, ...]
#   response.embeddings  → [{id, restricts, numeric_restricts, float_val}, ...]

neighbor_distances = {n.id: n.distance for n in response.neighbor}

for emb in response.embeddings:
    print(emb.id)                              # "acme_auth_api_chunk_0"
    print(neighbor_distances[emb.id])          # 0.6687

    for r in emb.restricts:
        print(r.name, list(r.allow_tokens))    # "category" ["api-reference"]

    for nr in emb.numeric_restricts:
        print(nr.name, nr.value_int)           # "chunk_index" 0

    print(len(emb.float_val))                  # 768
```

**Key differences from the public endpoint path:**

| | Public Endpoint | PSC Endpoint (workaround) |
|---|---|---|
| API | `find_neighbors()` REST | `stub.Match()` gRPC on PSC IP |
| Flag | `return_full_datapoint=True` | `embedding_enabled=True` |
| Metadata location | `neighbor.restricts` | `response.embeddings[i].restricts` |
| Distance location | `neighbor.distance` | `response.neighbor[i].distance` |
| Proto source | SDK REST client | `aiplatform.matching_engine._protos.match_service_pb2` |

#### PSC Infrastructure Setup

The PSC endpoint requires a forwarding rule connecting your VPC to the service attachment:

```bash
# 1. Create the PSC endpoint (deploy_index_psc.py handles this)
make deploy-psc

# 2. Get the service attachment from the deployed index
gcloud ai index-endpoints describe ENDPOINT_ID \
  --project=PROJECT_ID --region=us-central1 \
  --format="value(deployedIndexes[0].privateEndpoints.serviceAttachment)"

# 3. Reserve an IP and create a forwarding rule
gcloud compute addresses create psc-vector-search-ip \
  --project=PROJECT_ID --region=us-central1 --subnet=default

gcloud compute forwarding-rules create psc-vector-search-fwd \
  --project=PROJECT_ID --region=us-central1 \
  --network=default \
  --address=psc-vector-search-ip \
  --target-service-attachment=SERVICE_ATTACHMENT \
  --allow-psc-global-access
```

`query_psc.py` auto-discovers the PSC IP by looking up forwarding rules targeting the endpoint's service attachment.

#### Security Note: Why `grpc.insecure_channel` Is Safe Here

The name `grpc.insecure_channel` is misleading in this context — the connection is private and secure at the network level:

- **No TLS on the wire, but traffic never leaves your VPC.** The gRPC call goes from your VM through the VPC's internal network to the PSC forwarding rule IP, through the PSC service attachment tunnel, to Google's Vector Search data plane. The entire path is private — no internet-routable traffic is involved.

- **PSC's security model is network-level, not transport-level.** The service attachment only accepts connections from projects in the `project_allowlist` (set during endpoint creation). Only your VPC can reach the PSC IP.

- **This is exactly how the SDK itself works.** The SDK uses the same `grpc.insecure_channel` on port 10000 internally for all PSC/private endpoint calls (see `matching_engine_index_endpoint.py:846`). Our workaround uses the identical transport mechanism — we just construct the `MatchRequest` proto differently (with `embedding_enabled=True` instead of the SDK's default).

- **The forwarding rule connection is explicitly accepted.** The forwarding rule's `pscConnectionStatus: ACCEPTED` confirms Google's side has authorized the connection from your project.

### Interactive Mode

```bash
python query.py --interactive
```

## Key SDK Patterns

### Retrieving metadata from query results

The most important pattern: pass `return_full_datapoint=True` to `find_neighbors()` to get all `restricts` and `numeric_restricts` back on each result. See [Demo 7](#demo-7-retrieving-metadata-directly-from-the-sdk) above.

### Embedding with task types

```python
from vertexai.language_models import TextEmbeddingInput, TextEmbeddingModel

model = TextEmbeddingModel.from_pretrained("text-embedding-005")

# For documents (ingestion)
doc_inputs = [TextEmbeddingInput(text=chunk, task_type="RETRIEVAL_DOCUMENT")]
doc_embeddings = model.get_embeddings(doc_inputs)

# For queries (retrieval) — use RETRIEVAL_QUERY
query_inputs = [TextEmbeddingInput(text=query, task_type="RETRIEVAL_QUERY")]
query_embeddings = model.get_embeddings(query_inputs)
```

### Querying with metadata filters

```python
from google.cloud.aiplatform.matching_engine.matching_engine_index_endpoint import (
    Namespace, NumericNamespace)

# Token filter: category must be "api-reference"
# Numeric filter: chunk_index must be <= 3
results = endpoint.find_neighbors(
    deployed_index_id="doc_metadata_v1",
    queries=[query_embedding],
    num_neighbors=5,
    filter=[
        Namespace("category", allow_tokens=["api-reference"]),
    ],
    numeric_filter=[
        NumericNamespace(name="chunk_index", value_int=3, op="LESS_EQUAL"),
    ],
)
```

### Filter semantics

- **Token filters**: AND across namespaces, OR within a namespace's `allow_tokens` list
- **Numeric filters**: Supports `LESS`, `LESS_EQUAL`, `EQUAL`, `GREATER_EQUAL`, `GREATER`, `NOT_EQUAL`
- **Combined**: Token and numeric filters are AND-ed together

## Project Structure

```
vertex-vector-metadata-26/
├── config.py                  # GCP project, bucket, model, index configuration
├── upload_docs.py             # Step 1: Upload docs to GCS
├── chunk_and_embed.py         # Step 2: Chunk, metadata, embed, write JSONL
├── create_index.py            # Step 3: Create Vector Search index
├── deploy_index.py            # Step 4a: Deploy index to public endpoint
├── deploy_index_psc.py        # Step 4b: Deploy index to PSC endpoint
├── query.py                   # Step 5a: Query via public endpoint
├── query_psc.py               # Step 5b: Query via PSC (incl. gRPC metadata workaround)
├── tests/
│   ├── test_query.py          # 25 tests for query.py
│   └── test_query_psc.py      # 13 tests for query_psc.py
├── Makefile                   # Pipeline targets
├── pyproject.toml             # Dependencies (uv)
├── data/documents/            # Sample synthetic tech docs
│   ├── acme_auth_api.md       # API reference (OAuth, JWT, API keys)
│   ├── acme_billing_guide.md  # Billing guide (subscriptions, invoices)
│   ├── acme_sdk_quickstart.md # SDK tutorial (installation, first calls)
│   └── acme_troubleshooting.md # Troubleshooting (errors, debugging)
└── screenshots/               # Pipeline output screenshots
```

## Configuration

Edit `config.py` to customize:

```python
PROJECT_ID = "your-project-id"
REGION = "us-central1"
BUCKET = "your-bucket-name"
EMBEDDING_MODEL = "text-embedding-005"    # 768 dimensions
GEMINI_MODEL = "gemini-2.0-flash"         # For metadata extraction
CHUNK_SIZE = 1000                          # Characters per chunk
CHUNK_OVERLAP = 200                        # Overlap between chunks
```

## Cleanup

To avoid ongoing charges, delete the deployed index and endpoint:

```bash
gcloud ai index-endpoints undeploy-index INDEX_ENDPOINT_ID \
  --deployed-index-id=doc_metadata_v1 \
  --project=PROJECT_ID --region=us-central1

gcloud ai index-endpoints delete INDEX_ENDPOINT_ID \
  --project=PROJECT_ID --region=us-central1

gcloud ai indexes delete INDEX_ID \
  --project=PROJECT_ID --region=us-central1

gsutil rm -r gs://BUCKET_NAME
```

## Cost Considerations

- **Vector Search index + endpoint**: The primary cost driver. A deployed endpoint with 1 replica runs ~$0.50/hr
- **Embeddings**: `text-embedding-005` costs ~$0.00002 per 1K characters
- **Gemini Flash**: Metadata extraction costs ~$0.075 per 1M input tokens
- **GCS storage**: Negligible for this demo

Tear down the endpoint when not in use.
