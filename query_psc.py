"""Step 5b: Query Vector Search via Private Service Connect.

SDK Limitation & gRPC Workaround
---------------------------------
The Python SDK's ``find_neighbors(return_full_datapoint=True)`` only works
for **public** endpoints.  For PSC endpoints the SDK silently delegates to
the gRPC ``.match()`` method, which has no ``return_full_datapoint``
parameter — so ``restricts``, ``numeric_restricts``, and ``feature_vector``
all come back as ``None``.

Workaround (used in ``query_psc_return_metadata``):
  1. Open a raw ``grpc.insecure_channel`` to the PSC data-plane IP on
     port 10000.
  2. Build a ``MatchRequest`` with ``embedding_enabled=True``.
  3. Call ``stub.Match(request)`` directly.
  4. The response carries *two* parallel lists:
     - ``response.neighbor``   — id + distance (same as the SDK returns)
     - ``response.embeddings`` — id + restricts + numeric_restricts +
       float_val (the full datapoint metadata & vector)
  5. Join the two lists on ``id`` to get distance + metadata together.

The proto types live in the SDK's private module:
  ``google.cloud.aiplatform.matching_engine._protos.match_service_pb2``
"""

import json
import subprocess
import sys

import grpc
import vertexai
from google.cloud import aiplatform, storage
from google.cloud.aiplatform.matching_engine._protos import (
    match_service_pb2,
    match_service_pb2_grpc,
)
from google.cloud.aiplatform.matching_engine.matching_engine_index_endpoint import (
    Namespace,
)
from vertexai.language_models import TextEmbeddingInput, TextEmbeddingModel

from config import (
    BUCKET,
    EMBEDDING_MODEL,
    GCS_CHUNKS_PREFIX,
    PROJECT_ID,
    PSC_DEPLOYED_INDEX_ID,
    PSC_ENDPOINT_DISPLAY_NAME,
    PSC_NETWORK,
    REGION,
)


def load_chunk_lookup() -> dict:
    client = storage.Client(project=PROJECT_ID)
    bucket = client.bucket(BUCKET)
    blob = bucket.blob(f"{GCS_CHUNKS_PREFIX}chunk_lookup.json")
    return json.loads(blob.download_as_text())


def get_psc_endpoint() -> aiplatform.MatchingEngineIndexEndpoint:
    endpoints = aiplatform.MatchingEngineIndexEndpoint.list(filter=f'display_name="{PSC_ENDPOINT_DISPLAY_NAME}"')
    if not endpoints:
        raise RuntimeError(
            f"No PSC endpoint found with name '{PSC_ENDPOINT_DISPLAY_NAME}'. Run deploy_index_psc.py first."
        )
    return aiplatform.MatchingEngineIndexEndpoint(endpoints[0].resource_name)


def discover_psc_ip(endpoint) -> str:
    """Find the PSC forwarding rule IP for this endpoint's service attachment."""
    for d in endpoint.deployed_indexes:
        if d.id == PSC_DEPLOYED_INDEX_ID and d.private_endpoints:
            sa = d.private_endpoints.service_attachment
            if sa:
                result = subprocess.run(
                    [
                        "gcloud",
                        "compute",
                        "forwarding-rules",
                        "list",
                        f"--project={PROJECT_ID}",
                        f"--filter=target~{sa.split('/')[-1]}",
                        "--format=value(IPAddress)",
                    ],
                    capture_output=True,
                    text=True,
                )
                ip = result.stdout.strip()
                if ip:
                    return ip
    raise RuntimeError("Could not discover PSC IP. Create a forwarding rule to the service attachment.")


def embed_query(text: str) -> list[float]:
    model = TextEmbeddingModel.from_pretrained(EMBEDDING_MODEL)
    inputs = [TextEmbeddingInput(text=text, task_type="RETRIEVAL_QUERY")]
    embeddings = model.get_embeddings(inputs)
    return embeddings[0].values


def print_results(results, chunk_lookup: dict, query_text: str, mode: str):
    print(f"\n{'=' * 70}")
    print(f'Query: "{query_text}"')
    print(f"Mode: {mode}")
    print(f"{'=' * 70}")

    if not results or not results[0]:
        print("No results found.")
        return

    for i, neighbor in enumerate(results[0]):
        chunk_id = neighbor.id
        distance = neighbor.distance
        chunk_data = chunk_lookup.get(chunk_id, {})

        print(f"\n--- Result {i + 1} (score: {distance:.4f}) ---")
        print(f"  Chunk ID:    {chunk_id}")
        print(f"  Source:      {chunk_data.get('source_file', 'N/A')}")
        print(f"  Doc Title:   {chunk_data.get('doc_title', 'N/A')}")
        print(f"  Category:    {chunk_data.get('category', 'N/A')}")
        print(f"  Entities:    {', '.join(chunk_data.get('entities', []))}")
        print(f"  Chunk Index: {chunk_data.get('chunk_index', 'N/A')}")
        print(f"  Summary:     {chunk_data.get('summary', 'N/A')}")
        print("  Text preview:")
        text = chunk_data.get("text", "N/A")
        print(f"    {text[:200]}...")


def query_psc_semantic(endpoint, query_text: str, chunk_lookup: dict):
    """Pure semantic search via PSC — no metadata filters."""
    query_embedding = embed_query(query_text)
    results = endpoint.match(
        deployed_index_id=PSC_DEPLOYED_INDEX_ID,
        queries=[query_embedding],
        num_neighbors=5,
    )
    print_results(results, chunk_lookup, query_text, "PSC — Pure Semantic (no filters)")


def query_psc_with_token_filter(
    endpoint, query_text: str, chunk_lookup: dict, category: str = None, source_file: str = None, entity: str = None
):
    """Semantic search via PSC + token-based metadata filter."""
    query_embedding = embed_query(query_text)

    filters = []
    filter_desc = []
    if category:
        filters.append(Namespace("category", allow_tokens=[category]))
        filter_desc.append(f"category={category}")
    if source_file:
        filters.append(Namespace("source_file", allow_tokens=[source_file]))
        filter_desc.append(f"source_file={source_file}")
    if entity:
        filters.append(Namespace("entity", allow_tokens=[entity]))
        filter_desc.append(f"entity={entity}")

    results = endpoint.match(
        deployed_index_id=PSC_DEPLOYED_INDEX_ID,
        queries=[query_embedding],
        num_neighbors=5,
        filter=filters,
    )
    print_results(results, chunk_lookup, query_text, f"PSC — Semantic + Token Filter ({', '.join(filter_desc)})")


def query_psc_return_metadata(endpoint, query_text: str):
    """Retrieve metadata via direct gRPC to the PSC data plane.

    Why not ``find_neighbors(return_full_datapoint=True)``?
    -------------------------------------------------------
    For PSC endpoints the SDK delegates ``find_neighbors`` → ``.match()``,
    and ``.match()`` has no ``return_full_datapoint`` parameter.  As a
    result, ``neighbor.restricts`` / ``neighbor.numeric_restricts`` /
    ``neighbor.feature_vector`` are all ``None``.

    Workaround
    ----------
    Call the data-plane ``Match`` gRPC RPC directly on the PSC IP
    (port 10000) with ``embedding_enabled=True``.  The response splits
    results into two parallel lists:

    * ``response.neighbor``   — ``[{id, distance}, ...]``
    * ``response.embeddings`` — ``[{id, restricts, numeric_restricts,
      float_val}, ...]``

    We join them on ``id`` to reconstruct distance + full metadata.

    Proto source
    ------------
    ``google.cloud.aiplatform.matching_engine._protos.match_service_pb2``
    (ships with ``google-cloud-aiplatform>=1.60``).
    """
    query_embedding = embed_query(query_text)

    ip = endpoint._private_service_connect_ip_address
    channel = grpc.insecure_channel(f"{ip}:10000")
    stub = match_service_pb2_grpc.MatchServiceStub(channel)

    match_req = match_service_pb2.MatchRequest(
        deployed_index_id=PSC_DEPLOYED_INDEX_ID,
        float_val=query_embedding,
        num_neighbors=5,
        embedding_enabled=True,
    )
    response = stub.Match(match_req)

    print(f"\n{'=' * 70}")
    print(f'Query: "{query_text}"')
    print("Mode: PSC — Data Plane Metadata Retrieval (embedding_enabled=True)")
    print(f"{'=' * 70}")

    neighbor_map = {n.id: n.distance for n in response.neighbor}

    for i, emb in enumerate(response.embeddings):
        distance = neighbor_map.get(emb.id, 0.0)
        print(f"\n--- Result {i + 1} (score: {distance:.4f}) ---")
        print(f"  Chunk ID: {emb.id}")

        for r in emb.restricts:
            print(f"  [restrict]         {r.name}: {list(r.allow_tokens)}")

        for nr in emb.numeric_restricts:
            print(f"  [numeric_restrict] {nr.name}: {nr.value_int}")

        print(f"  Embedding dims: {len(emb.float_val)}")


def run_psc_demo_queries(endpoint, chunk_lookup: dict):
    """Run demo queries via PSC demonstrating filters + metadata retrieval."""

    print("\n" + "#" * 70)
    print("# PSC DEMO 1: Pure Semantic Search via PSC")
    print("#" * 70)
    query_psc_semantic(endpoint, "How do I authenticate with OAuth?", chunk_lookup)

    print("\n" + "#" * 70)
    print("# PSC DEMO 2: Semantic + Category Filter via PSC")
    print("#" * 70)
    query_psc_with_token_filter(
        endpoint,
        "How do I authenticate with OAuth?",
        chunk_lookup,
        category="api-reference",
    )

    print("\n" + "#" * 70)
    print("# PSC DEMO 3: Metadata Retrieval via PSC (embedding_enabled=True)")
    print("#" * 70)
    query_psc_return_metadata(endpoint, "How do I handle rate limits?")


def main():
    print("=" * 70)
    print("Step 5b: Query Vector Search via Private Service Connect")
    print("=" * 70)

    aiplatform.init(project=PROJECT_ID, location=REGION)
    vertexai.init(project=PROJECT_ID, location=REGION)

    print(f"\nPSC network: {PSC_NETWORK}")

    print("\nLoading chunk lookup table...")
    chunk_lookup = load_chunk_lookup()
    print(f"Loaded {len(chunk_lookup)} chunks")

    print("\nConnecting to PSC endpoint...")
    endpoint = get_psc_endpoint()
    print(f"Endpoint: {endpoint.resource_name}")

    psc_ip = discover_psc_ip(endpoint)
    print(f"PSC IP: {psc_ip}")
    endpoint._private_service_connect_ip_address = psc_ip

    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        print("\nInteractive mode (PSC). Type a query or 'quit' to exit.")
        while True:
            query_text = input("\nQuery: ").strip()
            if query_text.lower() in ("quit", "exit", "q"):
                break
            query_psc_semantic(endpoint, query_text, chunk_lookup)
    else:
        run_psc_demo_queries(endpoint, chunk_lookup)


if __name__ == "__main__":
    main()
