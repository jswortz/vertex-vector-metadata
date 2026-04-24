"""Step 5b: Query Vector Search via Private Service Connect."""

import json
import sys

import vertexai
from google.cloud import aiplatform, storage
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
    results = endpoint.find_neighbors(
        deployed_index_id=PSC_DEPLOYED_INDEX_ID,
        queries=[query_embedding],
        num_neighbors=5,
        psc_network=PSC_NETWORK,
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

    results = endpoint.find_neighbors(
        deployed_index_id=PSC_DEPLOYED_INDEX_ID,
        queries=[query_embedding],
        num_neighbors=5,
        filter=filters,
        psc_network=PSC_NETWORK,
    )
    print_results(results, chunk_lookup, query_text, f"PSC — Semantic + Token Filter ({', '.join(filter_desc)})")


def query_psc_return_metadata(endpoint, query_text: str):
    """Retrieve metadata directly from SDK response via PSC.

    Uses return_full_datapoint=True so that restricts and numeric_restricts
    come back on each MatchNeighbor — no external lookup table needed.
    """
    query_embedding = embed_query(query_text)

    results = endpoint.find_neighbors(
        deployed_index_id=PSC_DEPLOYED_INDEX_ID,
        queries=[query_embedding],
        num_neighbors=5,
        return_full_datapoint=True,
        psc_network=PSC_NETWORK,
    )

    print(f"\n{'=' * 70}")
    print(f'Query: "{query_text}"')
    print("Mode: PSC — SDK Metadata Retrieval (return_full_datapoint=True)")
    print(f"{'=' * 70}")

    for i, neighbor in enumerate(results[0]):
        print(f"\n--- Result {i + 1} (score: {neighbor.distance:.4f}) ---")
        print(f"  Chunk ID: {neighbor.id}")

        for ns in neighbor.restricts:
            print(f"  [restrict]         {ns.name}: {ns.allow_tokens}")

        for ns in neighbor.numeric_restricts:
            print(f"  [numeric_restrict] {ns.name}: {ns.value_int}")

        print(f"  Embedding dims: {len(neighbor.feature_vector)}")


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
    print("# PSC DEMO 3: Metadata Retrieval via PSC (return_full_datapoint=True)")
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
