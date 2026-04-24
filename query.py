"""Step 5: Query Vector Search with semantic search and metadata filters."""

import json
import sys
from google.cloud import aiplatform, storage
from google.cloud.aiplatform.matching_engine.matching_engine_index_endpoint import (
    Namespace,
    NumericNamespace,
)
import vertexai
from vertexai.language_models import TextEmbeddingInput, TextEmbeddingModel
from config import (
    PROJECT_ID, REGION, BUCKET,
    GCS_CHUNKS_PREFIX,
    EMBEDDING_MODEL, ENDPOINT_DISPLAY_NAME, DEPLOYED_INDEX_ID,
)


def load_chunk_lookup() -> dict:
    client = storage.Client(project=PROJECT_ID)
    bucket = client.bucket(BUCKET)
    blob = bucket.blob(f"{GCS_CHUNKS_PREFIX}chunk_lookup.json")
    return json.loads(blob.download_as_text())


def get_endpoint() -> aiplatform.MatchingEngineIndexEndpoint:
    endpoints = aiplatform.MatchingEngineIndexEndpoint.list(
        filter=f'display_name="{ENDPOINT_DISPLAY_NAME}"'
    )
    if not endpoints:
        raise RuntimeError(f"No endpoint found with name '{ENDPOINT_DISPLAY_NAME}'. Run deploy_index.py first.")
    return aiplatform.MatchingEngineIndexEndpoint(endpoints[0].resource_name)


def embed_query(text: str) -> list[float]:
    model = TextEmbeddingModel.from_pretrained(EMBEDDING_MODEL)
    inputs = [TextEmbeddingInput(text=text, task_type="RETRIEVAL_QUERY")]
    embeddings = model.get_embeddings(inputs)
    return embeddings[0].values


def print_results(results, chunk_lookup: dict, query_text: str, mode: str):
    print(f"\n{'=' * 70}")
    print(f"Query: \"{query_text}\"")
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
        print(f"  Text preview:")
        text = chunk_data.get("text", "N/A")
        print(f"    {text[:200]}...")


def query_pure_semantic(endpoint, query_text: str, chunk_lookup: dict):
    """Mode 1: Pure semantic search — no metadata filters."""
    query_embedding = embed_query(query_text)
    results = endpoint.find_neighbors(
        deployed_index_id=DEPLOYED_INDEX_ID,
        queries=[query_embedding],
        num_neighbors=5,
    )
    print_results(results, chunk_lookup, query_text, "Pure Semantic (no filters)")


def query_with_token_filter(endpoint, query_text: str, chunk_lookup: dict,
                            category: str = None, source_file: str = None, entity: str = None):
    """Mode 2: Semantic search + token-based metadata filter."""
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
        deployed_index_id=DEPLOYED_INDEX_ID,
        queries=[query_embedding],
        num_neighbors=5,
        filter=filters,
    )
    print_results(results, chunk_lookup, query_text,
                  f"Semantic + Token Filter ({', '.join(filter_desc)})")


def query_with_numeric_filter(endpoint, query_text: str, chunk_lookup: dict,
                              max_chunk_index: int = None):
    """Mode 3: Semantic search + numeric metadata filter."""
    query_embedding = embed_query(query_text)

    numeric_filters = []
    filter_desc = []
    if max_chunk_index is not None:
        numeric_filters.append(
            NumericNamespace(name="chunk_index", value_int=max_chunk_index, op="LESS_EQUAL")
        )
        filter_desc.append(f"chunk_index<={max_chunk_index}")

    results = endpoint.find_neighbors(
        deployed_index_id=DEPLOYED_INDEX_ID,
        queries=[query_embedding],
        num_neighbors=5,
        numeric_filter=numeric_filters,
    )
    print_results(results, chunk_lookup, query_text,
                  f"Semantic + Numeric Filter ({', '.join(filter_desc)})")


def query_combined(endpoint, query_text: str, chunk_lookup: dict,
                   category: str = None, max_chunk_index: int = None):
    """Mode 4: Semantic search + both token and numeric filters."""
    query_embedding = embed_query(query_text)

    filters = []
    numeric_filters = []
    filter_desc = []

    if category:
        filters.append(Namespace("category", allow_tokens=[category]))
        filter_desc.append(f"category={category}")
    if max_chunk_index is not None:
        numeric_filters.append(
            NumericNamespace(name="chunk_index", value_int=max_chunk_index, op="LESS_EQUAL")
        )
        filter_desc.append(f"chunk_index<={max_chunk_index}")

    results = endpoint.find_neighbors(
        deployed_index_id=DEPLOYED_INDEX_ID,
        queries=[query_embedding],
        num_neighbors=5,
        filter=filters if filters else None,
        numeric_filter=numeric_filters if numeric_filters else None,
    )
    print_results(results, chunk_lookup, query_text,
                  f"Semantic + Combined Filters ({', '.join(filter_desc)})")


def query_return_metadata(endpoint, query_text: str):
    """Mode 5: Retrieve metadata directly from the SDK response.

    Uses return_full_datapoint=True so that restricts and numeric_restricts
    come back on each MatchNeighbor — no external lookup table needed.
    """
    query_embedding = embed_query(query_text)

    results = endpoint.find_neighbors(
        deployed_index_id=DEPLOYED_INDEX_ID,
        queries=[query_embedding],
        num_neighbors=5,
        return_full_datapoint=True,
    )

    print(f"\n{'=' * 70}")
    print(f"Query: \"{query_text}\"")
    print(f"Mode: SDK Metadata Retrieval (return_full_datapoint=True)")
    print(f"{'=' * 70}")

    for i, neighbor in enumerate(results[0]):
        print(f"\n--- Result {i + 1} (score: {neighbor.distance:.4f}) ---")
        print(f"  Chunk ID: {neighbor.id}")

        # Token metadata returned directly by the SDK
        for ns in neighbor.restricts:
            print(f"  [restrict]         {ns.name}: {ns.allow_tokens}")

        # Numeric metadata returned directly by the SDK
        for ns in neighbor.numeric_restricts:
            print(f"  [numeric_restrict] {ns.name}: {ns.value_int}")

        print(f"  Embedding dims: {len(neighbor.feature_vector)}")


def run_demo_queries(endpoint, chunk_lookup: dict):
    """Run a curated set of queries demonstrating all filter modes."""

    print("\n" + "#" * 70)
    print("# DEMO 1: Pure Semantic Search")
    print("#" * 70)
    query_pure_semantic(endpoint, "How do I authenticate with OAuth?", chunk_lookup)

    print("\n" + "#" * 70)
    print("# DEMO 2: Semantic + Category Filter (api-reference only)")
    print("#" * 70)
    query_with_token_filter(
        endpoint, "How do I authenticate with OAuth?", chunk_lookup,
        category="api-reference",
    )

    print("\n" + "#" * 70)
    print("# DEMO 3: Semantic + Entity Filter (only chunks mentioning 'JWT')")
    print("#" * 70)
    query_with_token_filter(
        endpoint, "token expiration and refresh", chunk_lookup,
        entity="JWT",
    )

    print("\n" + "#" * 70)
    print("# DEMO 4: Semantic + Source File Filter")
    print("#" * 70)
    query_with_token_filter(
        endpoint, "error handling and debugging", chunk_lookup,
        source_file="acme_troubleshooting.md",
    )

    print("\n" + "#" * 70)
    print("# DEMO 5: Semantic + Numeric Filter (first 3 chunks only)")
    print("#" * 70)
    query_with_numeric_filter(
        endpoint, "getting started with the SDK", chunk_lookup,
        max_chunk_index=2,
    )

    print("\n" + "#" * 70)
    print("# DEMO 6: Semantic + Combined Filters (troubleshooting, early chunks)")
    print("#" * 70)
    query_combined(
        endpoint, "rate limiting errors", chunk_lookup,
        category="troubleshooting",
        max_chunk_index=3,
    )

    print("\n" + "#" * 70)
    print("# DEMO 7: Retrieve Metadata Directly from SDK Response")
    print("# Uses return_full_datapoint=True — no lookup table needed")
    print("#" * 70)
    query_return_metadata(endpoint, "How do I handle rate limits?")


def main():
    print("=" * 70)
    print("Step 5: Query Vector Search with Metadata Filters")
    print("=" * 70)

    aiplatform.init(project=PROJECT_ID, location=REGION)
    vertexai.init(project=PROJECT_ID, location=REGION)

    print("\nLoading chunk lookup table...")
    chunk_lookup = load_chunk_lookup()
    print(f"Loaded {len(chunk_lookup)} chunks")

    print("\nConnecting to endpoint...")
    endpoint = get_endpoint()
    print(f"Endpoint: {endpoint.resource_name}")

    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        print("\nInteractive mode. Type a query or 'quit' to exit.")
        while True:
            query_text = input("\nQuery: ").strip()
            if query_text.lower() in ("quit", "exit", "q"):
                break
            query_pure_semantic(endpoint, query_text, chunk_lookup)
    else:
        run_demo_queries(endpoint, chunk_lookup)


if __name__ == "__main__":
    main()
