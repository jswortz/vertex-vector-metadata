"""Step 3: Create a Vertex AI Vector Search index from JSONL in GCS."""

import time
from google.cloud import aiplatform
from config import (
    PROJECT_ID, REGION, BUCKET,
    GCS_EMBEDDINGS_PREFIX, EMBEDDING_DIMENSIONS,
    INDEX_DISPLAY_NAME,
)


def create_index():
    aiplatform.init(project=PROJECT_ID, location=REGION)

    # Check for existing index with same name
    existing = aiplatform.MatchingEngineIndex.list(
        filter=f'display_name="{INDEX_DISPLAY_NAME}"'
    )
    if existing:
        print(f"Index already exists: {existing[0].resource_name}")
        print("Delete it first or use a different INDEX_DISPLAY_NAME in config.py")
        return existing[0]

    print(f"Creating index '{INDEX_DISPLAY_NAME}'...")
    print(f"  Source: gs://{BUCKET}/{GCS_EMBEDDINGS_PREFIX}")
    print(f"  Dimensions: {EMBEDDING_DIMENSIONS}")

    index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
        display_name=INDEX_DISPLAY_NAME,
        contents_delta_uri=f"gs://{BUCKET}/{GCS_EMBEDDINGS_PREFIX}",
        dimensions=EMBEDDING_DIMENSIONS,
        approximate_neighbors_count=150,
        leaf_node_embedding_count=500,
        leaf_nodes_to_search_percent=80,
        distance_measure_type="DOT_PRODUCT_DISTANCE",
        index_update_method="STREAM_UPDATE",
        shard_size="SHARD_SIZE_SMALL",
    )

    print(f"\nIndex created: {index.resource_name}")
    print(f"Display name: {index.display_name}")
    return index


if __name__ == "__main__":
    print("=" * 60)
    print("Step 3: Create Vector Search Index")
    print("=" * 60)
    create_index()
