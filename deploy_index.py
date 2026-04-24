"""Step 4: Create an endpoint and deploy the index to it."""

from google.cloud import aiplatform
from config import (
    PROJECT_ID, REGION,
    INDEX_DISPLAY_NAME, ENDPOINT_DISPLAY_NAME, DEPLOYED_INDEX_ID,
)


def get_index() -> aiplatform.MatchingEngineIndex:
    indexes = aiplatform.MatchingEngineIndex.list(
        filter=f'display_name="{INDEX_DISPLAY_NAME}"'
    )
    if not indexes:
        raise RuntimeError(f"No index found with name '{INDEX_DISPLAY_NAME}'. Run create_index.py first.")
    return indexes[0]


def get_or_create_endpoint() -> aiplatform.MatchingEngineIndexEndpoint:
    existing = aiplatform.MatchingEngineIndexEndpoint.list(
        filter=f'display_name="{ENDPOINT_DISPLAY_NAME}"'
    )
    if existing:
        print(f"Using existing endpoint: {existing[0].resource_name}")
        return existing[0]

    print(f"Creating endpoint '{ENDPOINT_DISPLAY_NAME}'...")
    endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
        display_name=ENDPOINT_DISPLAY_NAME,
        public_endpoint_enabled=True,
    )
    print(f"Endpoint created: {endpoint.resource_name}")
    return endpoint


def deploy_index():
    aiplatform.init(project=PROJECT_ID, location=REGION)

    index = get_index()
    print(f"Found index: {index.resource_name}")

    endpoint = get_or_create_endpoint()

    # Check if already deployed
    deployed = endpoint.deployed_indexes
    for d in deployed:
        if d.id == DEPLOYED_INDEX_ID:
            print(f"Index already deployed as '{DEPLOYED_INDEX_ID}'")
            return endpoint

    print(f"\nDeploying index as '{DEPLOYED_INDEX_ID}'...")
    print("This may take 10-20 minutes...")

    endpoint.deploy_index(
        index=index,
        deployed_index_id=DEPLOYED_INDEX_ID,
        min_replica_count=1,
        max_replica_count=1,
    )

    print(f"\nDeployment complete!")
    print(f"Endpoint: {endpoint.resource_name}")
    print(f"Public domain: {endpoint.public_endpoint_domain_name}")
    return endpoint


if __name__ == "__main__":
    print("=" * 60)
    print("Step 4: Deploy Index to Endpoint")
    print("=" * 60)
    deploy_index()
