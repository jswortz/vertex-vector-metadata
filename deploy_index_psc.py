"""Step 4b: Create a PSC endpoint and deploy the index to it."""

from google.cloud import aiplatform

from config import (
    INDEX_DISPLAY_NAME,
    PROJECT_ID,
    PSC_DEPLOYED_INDEX_ID,
    PSC_ENDPOINT_DISPLAY_NAME,
    PSC_NETWORK,
    REGION,
)


def get_index() -> aiplatform.MatchingEngineIndex:
    indexes = aiplatform.MatchingEngineIndex.list(filter=f'display_name="{INDEX_DISPLAY_NAME}"')
    if not indexes:
        raise RuntimeError(f"No index found with name '{INDEX_DISPLAY_NAME}'. Run create_index.py first.")
    return indexes[0]


def get_or_create_psc_endpoint() -> aiplatform.MatchingEngineIndexEndpoint:
    existing = aiplatform.MatchingEngineIndexEndpoint.list(filter=f'display_name="{PSC_ENDPOINT_DISPLAY_NAME}"')
    if existing:
        print(f"Using existing PSC endpoint: {existing[0].resource_name}")
        return existing[0]

    print(f"Creating PSC endpoint '{PSC_ENDPOINT_DISPLAY_NAME}'...")
    endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
        display_name=PSC_ENDPOINT_DISPLAY_NAME,
        private_service_connect_config={
            "enable_private_service_connect": True,
            "project_allowlist": [PROJECT_ID],
        },
    )
    print(f"PSC endpoint created: {endpoint.resource_name}")
    return endpoint


def deploy_index_psc():
    aiplatform.init(project=PROJECT_ID, location=REGION)

    index = get_index()
    print(f"Found index: {index.resource_name}")

    endpoint = get_or_create_psc_endpoint()

    deployed = endpoint.deployed_indexes
    for d in deployed:
        if d.id == PSC_DEPLOYED_INDEX_ID:
            print(f"Index already deployed as '{PSC_DEPLOYED_INDEX_ID}'")
            return endpoint

    print(f"\nDeploying index as '{PSC_DEPLOYED_INDEX_ID}' with PSC automation...")
    print(f"PSC network: {PSC_NETWORK}")
    print("This may take 15-30 minutes...")

    endpoint.deploy_index(
        index=index,
        deployed_index_id=PSC_DEPLOYED_INDEX_ID,
        min_replica_count=1,
        max_replica_count=1,
        deploy_request_timeout=1800,
    )

    print("\nPSC deployment complete!")
    print(f"Endpoint: {endpoint.resource_name}")
    return endpoint


if __name__ == "__main__":
    print("=" * 60)
    print("Step 4b: Deploy Index to PSC Endpoint")
    print("=" * 60)
    deploy_index_psc()
