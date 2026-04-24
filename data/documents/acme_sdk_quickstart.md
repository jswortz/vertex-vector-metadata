# ACME Python SDK Quickstart

## Overview

The ACME Python SDK provides a convenient interface to all ACME platform services. This quickstart walks you through installation, client setup, and your first API calls.

## Installation

Install the SDK using pip:

```bash
pip install acme-sdk
```

Or with optional dependencies for async support:

```bash
pip install acme-sdk[async]
```

The SDK requires Python 3.9 or later. It has minimal dependencies: `httpx`, `pydantic`, and `cryptography`.

## Client Setup

Initialize the ACME client with your API key:

```python
from acme_sdk import AcmeClient

client = AcmeClient(api_key="ak_live_xxxxxxxxxxxx")
```

For OAuth-based authentication:

```python
from acme_sdk import AcmeClient

client = AcmeClient(
    client_id="your-client-id",
    client_secret="your-client-secret"
)
client.authenticate()
```

### Environment Variables

The SDK reads configuration from environment variables when explicit values are not provided:

| Variable | Description |
|----------|-------------|
| `ACME_API_KEY` | API key for authentication |
| `ACME_CLIENT_ID` | OAuth client ID |
| `ACME_CLIENT_SECRET` | OAuth client secret |
| `ACME_BASE_URL` | API base URL (default: https://api.acme.dev) |
| `ACME_TIMEOUT` | Request timeout in seconds (default: 30) |

## Making Your First API Call

### List Resources

```python
resources = client.resources.list(limit=10)
for r in resources:
    print(f"{r.id}: {r.name} ({r.status})")
```

### Create a Resource

```python
resource = client.resources.create(
    name="my-first-resource",
    type="compute",
    config={"region": "us-east-1", "size": "small"}
)
print(f"Created: {resource.id}")
```

### Async Usage

```python
import asyncio
from acme_sdk import AsyncAcmeClient

async def main():
    client = AsyncAcmeClient(api_key="ak_live_xxxxxxxxxxxx")
    resources = await client.resources.list()
    await client.close()

asyncio.run(main())
```

## Error Handling

The SDK raises typed exceptions for different error categories:

```python
from acme_sdk.exceptions import (
    AuthenticationError,
    RateLimitError,
    NotFoundError,
    ValidationError
)

try:
    resource = client.resources.get("nonexistent-id")
except NotFoundError:
    print("Resource not found")
except RateLimitError as e:
    print(f"Rate limited. Retry after {e.retry_after}s")
except AuthenticationError:
    print("Invalid credentials")
```

## Pagination

All list endpoints support cursor-based pagination:

```python
page = client.resources.list(limit=50)
while page:
    for resource in page.items:
        process(resource)
    page = page.next_page()
```

## Logging and Debugging

Enable debug logging to see request/response details:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

client = AcmeClient(api_key="...", debug=True)
```

This outputs HTTP method, URL, headers (with redacted auth), request body, response status, and timing information.

## Next Steps

- Read the [Auth API Reference](acme_auth_api.md) for authentication details
- Review [Billing Guide](acme_billing_guide.md) for pricing information
- Check [Troubleshooting](acme_troubleshooting.md) for common issues
