# ACME Platform Troubleshooting Guide

## Overview

This guide covers common issues encountered when using the ACME platform, including error diagnosis, performance troubleshooting, and recovery procedures.

## Common Error Codes

### HTTP 401 — Unauthorized

**Cause**: Invalid or expired authentication credentials.

**Resolution**:
1. Check that your API key is valid and not revoked in the Developer Console
2. If using OAuth, verify your access token has not expired
3. Ensure the `Authorization` header format is correct: `Bearer <token>`
4. For service accounts, confirm the key file path in `ACME_CREDENTIALS_FILE`

```python
from acme_sdk import AcmeClient

client = AcmeClient(api_key="ak_live_xxxx")
status = client.auth.check()
print(f"Auth valid: {status.valid}, expires: {status.expires_at}")
```

### HTTP 429 — Rate Limited

**Cause**: Too many requests in the current time window.

**Resolution**:
1. Check the `Retry-After` response header for wait time
2. Implement exponential backoff in your client code
3. Consider upgrading your subscription tier for higher limits
4. Use batch endpoints where available to reduce request count

The SDK includes automatic retry with backoff:

```python
client = AcmeClient(
    api_key="...",
    max_retries=3,
    retry_backoff_factor=2.0
)
```

### HTTP 403 — Forbidden

**Cause**: The authenticated user lacks permission for the requested action.

**Resolution**:
1. Verify the user's role assignments in Admin Console > Team > Roles
2. Check that the API key has the required scopes
3. For multi-tenant access, confirm organization membership
4. Review the audit log for recent permission changes

### HTTP 500 — Internal Server Error

**Cause**: Unexpected server-side error.

**Resolution**:
1. Check the [ACME Status Page](https://status.acme.dev) for ongoing incidents
2. Retry the request — transient errors often resolve within seconds
3. If persistent, capture the `X-Request-Id` header and contact support
4. Review your request payload for edge cases (very large payloads, special characters)

## Performance Issues

### Slow API Responses

If API calls are consistently slow:

1. **Check region**: Ensure you're hitting the nearest API endpoint. Use `ACME_BASE_URL` to specify a regional endpoint (e.g., `https://api-eu.acme.dev`)
2. **Connection pooling**: The SDK reuses connections by default. If you're creating new clients per request, switch to a singleton pattern
3. **Payload size**: Large response payloads slow down transfers. Use field selection to request only needed fields: `client.resources.list(fields=["id", "name", "status"])`
4. **Pagination**: Don't fetch all records at once. Use pagination with reasonable page sizes (50-100 items)

### High Latency in Batch Operations

For batch processing:
- Use the async client for concurrent requests
- Limit concurrency to 10 parallel requests to avoid rate limits
- Use the dedicated batch API endpoints which process up to 1000 items per call

## Debugging Checklist

When reporting issues to ACME support, include:

1. **Request ID**: Found in the `X-Request-Id` response header
2. **Timestamp**: When the error occurred (UTC)
3. **SDK version**: Run `python -c "import acme_sdk; print(acme_sdk.__version__)"`
4. **Error response**: Full response body, not just the status code
5. **Reproduction steps**: Minimal code to reproduce the issue

## Recovery Procedures

### Recovering from Token Expiration

If your refresh token has also expired (after 30 days of inactivity):
1. Re-authenticate through the OAuth flow
2. Update stored credentials in your secrets manager
3. Restart any long-running services that cached the old token

### Recovering from Rate Limit Exhaustion

If you've exhausted your monthly quota:
1. Check usage in Billing Dashboard > Usage > Current Period
2. Purchase additional capacity under Billing > Add-Ons
3. Or wait for the next billing cycle to reset on the 1st of the month
4. Set up budget alerts to prevent future exhaustion

### Data Recovery

Deleted resources enter a 30-day soft-delete period. To recover:
```python
deleted = client.resources.list_deleted(days=30)
client.resources.restore(deleted[0].id)
```

After 30 days, resources are permanently purged and cannot be recovered. Enable versioning on critical resources to maintain history.
