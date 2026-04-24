# ACME Auth Service API Reference

## Overview

The ACME Auth Service provides secure authentication and authorization for all ACME platform services. It supports OAuth 2.0, JWT-based tokens, and API key authentication for machine-to-machine communication.

## Authentication Methods

### OAuth 2.0

ACME Auth implements the full OAuth 2.0 authorization code flow. Clients must register their application in the ACME Developer Console to obtain a `client_id` and `client_secret`.

**Authorization Endpoint**: `https://auth.acme.dev/oauth/authorize`
**Token Endpoint**: `https://auth.acme.dev/oauth/token`

```python
from acme_sdk import AuthClient

client = AuthClient(
    client_id="your-client-id",
    client_secret="your-client-secret",
    redirect_uri="https://yourapp.com/callback"
)
auth_url = client.get_authorization_url(scopes=["read", "write"])
```

### JWT Tokens

After successful authentication, the service issues JWT tokens with configurable expiration. Access tokens expire after 1 hour by default. Refresh tokens expire after 30 days.

Token claims include:
- `sub`: User ID
- `aud`: Target service identifier
- `scope`: Granted permission scopes
- `org_id`: Organization identifier for multi-tenant isolation

### API Keys

For server-to-server communication, ACME Auth supports API key authentication. Keys are scoped to specific services and can be rotated without downtime.

```python
from acme_sdk import AuthClient

client = AuthClient(api_key="ak_live_xxxxxxxxxxxx")
response = client.validate_key()
print(response.permissions)  # ['billing:read', 'usage:read']
```

## Rate Limits

| Endpoint | Rate Limit | Burst |
|----------|-----------|-------|
| `/oauth/authorize` | 100/min | 20 |
| `/oauth/token` | 500/min | 50 |
| `/api/validate` | 2000/min | 200 |
| `/api/keys` | 50/min | 10 |

When rate limited, the API returns HTTP 429 with a `Retry-After` header indicating seconds until the next allowed request.

## Error Codes

| Code | Name | Description |
|------|------|-------------|
| AUTH001 | InvalidCredentials | The provided credentials are invalid |
| AUTH002 | TokenExpired | The access token has expired |
| AUTH003 | InsufficientScope | The token lacks required scopes |
| AUTH004 | OrgMismatch | Token org_id does not match resource |
| AUTH005 | KeyRevoked | The API key has been revoked |

## Multi-Tenant Isolation

ACME Auth enforces strict tenant isolation through organization-scoped tokens. Every authenticated request includes the `org_id` claim, which is validated against the target resource's organization. Cross-organization access requires explicit federation configuration through the Admin Console.

## Webhook Events

The Auth Service emits webhook events for security-relevant actions:
- `auth.login.success` — Successful user login
- `auth.login.failed` — Failed login attempt
- `auth.token.revoked` — Token manually revoked
- `auth.key.rotated` — API key rotation completed
- `auth.mfa.enrolled` — User enrolled in MFA

Configure webhook endpoints in the Developer Console under Settings > Webhooks.
