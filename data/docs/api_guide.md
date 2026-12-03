# Kestrelbase REST API Guide

The Kestrelbase REST API lets you automate projects, tasks and pages. The current version is **v3**; its base URL is `https://api.kestrelbase.example/v3`.

## Authentication

Every request must include a personal access token or an OAuth 2.0 access token in the `Authorization` header:

```
Authorization: Bearer kb_pat_XXXXXXXXXXXXXXXX
```

Personal access tokens are created under **Settings → Developer → Tokens**. They start with the prefix `kb_pat_` and expire after 90 days unless the admin sets a different expiry (maximum 1 year). OAuth apps use the authorization-code flow with PKCE; access tokens are valid for 1 hour and refresh tokens for 60 days.

## Rate limits

Rate limits are applied per workspace, per minute:

| Plan | Requests per minute | Burst |
|---|---|---|
| Free | 60 | 10 |
| Team | 600 | 100 |
| Business | 3,000 | 500 |
| Enterprise | 10,000 (adjustable) | 1,000 |

Every response includes the headers `X-RateLimit-Limit`, `X-RateLimit-Remaining` and `X-RateLimit-Reset`. When the limit is exceeded the API returns HTTP 429 with error code `KB-4291` and a `Retry-After` header in seconds. Clients should back off exponentially and must not retry sooner than `Retry-After`.

## Error codes

| HTTP | Code | Meaning |
|---|---|---|
| 400 | KB-4001 | Validation failed; see the `details` array |
| 401 | KB-4011 | Missing or malformed token |
| 401 | KB-4012 | Token expired |
| 403 | KB-4031 | Token lacks the required scope |
| 404 | KB-4041 | Resource not found or not visible to this token |
| 409 | KB-4091 | Version conflict; reload the resource and retry |
| 429 | KB-4291 | Rate limit exceeded |
| 503 | KB-5031 | Temporary maintenance; retry later |

## Pagination

List endpoints use cursor pagination. Pass `limit` (default 50, maximum 200) and the `next_cursor` value from the previous response as `cursor`. When `next_cursor` is `null`, there are no more results. Offset-based pagination was removed in v3.

## Webhooks

Webhooks deliver events such as `task.created`, `task.completed` and `page.updated` as HTTP POST requests with a JSON body. Each delivery carries an `X-Kestrel-Signature` header: an HMAC-SHA256 of the raw body using the webhook's signing secret. Receivers must verify the signature and respond with a 2xx status within 10 seconds.

Failed deliveries are retried up to 5 times with exponential backoff (after 1 minute, 5 minutes, 30 minutes, 2 hours and 12 hours). After the fifth failure the webhook is disabled automatically and the workspace admins are emailed.

## Idempotency

`POST` requests accept an `Idempotency-Key` header (any unique string up to 64 characters). Repeating a request with the same key within 24 hours returns the original response instead of creating a duplicate.

## Versioning and deprecation

Breaking changes are only introduced in a new major version. A deprecated API version keeps working for at least 12 months after the successor is released. API v2 reaches end of life on 31 January 2027; after that date v2 requests return HTTP 410 Gone.

## SDKs

Official SDKs are available for Python (`pip install kestrelbase`) and JavaScript/TypeScript (`npm install @kestrelbase/sdk`). Community SDKs exist for Go and Ruby but are not supported by Kestrelbase.
