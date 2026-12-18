# ml-http

One outbound HTTP client for the platform's CRM, government-data and public-data calls. Standard library only.

- a deadline per call; full-jitter exponential backoff with a cap;
- `Retry-After` honoured, and a wait past the deadline raised as `RATE_LIMIT_DEFERRED`;
- a circuit breaker per host (closed, open, half-open);
- single-flight token refresh on 401;
- https only (plain http to loopback hosts for tests); every redirect hop checked;
- bounded response bodies; typed errors with stable codes.
