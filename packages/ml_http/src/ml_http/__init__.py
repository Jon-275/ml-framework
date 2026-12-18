"""One outbound HTTP client for the platform: CRM, government-data and public-data calls.

Standard library only, so light modules can import it. See
:mod:`ml_http.client` for the call policy (deadline, full-jitter backoff,
``Retry-After``, single-flight refresh, checked redirects, bounded bodies)
and :mod:`ml_http.breaker` for the per-host circuit breaker. :mod:`ml_http.spacing`
holds the one minimum-interval spacer for outbound requests.
"""

from .breaker import (
    DEFAULT_FAILURE_THRESHOLD,
    DEFAULT_HALF_OPEN_MAX_CALLS,
    DEFAULT_RESET_TIMEOUT,
    CircuitBreaker,
    CircuitBreakerRegistry,
    CircuitState,
)
from .client import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_REDIRECTS,
    IDEMPOTENT_METHODS,
    REDIRECT_STATUSES,
    HTTPClient,
    RetryPolicy,
    backoff_delay,
    parse_retry_after,
)
from .errors import (
    CircuitOpenError,
    ConnectionFailedError,
    DeadlineExceededError,
    HTTPClientError,
    HTTPStatusError,
    InsecureURLError,
    RateLimitDeferredError,
    RedirectRefusedError,
    ResponseTooLargeError,
    TooManyRedirectsError,
    safe_url,
)
from .refresh import SingleFlightRefresh
from .spacing import MinIntervalLimiter
from .transport import (
    Request,
    Response,
    ResponseLike,
    SocketTimeout,
    Transport,
    UrllibTransport,
    read_bounded,
    socket_timeout_setter,
)
from .urls import check_redirect, host_of, is_loopback, is_secure_url, require_secure_url

__version__ = "0.1.2.dev0"
__all__ = [
    "DEFAULT_FAILURE_THRESHOLD",
    "DEFAULT_HALF_OPEN_MAX_CALLS",
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_REDIRECTS",
    "DEFAULT_RESET_TIMEOUT",
    "IDEMPOTENT_METHODS",
    "REDIRECT_STATUSES",
    "CircuitBreaker",
    "CircuitBreakerRegistry",
    "CircuitOpenError",
    "CircuitState",
    "ConnectionFailedError",
    "DeadlineExceededError",
    "HTTPClient",
    "HTTPClientError",
    "HTTPStatusError",
    "InsecureURLError",
    "MinIntervalLimiter",
    "RateLimitDeferredError",
    "RedirectRefusedError",
    "Request",
    "Response",
    "ResponseLike",
    "ResponseTooLargeError",
    "RetryPolicy",
    "SingleFlightRefresh",
    "TooManyRedirectsError",
    "Transport",
    "UrllibTransport",
    "backoff_delay",
    "check_redirect",
    "host_of",
    "is_loopback",
    "is_secure_url",
    "parse_retry_after",
    "read_bounded",
    "SocketTimeout",
    "socket_timeout_setter",
    "require_secure_url",
    "safe_url",
]
