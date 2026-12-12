
from __future__ import annotations

import logging
import os
import re
import threading
import time
from typing import Any


logger = logging.getLogger(__name__)


# ============================================================
# RATE-LIMIT CONFIGURATION
# ============================================================

def _read_requests_per_minute() -> float:
    raw_value = os.getenv(
        "AEGIS_GEMINI_REQUESTS_PER_MINUTE",
        "12",
    )

    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        value = 12.0

    return min(15.0, max(1.0, value))


REQUESTS_PER_MINUTE = _read_requests_per_minute()

MIN_REQUEST_INTERVAL_SECONDS = (
    60.0 / REQUESTS_PER_MINUTE
)

MAX_AUTOMATIC_RETRY_DELAY_SECONDS = 180.0

MAX_TRANSIENT_RETRIES = 2
MAX_QUOTA_RETRIES = 1

TRANSIENT_HTTP_STATUS_CODES = {
    408,
    500,
    502,
    503,
    504,
}

TRANSIENT_BACKOFF_SECONDS = (
    1.0,
    2.0,
)


# ============================================================
# SHARED RATE-LIMITER STATE
# ============================================================

_condition = threading.Condition()

_next_request_at = 0.0
_global_cooldown_until = 0.0


def _wait_for_request_slot() -> None:
    """
    Reserve a request slot using a process-wide limiter.

    All generation and claim-verification requests must use
    generate_content_with_retry().
    """

    global _next_request_at

    with _condition:

        while True:

            now = time.monotonic()

            eligible_at = max(
                _next_request_at,
                _global_cooldown_until,
            )

            wait_seconds = eligible_at - now

            if wait_seconds <= 0:

                _next_request_at = (
                    now + MIN_REQUEST_INTERVAL_SECONDS
                )

                return

            _condition.wait(
                timeout=wait_seconds
            )


def _extend_global_cooldown(
    delay_seconds: float,
) -> None:
    """Extend the shared cooldown after a provider rate-limit response."""

    global _global_cooldown_until
    global _next_request_at

    if delay_seconds <= 0:
        return

    with _condition:

        cooldown_until = (
            time.monotonic() + delay_seconds
        )

        _global_cooldown_until = max(
            _global_cooldown_until,
            cooldown_until,
        )

        _next_request_at = max(
            _next_request_at,
            _global_cooldown_until,
        )

        _condition.notify_all()


# ============================================================
# ERROR INSPECTION
# ============================================================

def _to_status_code(value: Any) -> int | None:
    """Convert a status-like value to an HTTP integer."""

    if value is None:
        return None

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _get_status_code(exc: Exception) -> int | None:
    """
    Extract the HTTP code from google-genai API errors.

    google-genai 1.75.0 exposes the HTTP status as `status`.
    Other clients and test doubles may expose `code` or
    `status_code`, so those are supported too.
    """

    for attribute in (
        "code",
        "status_code",
        "status",
    ):

        value = getattr(
            exc,
            attribute,
            None,
        )

        status_code = _to_status_code(value)

        if status_code is not None:
            return status_code

    response = getattr(
        exc,
        "response",
        None,
    )

    return _to_status_code(
        getattr(response, "status_code", None)
    )


def _parse_delay_value(
    value: Any,
) -> float | None:
    """
    Parse a provider delay such as:
        52
        52.5
        "52s"
        "52.5s"
    """

    if isinstance(value, (int, float)):

        delay = float(value)

        return delay if delay >= 0 else None

    if not isinstance(value, str):
        return None

    match = re.search(
        r"^\s*(\d+(?:\.\d+)?)\s*s?\s*$",
        value,
        flags=re.IGNORECASE,
    )

    if not match:
        return None

    return float(match.group(1))


def _find_retry_delay_in_details(
    details: Any,
) -> float | None:
    """Recursively find RetryInfo.retryDelay in provider error details."""

    pending = [details]

    while pending:

        current = pending.pop()

        if isinstance(current, dict):

            for key, value in current.items():

                normalized_key = (
                    str(key)
                    .casefold()
                    .replace("_", "")
                    .replace("-", "")
                )

                if normalized_key in {
                    "retrydelay",
                    "retryafter",
                }:

                    parsed = _parse_delay_value(value)

                    if parsed is not None:
                        return parsed

                pending.append(value)

        elif isinstance(current, (list, tuple)):
            pending.extend(current)

    return None


def _extract_provider_retry_delay(
    exc: Exception,
) -> float | None:
    """
    Extract retry delay from Google RetryInfo, Retry-After,
    or the API error message.
    """

    details = getattr(
        exc,
        "details",
        None,
    )

    delay = _find_retry_delay_in_details(
        details
    )

    if delay is not None:
        return delay

    response = getattr(
        exc,
        "response",
        None,
    )

    headers = getattr(
        response,
        "headers",
        None,
    )

    if headers is not None:

        retry_after = headers.get(
            "Retry-After"
        )

        delay = _parse_delay_value(
            retry_after
        )

        if delay is not None:
            return delay

    message = str(exc)

    match = re.search(
        r"(?:retry|try again)\s+(?:in|after)\s+"
        r"(\d+(?:\.\d+)?)\s*s",
        message,
        flags=re.IGNORECASE,
    )

    if match:
        return float(match.group(1))

    return None


# ============================================================
# SHARED GEMINI REQUEST FUNCTION
# ============================================================

def generate_content_with_retry(
    client: Any,
    **request_kwargs: Any,
) -> Any:
    """
    Execute a Gemini request with shared pacing and bounded retries.

    SDK-level retries should be disabled with:
        HttpRetryOptions(attempts=1)

    HTTP 429:
        Retry once only when a usable provider retry delay exists.

    HTTP 408 / 5xx:
        Retry at most twice with bounded backoff.

    Other errors:
        Propagate immediately.
    """

    transient_retries = 0
    quota_retries = 0

    while True:

        _wait_for_request_slot()

        try:

            return client.models.generate_content(
                **request_kwargs
            )

        except Exception as exc:

            status_code = _get_status_code(exc)

            # ------------------------------------------------
            # HTTP 429: respect provider retry delay
            # ------------------------------------------------

            if status_code == 429:

                retry_delay = _extract_provider_retry_delay(
                    exc
                )

                can_retry = (
                    quota_retries < MAX_QUOTA_RETRIES
                    and retry_delay is not None
                    and 0 < retry_delay
                    <= MAX_AUTOMATIC_RETRY_DELAY_SECONDS
                )

                if not can_retry:

                    logger.warning(
                        "Gemini rate limit reached; "
                        "automatic retry unavailable. "
                        "Provider retry delay: %s",
                        retry_delay,
                    )

                    raise

                quota_retries += 1

                _extend_global_cooldown(
                    retry_delay
                )

                logger.warning(
                    "Gemini returned HTTP 429. "
                    "Retrying after provider delay of %.2f seconds "
                    "(retry %s/%s).",
                    retry_delay,
                    quota_retries,
                    MAX_QUOTA_RETRIES,
                )

                continue

            # ------------------------------------------------
            # Temporary HTTP failures
            # ------------------------------------------------

            if (
                status_code in TRANSIENT_HTTP_STATUS_CODES
                and transient_retries < MAX_TRANSIENT_RETRIES
            ):

                delay = TRANSIENT_BACKOFF_SECONDS[
                    transient_retries
                ]

                transient_retries += 1

                logger.warning(
                    "Gemini returned temporary HTTP %s. "
                    "Retrying in %.2f seconds "
                    "(retry %s/%s).",
                    status_code,
                    delay,
                    transient_retries,
                    MAX_TRANSIENT_RETRIES,
                )

                time.sleep(delay)

                continue

            # ------------------------------------------------
            # Permanent error or exhausted retry budget
            # ------------------------------------------------

            raise


# ============================================================
# RUNTIME INFORMATION
# ============================================================

def get_gemini_runtime_info() -> dict[str, Any]:
    """
    Return safe runtime configuration without credentials.
    """

    with _condition:

        now = time.monotonic()

        remaining_cooldown = max(
            0.0,
            _global_cooldown_until - now,
        )

    return {
        "requests_per_minute": REQUESTS_PER_MINUTE,
        "minimum_request_interval_seconds": (
            MIN_REQUEST_INTERVAL_SECONDS
        ),
        "max_transient_retries": MAX_TRANSIENT_RETRIES,
        "max_quota_retries": MAX_QUOTA_RETRIES,
        "provider_retry_delay_limit_seconds": (
            MAX_AUTOMATIC_RETRY_DELAY_SECONDS
        ),
        "remaining_global_cooldown_seconds": round(
            remaining_cooldown,
            2,
        ),
        "limiter_scope": "single_python_process",
    }
