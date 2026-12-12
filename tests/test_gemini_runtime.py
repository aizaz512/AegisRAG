
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import gemini_runtime


class FakeAPIError(Exception):

    def __init__(
        self,
        code: int,
        details=None,
        message: str = "",
    ):
        self.code = code
        self.details = details or {}

        super().__init__(
            message or f"Fake API error: {code}"
        )


class FakeSDKStyleAPIError(Exception):
    """
    Simulate google-genai 1.75.0 APIError,
    which exposes its HTTP code through `status`.
    """

    def __init__(
        self,
        status: int,
        details=None,
        message: str = "",
    ):
        self.status = status
        self.details = details or {}

        super().__init__(
            message or f"Fake SDK error: {status}"
        )


class FakeModels:

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.received_kwargs = []

    def generate_content(self, **kwargs):

        self.calls += 1
        self.received_kwargs.append(kwargs)

        if not self.responses:
            raise AssertionError(
                "Unexpected additional Gemini request."
            )

        result = self.responses.pop(0)

        if isinstance(result, Exception):
            raise result

        return result


@pytest.fixture
def fast_runtime(monkeypatch):

    cooldowns = []
    sleeps = []

    monkeypatch.setattr(
        gemini_runtime,
        "_wait_for_request_slot",
        lambda: None,
    )

    monkeypatch.setattr(
        gemini_runtime,
        "_extend_global_cooldown",
        cooldowns.append,
    )

    monkeypatch.setattr(
        gemini_runtime.time,
        "sleep",
        sleeps.append,
    )

    return {
        "cooldowns": cooldowns,
        "sleeps": sleeps,
    }


def make_client(responses):

    models = FakeModels(responses)

    client = SimpleNamespace(
        models=models
    )

    return client, models


def test_default_request_rate_is_below_observed_free_tier_limit():

    assert gemini_runtime.REQUESTS_PER_MINUTE <= 15

    assert gemini_runtime.REQUESTS_PER_MINUTE == pytest.approx(
        12.0
    )

    assert gemini_runtime.MIN_REQUEST_INTERVAL_SECONDS == pytest.approx(
        5.0
    )


def test_sdk_style_status_attribute_is_detected():

    error = FakeSDKStyleAPIError(
        status=429
    )

    assert gemini_runtime._get_status_code(error) == 429


def test_code_attribute_is_detected():

    error = FakeAPIError(
        code=503
    )

    assert gemini_runtime._get_status_code(error) == 503


def test_response_status_code_is_detected():

    error = Exception("HTTP error")

    error.response = SimpleNamespace(
        status_code=502
    )

    assert gemini_runtime._get_status_code(error) == 502


def test_nested_google_retry_info_is_extracted():

    error = FakeAPIError(
        code=429,
        details={
            "error": {
                "details": [
                    {
                        "@type": (
                            "type.googleapis.com/"
                            "google.rpc.RetryInfo"
                        ),
                        "retryDelay": "52s",
                    }
                ]
            }
        },
    )

    delay = gemini_runtime._extract_provider_retry_delay(
        error
    )

    assert delay == 52.0


def test_retry_delay_can_be_extracted_from_message():

    error = FakeAPIError(
        code=429,
        message=(
            "RESOURCE_EXHAUSTED. "
            "Please retry in 52.5s."
        ),
    )

    assert (
        gemini_runtime._extract_provider_retry_delay(error)
        == 52.5
    )


def test_sdk_style_429_retries_after_provider_delay(
    fast_runtime,
):

    error = FakeSDKStyleAPIError(
        status=429,
        details={
            "error": {
                "details": [
                    {
                        "retryDelay": "52s",
                    }
                ]
            }
        },
    )

    client, models = make_client([
        error,
        "successful-response",
    ])

    result = gemini_runtime.generate_content_with_retry(
        client,
        model="test-model",
        contents="test prompt",
    )

    assert result == "successful-response"
    assert models.calls == 2
    assert fast_runtime["cooldowns"] == [52.0]
    assert fast_runtime["sleeps"] == []


def test_429_retries_once_after_provider_delay(fast_runtime):

    error = FakeAPIError(
        code=429,
        details={
            "error": {
                "details": [
                    {
                        "retryDelay": "52s",
                    }
                ]
            }
        },
    )

    client, models = make_client([
        error,
        "successful-response",
    ])

    result = gemini_runtime.generate_content_with_retry(
        client,
        model="test-model",
        contents="test prompt",
    )

    assert result == "successful-response"
    assert models.calls == 2
    assert fast_runtime["cooldowns"] == [52.0]
    assert fast_runtime["sleeps"] == []


def test_429_without_retry_delay_fails_without_retry(
    fast_runtime,
):

    error = FakeAPIError(
        code=429,
        message="Quota exceeded.",
    )

    client, models = make_client([
        error,
        "must-not-be-used",
    ])

    with pytest.raises(FakeAPIError):

        gemini_runtime.generate_content_with_retry(
            client,
            model="test-model",
            contents="test prompt",
        )

    assert models.calls == 1
    assert fast_runtime["cooldowns"] == []


def test_429_with_excessive_retry_delay_is_not_retried(
    fast_runtime,
):

    error = FakeAPIError(
        code=429,
        details={
            "retryDelay": "3600s",
        },
    )

    client, models = make_client([
        error,
        "must-not-be-used",
    ])

    with pytest.raises(FakeAPIError):

        gemini_runtime.generate_content_with_retry(
            client,
            model="test-model",
            contents="test prompt",
        )

    assert models.calls == 1


def test_temporary_503_retries_with_bounded_backoff(
    fast_runtime,
):

    client, models = make_client([
        FakeSDKStyleAPIError(status=503),
        FakeSDKStyleAPIError(status=503),
        "successful-response",
    ])

    result = gemini_runtime.generate_content_with_retry(
        client,
        model="test-model",
        contents="test prompt",
    )

    assert result == "successful-response"
    assert models.calls == 3

    assert fast_runtime["sleeps"] == [
        1.0,
        2.0,
    ]


def test_permanent_400_error_is_not_retried(fast_runtime):

    client, models = make_client([
        FakeSDKStyleAPIError(status=400),
        "must-not-be-used",
    ])

    with pytest.raises(FakeSDKStyleAPIError):

        gemini_runtime.generate_content_with_retry(
            client,
            model="test-model",
            contents="test prompt",
        )

    assert models.calls == 1
    assert fast_runtime["sleeps"] == []


def test_successful_request_is_returned_without_retry(
    fast_runtime,
):

    client, models = make_client([
        "successful-response",
    ])

    result = gemini_runtime.generate_content_with_retry(
        client,
        model="test-model",
        contents="test prompt",
    )

    assert result == "successful-response"
    assert models.calls == 1


def test_runtime_info_does_not_expose_credentials():

    info = gemini_runtime.get_gemini_runtime_info()

    assert info["requests_per_minute"] == 12.0

    assert (
        info["minimum_request_interval_seconds"]
        == pytest.approx(5.0)
    )

    assert info["limiter_scope"] == "single_python_process"

    assert "api_key" not in info
    assert "google_api_key" not in info
