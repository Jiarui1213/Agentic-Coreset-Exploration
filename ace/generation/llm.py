"""OpenAI-compatible API transport and environment-based credentials."""

from ace import ROOT

import logging
import os
import time
import json
from urllib.parse import urlsplit
from funcy import notnone, once, select_values
import openai
from pathlib import Path
import dotenv

logger = logging.getLogger("ace_runtime")
_client: openai.OpenAI = None
OPENAI_TIMEOUT_EXCEPTIONS = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)


class APIOutputLimitError(ValueError):
    pass


class APICreditError(RuntimeError):
    pass


def _record_completion(completion, requested_model, elapsed, valid, settings=None):
    usage_path = os.environ.get("ACE_API_USAGE_PATH")
    if not usage_path:
        return
    usage = completion.usage
    record = dict(
        time=time.time(),
        requested_model=requested_model,
        served_model=completion.model,
        request_id=completion.id,
        seconds=elapsed,
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
        valid_response=valid,
    )
    record["provider"] = getattr(completion, "provider", None)
    record["finish_reason"] = (
        getattr(completion.choices[0], "finish_reason", None) if completion.choices else None
    )
    record["request_settings"] = settings or {}
    if usage:
        record["usage"] = usage.model_dump()
        reasoning = (record["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
        record["reasoning_tokens"] = reasoning
        record["visible_output_tokens"] = max(0, record["output_tokens"] - reasoning)
    with open(usage_path, "a") as f:
        f.write(json.dumps(record) + "\n")


def _transient_status(error):
    if error.status_code in (408, 429) or error.status_code >= 500:
        return True
    body = error.body if isinstance(error.body, dict) else {}
    detail = body.get("error", body)
    metadata = detail.get("metadata", {}) if isinstance(detail, dict) else {}
    return error.status_code == 402 and metadata.get("reason") == "in_flight_budget_exhausted"


def _retry_delay(error, attempt):
    response = getattr(error, "response", None)
    header = response.headers.get("Retry-After") if response is not None else None
    if header is None:
        body = getattr(error, "body", None)
        detail = body.get("error", body) if isinstance(body, dict) else {}
        metadata = detail.get("metadata", {}) if isinstance(detail, dict) else {}
        header = (metadata.get("headers") or {}).get("Retry-After")
    try:
        return max(0.0, float(header)) if header is not None else min(2.0**attempt, 30.0)
    except (TypeError, ValueError):
        return min(2.0**attempt, 30.0)


STYLES = ("openrouter", "openai")
CONNECTION_KEYS = (
    "ACE_API_KEY",
    "ACE_API_BASE_URL",
    "ACE_API_STYLE",
    "OPENROUTER_API_KEY",
    "OPENROUTER_BASE_URL",
)


def api_settings(environ=None):
    env = os.environ if environ is None else environ
    base_url = env.get("ACE_API_BASE_URL") or env.get("OPENROUTER_BASE_URL") or None
    style = env.get("ACE_API_STYLE") or (
        "openrouter" if urlsplit(base_url or "").hostname == "openrouter.ai" else "openai"
    )
    if style not in STYLES:
        raise ValueError(f"ACE_API_STYLE must be one of {', '.join(STYLES)}, not {style!r}")
    return dict(
        key=env.get("ACE_API_KEY") or env.get("OPENROUTER_API_KEY") or None, base_url=base_url, style=style
    )


@once
def _setup_client():
    global _client
    settings = api_settings()
    if not settings["key"] or not settings["base_url"]:
        raise ValueError("Set ACE_API_KEY and ACE_API_BASE_URL in .env")
    _client = openai.OpenAI(base_url=settings["base_url"], api_key=settings["key"], max_retries=0)


def query(
    system_message: str | None, user_message: str | None, **model_kwargs
) -> tuple[str, float, int, int, dict]:
    _setup_client()
    request_attempts = model_kwargs.pop("request_attempts", 3)
    transport_attempts = model_kwargs.pop("transport_attempts", 3)
    request_deadline = model_kwargs.pop("request_deadline", None)
    reasoning = model_kwargs.pop("reasoning", None)
    output_ceiling = model_kwargs.pop("output_token_ceiling", None)
    usage_context = model_kwargs.pop("usage_context", None)
    if output_ceiling is not None and (type(output_ceiling) is not int or not 1 <= output_ceiling <= 65536):
        raise ValueError("output_token_ceiling must be an integer between 1 and 65536")
    if type(request_attempts) is not int or not 1 <= request_attempts <= 3:
        raise ValueError("request_attempts must be 1, 2 or 3")
    if type(transport_attempts) is not int or not 1 <= transport_attempts <= 3:
        raise ValueError("transport_attempts must be 1, 2 or 3")
    filtered_kwargs: dict = select_values(notnone, model_kwargs)
    openrouter = api_settings()["style"] == "openrouter"
    extra_body = {"provider": {"require_parameters": True}} if openrouter else {}
    if openrouter and filtered_kwargs.get("model") == "minimax/minimax-m2.7":
        extra_body["provider"].update(sort="price", max_price={"prompt": 0.3, "completion": 1.2})
    if openrouter and filtered_kwargs.get("model") == "openai/gpt-5":
        for name in ("temperature", "top_p", "logprobs"):
            filtered_kwargs.pop(name, None)
        extra_body["reasoning"] = {"effort": "medium"}
    if not openrouter or filtered_kwargs.get("model") in (
        "openai/gpt-5",
        "minimax/minimax-m2.7",
        "deepseek/deepseek-v4.1-flash",
    ):
        ceiling = output_ceiling or 16384
        filtered_kwargs["max_tokens"] = min(filtered_kwargs.get("max_tokens", ceiling), ceiling)
    if reasoning is not None and openrouter:
        extra_body["reasoning"] = reasoning
    elif reasoning is not None:
        extra_body["reasoning_effort"] = reasoning["effort"]
    usage_settings = dict(
        max_tokens=filtered_kwargs.get("max_tokens"),
        reasoning=extra_body.get("reasoning") or extra_body.get("reasoning_effort"),
        response_format=filtered_kwargs.get("response_format"),
        context=usage_context,
    )
    messages = [{"role": "user", "content": message} for message in [system_message, user_message] if message]
    t0 = time.time()
    response_failures = transport_failures = 0
    for attempt in range(1, request_attempts + transport_attempts):
        completion = None
        attempt_started = time.time()
        request_kwargs = dict(filtered_kwargs)
        if request_deadline is not None:
            remaining = request_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("API request deadline reached")
            configured_timeout = request_kwargs.get("timeout")
            request_kwargs["timeout"] = (
                min(remaining, configured_timeout)
                if isinstance(configured_timeout, (int, float))
                else remaining
            )
        try:
            completion = _client.chat.completions.create(
                messages=messages, extra_body=extra_body, **request_kwargs
            )
            if not completion.choices:
                raise ValueError("API returned no choices")
            choice = completion.choices[0]
            if getattr(choice, "finish_reason", None) == "length":
                raise APIOutputLimitError("API output hit the token cap; refusing truncated code/review")
            message = choice.message
            output = message.content
            if not isinstance(output, str) or not output.strip():
                raise ValueError("API returned no text content")
        except (openai.APIError, ValueError) as error:
            if completion is not None:
                _record_completion(
                    completion,
                    filtered_kwargs.get("model"),
                    time.time() - attempt_started,
                    False,
                    usage_settings,
                )
            if isinstance(error, openai.APIStatusError):
                transient = _transient_status(error)
                if error.status_code == 402 and (not transient):
                    logger.error("API_UNAVAILABLE: insufficient request credits")
                    raise APICreditError(
                        "Insufficient API request credits; resolve account funding before rerunning"
                    ) from None
                if not transient:
                    logger.error("API_UNAVAILABLE: non-retryable HTTP %s", error.status_code)
                    raise
            elif isinstance(error, openai.APIError) and (not isinstance(error, OPENAI_TIMEOUT_EXCEPTIONS)):
                logger.error("API_UNAVAILABLE: non-retryable API failure")
                raise
            is_transport = isinstance(error, openai.APIError)
            if is_transport:
                transport_failures += 1
                failures, limit = (transport_failures, transport_attempts)
            else:
                response_failures += 1
                failures, limit = (response_failures, request_attempts)
            if failures >= limit:
                logger.error(
                    "%s: exhausted %s attempts (%s)",
                    "API_UNAVAILABLE" if is_transport else "API_RESPONSE_INVALID",
                    limit,
                    type(error).__name__,
                )
                raise
            delay = _retry_delay(error, failures)
            if request_deadline is not None and time.monotonic() + delay >= request_deadline:
                raise TimeoutError("API Retry-After exceeds remaining generation deadline") from error
            logger.warning(
                "API %s retry %s/%s in %.1fs (%s)",
                "transport" if is_transport else "response",
                failures + 1,
                limit,
                delay,
                type(error).__name__,
            )
            time.sleep(delay)
        else:
            _record_completion(
                completion, filtered_kwargs.get("model"), time.time() - attempt_started, True, usage_settings
            )
            break
    req_time = time.time() - t0
    in_tokens = completion.usage.prompt_tokens if completion.usage else 0
    out_tokens = completion.usage.completion_tokens if completion.usage else 0
    info = {
        "system_fingerprint": completion.system_fingerprint,
        "model": completion.model,
        "created": completion.created,
    }
    return (output, req_time, in_tokens, out_tokens, info)


ENV_FILE = Path(os.environ.get("ACE_ENV_FILE", str(ROOT / ".env")))


def load_credentials(*, env_file=None, environ=None):
    path = Path(env_file) if env_file is not None else ENV_FILE
    target = os.environ if environ is None else environ
    for key, value in dotenv.dotenv_values(path).items():
        if key in CONNECTION_KEYS and value:
            target.setdefault(key, value)
    return target
