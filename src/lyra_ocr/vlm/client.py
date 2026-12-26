"""Pure-requests Gemini REST VLM client with SHA-256 disk cache and cost telemetry."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import requests

from lyra_ocr.config import DEFAULT_VLM_HYBRID_CONFIG, VLMHybridConfig

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

# Reference Gemini 2.5 Flash pricing (USD per 1M tokens) for budget telemetry estimates.
_MODEL_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
}


def resolve_gemini_api_key(
    explicit_key: str | None = None,
    *,
    config_path: str | Path | None = None,
) -> str | None:
    """Resolve Gemini API key from explicit arg, env vars, or ~/.config/gemini-api/config.yaml.

    Never logs or returns key metadata in error messages.
    """
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()

    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val

    cfg_file = Path(config_path) if config_path is not None else (Path.home() / ".config" / "gemini-api" / "config.yaml")
    if cfg_file.is_file():
        try:
            raw = cfg_file.read_text(encoding="utf-8")
            m = re.search(r"(?m)^\s*api_key\s*:\s*['\"]?([^'\"#\n\r]+)['\"]?\s*$", raw)
            if m:
                key = m.group(1).strip()
                if key:
                    return key
        except OSError:
            pass
    return None


def estimate_gemini_cost_usd(
    prompt_tokens: int,
    output_tokens: int,
    model: str = "gemini-3.5-flash-lite",
) -> float:
    """Estimate USD API cost from token counts using reference Gemini model pricing."""
    norm = (model or "").strip().lower()
    in_rate, out_rate = _MODEL_PRICING_PER_M.get(norm, (0.30, 2.50))
    for prefix, rates in _MODEL_PRICING_PER_M.items():
        if norm.startswith(prefix):
            in_rate, out_rate = rates
            break
    return (max(0, int(prompt_tokens)) * in_rate + max(0, int(output_tokens)) * out_rate) / 1_000_000.0


def parse_json_response(text: str) -> dict[str, Any] | list[Any] | None:
    """Parse structured JSON from VLM output, tolerating markdown fences or stray prose."""
    if not text or not isinstance(text, str):
        return None
    cleaned = text.strip()
    if not cleaned:
        return None

    # Strip ```json ... ``` or ``` ... ``` fences if present.
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, (dict, list)):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: extract first balanced {...} or [...] block.
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        if start < 0:
            continue
        depth = 0
        in_str = False
        escaped = False
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : idx + 1]
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, (dict, list)):
                            return parsed
                    except json.JSONDecodeError:
                        break
    return None


@dataclass
class VLMTelemetry:
    """Accumulated call, cache, token, payload, and latency telemetry."""

    calls: int = 0
    cache_hits: int = 0
    errors: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    image_bytes_sent: int = 0
    latency_ms: float = 0.0
    dry_run: bool = False
    model: str = "gemini-3.5-flash-lite"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "errors": self.errors,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "image_bytes_sent": self.image_bytes_sent,
            "image_kb_sent": round(self.image_bytes_sent / 1024.0, 2),
            "latency_ms": round(self.latency_ms, 2),
            "estimated_cost_usd": round(
                estimate_gemini_cost_usd(self.prompt_tokens, self.output_tokens, self.model),
                6,
            ),
            "dry_run": self.dry_run,
        }


@dataclass
class VLMResponse:
    """Structured result from a single Gemini VLM JSON generation request."""

    parsed: dict[str, Any] | list[Any] | None
    raw_text: str = ""
    cached: bool = False
    ok: bool = False
    error: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cache_key: str = ""


class GeminiVLMClient:
    """Lightweight Gemini REST API client with SHA-256 disk caching and backoff retries."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        cache_dir: str | Path | None = None,
        config: VLMHybridConfig | None = None,
        dry_run: bool = False,
        session: requests.Session | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        config_file_path: str | Path | None = None,
    ) -> None:
        self.config = config or DEFAULT_VLM_HYBRID_CONFIG
        env_model = (os.environ.get("LYRA_VLM_MODEL") or "").strip()
        self.model = (model or env_model or self.config.model).strip()
        self._api_key = resolve_gemini_api_key(api_key, config_path=config_file_path)
        self.dry_run = bool(dry_run)
        if cache_dir is not None:
            self.cache_dir = Path(cache_dir)
        else:
            self.cache_dir = Path(tempfile.gettempdir()) / "lyra_vlm_cache"
        self._session = session or requests.Session()
        self._sleep = sleep_fn
        self.telemetry = VLMTelemetry(dry_run=self.dry_run, model=self.model)

    @property
    def has_api_key(self) -> bool:
        return bool(self._api_key)

    @property
    def endpoint_url(self) -> str:
        base = self.config.api_base_url.rstrip("/")
        return f"{base}/models/{self.model}:generateContent"

    def compute_cache_key(
        self,
        prompt: str,
        image_bytes: bytes,
        *,
        mime_type: str = "image/jpeg",
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        """Return deterministic SHA-256 key over model, prompt, schema, and image bytes."""
        h = hashlib.sha256()
        h.update(self.model.encode("utf-8"))
        h.update(b"\x00")
        h.update(mime_type.encode("utf-8"))
        h.update(b"\x00")
        h.update(prompt.encode("utf-8"))
        h.update(b"\x00")
        if response_schema is not None:
            h.update(json.dumps(response_schema, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\x00")
        h.update(image_bytes)
        return h.hexdigest()

    def _cache_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.json"

    def _read_cache(self, cache_key: str) -> VLMResponse | None:
        path = self._cache_path(cache_key)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            raw_text = str(data.get("raw_text") or "")
            parsed = data.get("parsed")
            if parsed is None and raw_text:
                parsed = parse_json_response(raw_text)
            if not isinstance(parsed, (dict, list)):
                return None
            return VLMResponse(
                parsed=parsed,
                raw_text=raw_text,
                cached=True,
                ok=True,
                prompt_tokens=int(data.get("prompt_tokens") or 0),
                output_tokens=int(data.get("output_tokens") or 0),
                latency_ms=0.0,
                cache_key=cache_key,
            )
        except Exception:
            return None

    def _write_cache(self, cache_key: str, response: VLMResponse) -> None:
        if not response.ok or response.parsed is None:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "model": self.model,
                "cache_key": cache_key,
                "raw_text": response.raw_text,
                "parsed": response.parsed,
                "prompt_tokens": response.prompt_tokens,
                "output_tokens": response.output_tokens,
            }
            target = self._cache_path(cache_key)
            tmp_path = target.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_path.replace(target)
        except OSError as exc:
            logger.warning("Failed to write VLM disk cache %s: %s", cache_key[:12], exc)

    def generate_json(
        self,
        prompt: str,
        image_bytes: bytes,
        *,
        mime_type: str = "image/jpeg",
        response_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        use_cache: bool = True,
    ) -> VLMResponse:
        """Send an image + prompt to Gemini REST API and return parsed JSON."""
        cache_key = self.compute_cache_key(
            prompt,
            image_bytes,
            mime_type=mime_type,
            response_schema=response_schema,
        )
        if use_cache:
            cached = self._read_cache(cache_key)
            if cached is not None:
                self.telemetry.cache_hits += 1
                return cached

        if self.dry_run:
            self.telemetry.image_bytes_sent += len(image_bytes)
            return VLMResponse(
                parsed=None,
                ok=False,
                error="dry_run",
                cache_key=cache_key,
            )

        if not self._api_key:
            self.telemetry.errors += 1
            return VLMResponse(
                parsed=None,
                ok=False,
                error="missing_api_key",
                cache_key=cache_key,
            )

        b64_data = base64.b64encode(image_bytes).decode("ascii")
        gen_cfg: dict[str, Any] = {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_output_tokens),
            "responseMimeType": "application/json",
        }
        if response_schema is not None:
            gen_cfg["responseSchema"] = response_schema

        body: dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {
                            "inline_data": {
                                "mime_type": mime_type,
                                "data": b64_data,
                            }
                        },
                    ],
                }
            ],
            "generationConfig": gen_cfg,
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

        max_attempts = max(1, int(self.config.max_retries))
        last_err = ""
        t0 = time.perf_counter()
        for attempt in range(max_attempts):
            try:
                resp = self._session.post(
                    self.endpoint_url,
                    headers=headers,
                    json=body,
                    timeout=self.config.timeout_s,
                )
            except requests.RequestException as exc:
                last_err = f"network_error: {type(exc).__name__}"
                if attempt + 1 < max_attempts:
                    self._sleep(self.config.retry_backoff_base_s * (2**attempt))
                    continue
                break

            status = int(getattr(resp, "status_code", 0) or 0)
            if status in _RETRYABLE_STATUS_CODES:
                last_err = f"http_{status}"
                if attempt + 1 < max_attempts:
                    self._sleep(self.config.retry_backoff_base_s * (2**attempt))
                    continue
                break

            if status != 200:
                last_err = f"http_{status}"
                break

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            try:
                payload = resp.json()
            except ValueError:
                last_err = "invalid_http_json"
                break

            raw_text = _extract_candidate_text(payload)
            usage = payload.get("usageMetadata") if isinstance(payload, dict) else {}
            if not isinstance(usage, dict):
                usage = {}
            p_tok = int(usage.get("promptTokenCount") or 0)
            o_tok = int(usage.get("candidatesTokenCount") or 0)

            self.telemetry.calls += 1
            self.telemetry.prompt_tokens += p_tok
            self.telemetry.output_tokens += o_tok
            self.telemetry.image_bytes_sent += len(image_bytes)
            self.telemetry.latency_ms += elapsed_ms

            parsed = parse_json_response(raw_text)
            if parsed is None:
                self.telemetry.errors += 1
                return VLMResponse(
                    parsed=None,
                    raw_text=raw_text,
                    cached=False,
                    ok=False,
                    error="malformed_json_output",
                    prompt_tokens=p_tok,
                    output_tokens=o_tok,
                    latency_ms=elapsed_ms,
                    cache_key=cache_key,
                )

            result = VLMResponse(
                parsed=parsed,
                raw_text=raw_text,
                cached=False,
                ok=True,
                prompt_tokens=p_tok,
                output_tokens=o_tok,
                latency_ms=elapsed_ms,
                cache_key=cache_key,
            )
            if use_cache:
                self._write_cache(cache_key, result)
            return result

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.telemetry.calls += 1
        self.telemetry.errors += 1
        self.telemetry.latency_ms += elapsed_ms
        return VLMResponse(
            parsed=None,
            ok=False,
            error=last_err or "request_failed",
            latency_ms=elapsed_ms,
            cache_key=cache_key,
        )


def _extract_candidate_text(payload: Any) -> str:
    """Extract concatenated text parts from Gemini generateContent JSON response."""
    if not isinstance(payload, dict):
        return ""
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    first = candidates[0]
    if not isinstance(first, dict):
        return ""
    content = first.get("content")
    if not isinstance(content, dict):
        return ""
    parts = content.get("parts")
    if not isinstance(parts, list):
        return ""
    chunks = [str(p.get("text")) for p in parts if isinstance(p, dict) and p.get("text")]
    return "\n".join(chunks).strip()
