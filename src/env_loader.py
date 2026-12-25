"""
Zero-dependency .env loader and OpenAI-compatible SSE/chat client.

Supports Groq, OpenAI, OpenRouter, Together, or any OpenAI-compatible endpoint
using only Python's standard library (`urllib.request`).
"""

import os
import re
import json
import time
import urllib.request
import urllib.error
from collections import deque
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple


class TokenRateLimiter:
    """Sliding-window 60-second TPM limiter so requests stay safely under API caps (e.g. 8K TPM)."""

    def __init__(self, max_tokens_per_min: int = 7200):
        self.limit = max_tokens_per_min
        self.events: deque = deque()  # (timestamp, tokens)

    def wait_if_needed(self, estimated_tokens: int) -> None:
        if self.limit <= 0:
            return
        while True:
            now = time.monotonic()
            while self.events and now - self.events[0][0] >= 61.0:
                self.events.popleft()
            used = sum(tok for _, tok in self.events)
            if used + estimated_tokens <= self.limit or not self.events:
                return
            sleep_for = max(1.0, 61.0 - (now - self.events[0][0]))
            print(f"  [TPM Pacing] {used}/{self.limit} tok used in last 60s — waiting {sleep_for:.1f}s...")
            time.sleep(sleep_for)

    def record(self, actual_tokens: int) -> None:
        self.events.append((time.monotonic(), actual_tokens))


BASE_DIR = Path(__file__).resolve().parent.parent


def load_env(env_path: Optional[Path] = None) -> None:
    """Load key=value pairs from .env into os.environ (without overwriting existing env vars)."""
    path = env_path or (BASE_DIR / ".env")
    if not path.exists():
        return

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def chat_completion_stream(
    api_key: str,
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 512,
    max_retries: int = 5,
) -> Dict[str, Any]:
    """
    Call an OpenAI-compatible /chat/completions endpoint with streaming enabled
    so we can measure exact Time to First Token (TTFT) and total generation latency.
    """
    if not api_key:
        raise ValueError(
            "API key is empty. Open .env and paste your GROQ_API_KEY (and JUDGE_API_KEY if separate)."
        )

    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "ZeroVectorResearchBench/1.0",
    }

    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        t_start = time.perf_counter()
        ttft_ms = None
        chunks_text: List[str] = []
        usage: Dict[str, int] = {}

        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break

                    event = json.loads(data_str)
                    if "usage" in event and event["usage"]:
                        usage = event["usage"]

                    choices = event.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content")
                        if content:
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t_start) * 1000.0
                            chunks_text.append(content)

            total_ms = (time.perf_counter() - t_start) * 1000.0
            if ttft_ms is None:
                ttft_ms = total_ms

            raw_text = "".join(chunks_text).strip()
            clean_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

            return {
                "text": clean_text or raw_text,
                "ttft_ms": round(ttft_ms, 2),
                "total_ms": round(total_ms, 2),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            }

        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            # Fallback if a provider rejects `stream_options`
            if e.code == 400 and "stream_options" in payload:
                payload.pop("stream_options", None)
                body = json.dumps(payload).encode("utf-8")
                continue
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                retry_after = e.headers.get("Retry-After")
                wait_sec = float(retry_after) if retry_after else min(2 ** attempt * 2.0, 30.0)
                if e.code == 429 and (
                    "tokens per day" in err_body.lower()
                    or "tpd" in err_body.lower()
                    or wait_sec > 60.0
                ):
                    raise RuntimeError(
                        f"API error HTTP {e.code} (TPD / wait {wait_sec:.0f}s): {err_body}"
                    ) from e
                print(f"  [HTTP {e.code}] Rate-limited/busy, retrying in {wait_sec:.1f}s...")
                time.sleep(wait_sec)
                continue
            raise RuntimeError(f"API error HTTP {e.code}: {err_body}") from e

        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < max_retries - 1:
                wait_sec = 2 ** attempt * 2.0
                print(f"  [Network error] {e}. Retrying in {wait_sec:.1f}s...")
                time.sleep(wait_sec)
                continue
            raise
