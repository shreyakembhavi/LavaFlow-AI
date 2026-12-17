"""LLM client for grounded interpretation of simulation results.

Calls any OpenAI-compatible Chat Completions API (``POST {base}/chat/completions``)
with a Bearer ``LLM_API_KEY``. The default provider is Groq. The key is read from
the server-side environment and never sent to the browser. If no key is
configured, or the call fails, the caller gets ``available=False`` with a
reason, never a substitute answer.

The LLM only explains results that deterministic code has already computed.
It never computes or predicts flow paths itself.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import requests

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"
REQUEST_TIMEOUT_S = 120

SYSTEM_INSTRUCTIONS = """You are a careful computational geoscience assistant reviewing the output of a \
simplified lava-flow pathway simulator. You receive JSON describing a terrain and one or more \
deterministic downhill paths computed from it. The JSON says whether the terrain is synthetic \
or real; describe it only as the JSON does.

Rules:
- Ground every statement in the supplied JSON. Quote the specific numbers you rely on \
(elevations, coordinates, path length, slopes, termination reason, sensitivity counts).
- Do NOT state or estimate probabilities, percentages of risk, hazard levels, return periods, \
or likelihoods of impact. The model cannot support them.
- Do NOT invent terrain features, data, or measurements that are not in the JSON. If something \
is unknown, say it is unknown.
- If the terrain is synthetic, do not relate it to any real volcano or location.
- Be concise and technical. Use these Markdown sections exactly:
  ### Terrain influences
  ### Path interpretation
  ### Sensitivity
  ### Limitations of this result
  ### What a real assessment would add
"""

_PROBABILITY_PATTERN = re.compile(
    r"\b\d{1,3}(\.\d+)?\s?%|\bprobabilit(y|ies)\s+of\b|\blikelihood\s+of\b|\bchance\s+of\b",
    re.IGNORECASE,
)


@dataclass
class AnalysisResult:
    available: bool
    text: str = ""
    reason: str = ""
    model: str = ""
    usage: dict | None = None
    probability_language_flagged: bool = False


def get_config() -> dict:
    return {
        "api_key": os.environ.get("LLM_API_KEY", "").strip(),
        "base_url": os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/") or DEFAULT_BASE_URL,
        "model": os.environ.get("LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
    }


def is_configured() -> bool:
    return bool(get_config()["api_key"])


def build_prompt(payload: dict) -> str:
    return (
        "Interpret the following simulation output. Explain how the terrain shaped the computed path, "
        "what the termination reason means physically within this simplified model, what the neighbour "
        "sensitivity indicates, and the limitations. Remember: no probabilities or risk estimates.\n\n"
        "```json\n" + json.dumps(payload, indent=2) + "\n```"
    )


def extract_output_text(body: dict) -> str:
    """Return the assistant text from a Chat Completions response body."""
    choices = body.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    if isinstance(content, list):  # some providers return content parts
        content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content).strip()


def analyze(payload: dict, session: requests.Session | None = None) -> AnalysisResult:
    cfg = get_config()
    if not cfg["api_key"]:
        return AnalysisResult(
            available=False,
            reason="LLM_API_KEY is not set on the server. AI analysis is unavailable; "
            "the simulation results above are unaffected.",
        )

    body = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": build_prompt(payload)},
        ],
        "temperature": 0.2,
        "max_tokens": 2000,
    }
    http = session or requests
    try:
        resp = http.post(
            f"{cfg['base_url']}/chat/completions",
            headers={"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"},
            json=body,
            timeout=REQUEST_TIMEOUT_S,
        )
    except requests.RequestException as exc:
        return AnalysisResult(available=False, model=cfg["model"], reason=f"Network error calling the LLM API: {exc}")

    if resp.status_code != 200:
        detail = ""
        try:
            err = resp.json().get("error", {})
            detail = (err.get("message") or err.get("code") or "") if isinstance(err, dict) else str(err)
        except ValueError:
            detail = resp.text[:300]
        return AnalysisResult(
            available=False,
            model=cfg["model"],
            reason=f"LLM API returned HTTP {resp.status_code}. {detail}".strip(),
        )

    try:
        data = resp.json()
    except ValueError:
        return AnalysisResult(available=False, model=cfg["model"], reason="LLM API returned a non-JSON response.")
    text = extract_output_text(data)
    if not text:
        finish = ((data.get("choices") or [{}])[0] or {}).get("finish_reason", "unknown")
        return AnalysisResult(
            available=False,
            model=cfg["model"],
            reason=f"LLM API returned no text output (finish reason: {finish}).",
        )
    return AnalysisResult(
        available=True,
        text=text,
        model=data.get("model", cfg["model"]),
        usage=data.get("usage"),
        probability_language_flagged=bool(_PROBABILITY_PATTERN.search(text)),
    )
