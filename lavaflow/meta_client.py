"""Meta Model API client for grounded interpretation of simulation results.

Uses the documented Responses endpoint (``POST {base}/responses``) with a
Bearer ``MODEL_API_KEY``. The key is read from the server-side environment and
never sent to the browser. If no key is configured, or the call fails, the
caller gets ``available=False`` with a reason - never a substitute answer.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import requests

DEFAULT_BASE_URL = "https://api.meta.ai/v1"
DEFAULT_MODEL = "muse-spark-1.3"
REQUEST_TIMEOUT_S = 120

SYSTEM_INSTRUCTIONS = """You are a careful computational geoscience assistant reviewing the output of a \
simplified lava-flow pathway simulator. You receive JSON describing a synthetic terrain and a \
deterministic D8 steepest-descent path computed from it.

Rules:
- Ground every statement in the supplied JSON. Quote the specific numbers you rely on \
(elevations, coordinates, path length, slopes, termination reason, sensitivity counts).
- Do NOT state or estimate probabilities, percentages of risk, hazard levels, return periods, \
or likelihoods of impact. The model cannot support them.
- Do NOT invent terrain features, data, or measurements that are not in the JSON. If something \
is unknown, say it is unknown.
- The terrain is synthetic. Do not relate it to any real volcano or location.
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
        "api_key": os.environ.get("MODEL_API_KEY", "").strip(),
        "base_url": os.environ.get("META_API_BASE_URL", DEFAULT_BASE_URL).rstrip("/"),
        "model": os.environ.get("META_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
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
    """Concatenate ``output_text`` blocks from message items in a Responses API body."""
    parts = []
    for item in body.get("output", []) or []:
        if item.get("type") != "message":
            continue
        for block in item.get("content", []) or []:
            if block.get("type") == "output_text" and block.get("text"):
                parts.append(block["text"])
    return "\n".join(parts).strip()


def analyze(payload: dict, session: requests.Session | None = None) -> AnalysisResult:
    cfg = get_config()
    if not cfg["api_key"]:
        return AnalysisResult(
            available=False,
            reason="MODEL_API_KEY is not set on the server. AI analysis is unavailable; "
            "the simulation results above are unaffected.",
        )

    body = {
        "model": cfg["model"],
        "instructions": SYSTEM_INSTRUCTIONS,
        "input": build_prompt(payload),
        "reasoning": {"effort": "low"},
        "max_output_tokens": 4000,
        "store": False,
    }
    http = session or requests
    try:
        resp = http.post(
            f"{cfg['base_url']}/responses",
            headers={"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"},
            json=body,
            timeout=REQUEST_TIMEOUT_S,
        )
    except requests.RequestException as exc:
        return AnalysisResult(available=False, model=cfg["model"], reason=f"Network error calling Meta Model API: {exc}")

    if resp.status_code != 200:
        detail = ""
        try:
            err = resp.json().get("error", {})
            detail = err.get("message") or err.get("code") or ""
        except ValueError:
            detail = resp.text[:300]
        return AnalysisResult(
            available=False,
            model=cfg["model"],
            reason=f"Meta Model API returned HTTP {resp.status_code}. {detail}".strip(),
        )

    data = resp.json()
    text = extract_output_text(data)
    if not text:
        status = data.get("status", "unknown")
        return AnalysisResult(
            available=False,
            model=cfg["model"],
            reason=f"Meta Model API returned no text output (status: {status}).",
        )
    return AnalysisResult(
        available=True,
        text=text,
        model=data.get("model", cfg["model"]),
        usage=data.get("usage"),
        probability_language_flagged=bool(_PROBABILITY_PATTERN.search(text)),
    )
