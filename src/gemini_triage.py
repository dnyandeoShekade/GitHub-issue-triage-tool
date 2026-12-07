"""Verify duplicate issues and recommend repository labels using Gemini 2.5 Flash."""

import os
import time
from typing import Literal, Optional
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()


class TriageResult(BaseModel):
    """Strict JSON output schema for Gemini issue triage."""

    is_duplicate: bool = Field(
        description="True if the new issue is clearly a duplicate of one of the candidates."
    )
    best_match_issue_number: Optional[int] = Field(
        default=None,
        description="Issue number of the closest duplicate, or null if none.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence level in the duplicate assessment."
    )
    reason: str = Field(
        description="1-2 concise sentences explaining why it is or is not a duplicate."
    )
    suggested_labels: list[str] = Field(
        default_factory=list,
        description="1 to 3 labels chosen strictly from the repository's available labels.",
    )
    suggested_fix_summary: Optional[str] = Field(
        default=None,
        description="If a matching closed issue exists, summarize the likely cause or resolution; otherwise null.",
    )


def triage_issue(
    new_title: str,
    new_body: str,
    candidates: list[dict],
    available_labels: list[str],
) -> TriageResult:
    """Analyze a new issue against top FAISS candidates using Gemini structured output."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in .env or environment variables.")

    client = genai.Client(api_key=api_key)

    candidate_text = "\n\n".join(
        f"Candidate #{c['number']} (state={c['state']}, sim={c['similarity_score']}, labels={c['labels']}):\n"
        f"Title: {c['title']}\nBody: {(c.get('body') or '')[:500]}"
        for c in candidates
    )

    labels_display = available_labels if available_labels else ["bug", "enhancement", "documentation"]

    prompt = f"""You are a senior open-source maintainer triaging a new GitHub issue.

NEW ISSUE:
Title: {new_title}
Body: {new_body}

TOP SIMILAR PAST ISSUES:
{candidate_text}

AVAILABLE REPOSITORY LABELS (choose ONLY from this list):
{labels_display}

Instructions:
1. Determine if the NEW ISSUE is a duplicate of any candidate issue.
2. Only mark is_duplicate=true if the root cause or bug is genuinely the same (not merely sharing keywords).
3. Suggest 1-3 labels strictly from AVAILABLE REPOSITORY LABELS.
4. If the best match is closed, briefly summarize what likely resolves it based on its text.
"""

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

    response = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=TriageResult,
                    temperature=0.1,
                ),
            )
            break
        except genai_errors.APIError as exc:
            if exc.code in (429, 503) and attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            raise

    result = TriageResult.model_validate_json(response.text)

    # Enforce repo-grounded labels even if the model drifts.
    if available_labels:
        allowed = set(available_labels)
        result.suggested_labels = [lbl for lbl in result.suggested_labels if lbl in allowed][:3]

    return result
