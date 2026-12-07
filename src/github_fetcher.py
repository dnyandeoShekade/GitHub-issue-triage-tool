"""Fetch and clean GitHub issues and repository labels via the GitHub REST API."""

import json
import os
from pathlib import Path
import requests
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)


def _get_headers() -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json"}
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_repo_labels(owner: str, repo: str) -> list[str]:
    """Fetch up to 100 official labels configured on the repository."""
    url = f"https://api.github.com/repos/{owner}/{repo}/labels"
    resp = requests.get(url, headers=_get_headers(), params={"per_page": 100}, timeout=15)
    if resp.status_code == 404:
        raise ValueError(f"Repository '{owner}/{repo}' not found on GitHub.")
    if resp.status_code in (403, 429):
        raise RuntimeError("GitHub API rate limit reached. Add GITHUB_TOKEN to .env.")
    resp.raise_for_status()
    return [label["name"] for label in resp.json()]


def fetch_repo_issues(owner: str, repo: str, max_issues: int = 500) -> dict:
    """Fetch open and closed issues (excluding PRs) and cache them locally."""
    issues: list[dict] = []
    page = 1
    headers = _get_headers()

    while len(issues) < max_issues:
        url = f"https://api.github.com/repos/{owner}/{repo}/issues"
        params = {
            "state": "all",
            "per_page": 100,
            "page": page,
            "sort": "updated",
            "direction": "desc",
        }
        resp = requests.get(url, headers=headers, params=params, timeout=20)
        if resp.status_code == 404:
            raise ValueError(f"Repository '{owner}/{repo}' not found on GitHub.")
        if resp.status_code in (403, 429):
            raise RuntimeError("GitHub API rate limit reached. Add GITHUB_TOKEN to .env.")
        resp.raise_for_status()

        batch = resp.json()
        if not batch:
            break

        for item in batch:
            # GitHub's /issues endpoint includes pull requests; skip them.
            if "pull_request" in item:
                continue

            issues.append(
                {
                    "number": item["number"],
                    "title": item["title"],
                    "body": (item.get("body") or "")[:1500],
                    "state": item["state"],
                    "labels": [lbl["name"] for lbl in item.get("labels", [])],
                    "html_url": item["html_url"],
                }
            )
            if len(issues) >= max_issues:
                break

        page += 1

    labels = fetch_repo_labels(owner, repo)
    payload = {
        "owner": owner,
        "repo": repo,
        "available_labels": labels,
        "issues": issues,
    }

    out_path = DATA_DIR / f"{owner}_{repo}_issues.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
