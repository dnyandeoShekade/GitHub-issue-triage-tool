"""Evaluate duplicate-detection recall on real GitHub issues marked as duplicates."""

import argparse
import json
import re
import sys
from pathlib import Path
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.github_fetcher import DATA_DIR, _get_headers, fetch_repo_issues
from src.search_index import build_index_from_issues, search_index
from src.gemini_triage import triage_issue

DUPLICATE_PATTERN = re.compile(r"duplicate\s+of\s+#(\d+)", re.IGNORECASE)


def resolve_canonical_repo(owner: str, repo: str) -> tuple[str, str]:
    """Resolve repo redirects (e.g., tiangolo/fastapi -> fastapi/fastapi) for Search API."""
    url = f"https://api.github.com/repos/{owner}/{repo}"
    resp = requests.get(url, headers=_get_headers(), timeout=15)
    resp.raise_for_status()
    full_name = resp.json().get("full_name", f"{owner}/{repo}")
    canon_owner, canon_repo = full_name.split("/", 1)
    return canon_owner, canon_repo


def fetch_duplicate_pairs(owner: str, repo: str, limit: int = 30) -> list[tuple[dict, int]]:
    """Find closed issues that explicitly reference 'Duplicate of #<number>'."""
    canon_owner, canon_repo = resolve_canonical_repo(owner, repo)
    url = "https://api.github.com/search/issues"
    query = f'repo:{canon_owner}/{canon_repo} is:issue is:closed "Duplicate of"'
    resp = requests.get(
        url,
        headers=_get_headers(),
        params={"q": query, "per_page": min(limit * 2, 100)},
        timeout=20,
    )
    resp.raise_for_status()

    pairs: list[tuple[dict, int]] = []
    headers = _get_headers()
    for item in resp.json().get("items", []):
        if "pull_request" in item:
            continue
        body = item.get("body") or ""
        match = DUPLICATE_PATTERN.search(body)

        # Maintainers often post "Duplicate of #123" in a closing comment rather than the body.
        if not match and item.get("comments", 0) > 0:
            comments_url = item.get("comments_url")
            if comments_url:
                c_resp = requests.get(comments_url, headers=headers, params={"per_page": 20}, timeout=15)
                if c_resp.status_code == 200:
                    for comment in c_resp.json():
                        match = DUPLICATE_PATTERN.search(comment.get("body") or "")
                        if match:
                            break

        if not match:
            continue
        target_num = int(match.group(1))
        if target_num == item["number"]:
            continue
        pairs.append(
            (
                {
                    "number": item["number"],
                    "title": item["title"],
                    "body": body[:1500],
                    "state": item["state"],
                    "labels": [lbl["name"] for lbl in item.get("labels", [])],
                    "html_url": item["html_url"],
                },
                target_num,
            )
        )
        if len(pairs) >= limit:
            break
    return pairs


def fetch_single_issue(owner: str, repo: str, number: int) -> dict | None:
    """Fetch a single issue by number if it is missing from the local cache."""
    url = f"https://api.github.com/repos/{owner}/{repo}/issues/{number}"
    resp = requests.get(url, headers=_get_headers(), timeout=15)
    if resp.status_code != 200:
        return None
    item = resp.json()
    if "pull_request" in item:
        return None
    return {
        "number": item["number"],
        "title": item["title"],
        "body": (item.get("body") or "")[:1500],
        "state": item["state"],
        "labels": [lbl["name"] for lbl in item.get("labels", [])],
        "html_url": item["html_url"],
    }


def run_evaluation(repo_slug: str, limit: int = 25, use_gemini: bool = False) -> None:
    owner, repo = repo_slug.split("/", 1)
    cache_path = DATA_DIR / f"{owner}_{repo}_issues.json"
    if not cache_path.exists():
        print(f"Fetching base issues for {repo_slug}...")
        repo_data = fetch_repo_issues(owner, repo, max_issues=500)
    else:
        repo_data = json.loads(cache_path.read_text(encoding="utf-8"))

    base_issues: list[dict] = repo_data["issues"]
    issue_by_num = {i["number"]: i for i in base_issues}

    print(f"Searching for real 'Duplicate of #' test cases in {repo_slug}...")
    pairs = fetch_duplicate_pairs(owner, repo, limit=limit)
    if not pairs:
        print("No 'Duplicate of #' issues found for this repo.")
        return

    # Ensure every ground-truth original issue is present in the searchable pool.
    for _, target_num in pairs:
        if target_num not in issue_by_num:
            fetched = fetch_single_issue(owner, repo, target_num)
            if fetched:
                issue_by_num[target_num] = fetched

    eval_pairs = [(dup, target) for dup, target in pairs if target in issue_by_num]
    if not eval_pairs:
        print("Could not resolve ground-truth original issues.")
        return

    top1 = top3 = top5 = gemini_hits = 0
    total = len(eval_pairs)

    pool = list(issue_by_num.values())
    index = build_index_from_issues(pool)

    for dup_issue, true_target in eval_pairs:
        raw_candidates = search_index(index, pool, dup_issue["title"], dup_issue["body"], top_k=6)
        candidates = [c for c in raw_candidates if c["number"] != dup_issue["number"]][:5]
        cand_nums = [c["number"] for c in candidates]

        if cand_nums[:1] == [true_target]:
            top1 += 1
        if true_target in cand_nums[:3]:
            top3 += 1
        if true_target in cand_nums[:5]:
            top5 += 1

        if use_gemini:
            triage = triage_issue(
                dup_issue["title"],
                dup_issue["body"],
                candidates,
                repo_data.get("available_labels", []),
            )
            if triage.best_match_issue_number == true_target:
                gemini_hits += 1

    print(f"\n=== Evaluation Results on {repo_slug} ({total} duplicate pairs) ===")
    print(f"FAISS Top-1 Recall: {top1}/{total} ({top1 / total:.1%})")
    print(f"FAISS Top-3 Recall: {top3}/{total} ({top3 / total:.1%})")
    print(f"FAISS Top-5 Recall: {top5}/{total} ({top5 / total:.1%})")
    if use_gemini:
        print(f"Gemini Top-1 Exact Match: {gemini_hits}/{total} ({gemini_hits / total:.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate GitHub Duplicate Issue Finder.")
    parser.add_argument("--repo", default="tiangolo/fastapi", help="Repository in owner/repo format")
    parser.add_argument("--limit", type=int, default=20, help="Number of duplicate issues to test")
    parser.add_argument("--use-gemini", action="store_true", help="Also benchmark Gemini rerank accuracy")
    args = parser.parse_args()
    run_evaluation(args.repo, limit=args.limit, use_gemini=args.use_gemini)
