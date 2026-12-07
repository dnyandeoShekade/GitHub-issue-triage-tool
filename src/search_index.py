"""Build and query a local FAISS semantic search index over GitHub issues."""

import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

_MODEL: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    """Lazy-load and cache the local sentence-transformer model."""
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


def issue_to_text(title: str, body: str) -> str:
    """Format issue title and truncated body for embedding."""
    return f"Title: {title}\nBody: {(body or '')[:600]}"


def build_index_from_issues(issues: list[dict]) -> faiss.IndexFlatIP:
    """Build an in-memory FAISS cosine-similarity index from a list of issues."""
    if not issues:
        raise ValueError("No issues found to index.")

    texts = [issue_to_text(issue["title"], issue.get("body", "")) for issue in issues]
    model = get_embedding_model()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def build_index(owner: str, repo: str) -> None:
    """Build and persist the FAISS index for a cached repository."""
    issues_path = DATA_DIR / f"{owner}_{repo}_issues.json"
    if not issues_path.exists():
        raise FileNotFoundError(f"Cached issues not found at {issues_path}. Fetch the repo first.")

    data = json.loads(issues_path.read_text(encoding="utf-8"))
    index = build_index_from_issues(data["issues"])
    faiss.write_index(index, str(DATA_DIR / f"{owner}_{repo}.faiss"))


def search_index(
    index: faiss.IndexFlatIP,
    issues: list[dict],
    query_title: str,
    query_body: str,
    top_k: int = 5,
) -> list[dict]:
    """Query a FAISS index and return the top_k most similar issues."""
    if not issues:
        return []

    query_text = issue_to_text(query_title, query_body)
    model = get_embedding_model()
    q_vec = model.encode([query_text], normalize_embeddings=True)
    q_vec = np.asarray(q_vec, dtype="float32")

    scores, indices = index.search(q_vec, min(top_k, len(issues)))

    results: list[dict] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        issue = dict(issues[idx])
        issue["similarity_score"] = round(float(score), 4)
        results.append(issue)
    return results


def search_similar_issues(
    owner: str,
    repo: str,
    query_title: str,
    query_body: str,
    top_k: int = 5,
) -> list[dict]:
    """Load persisted repo issues + FAISS index and return top_k matches."""
    issues_path = DATA_DIR / f"{owner}_{repo}_issues.json"
    index_path = DATA_DIR / f"{owner}_{repo}.faiss"

    if not issues_path.exists() or not index_path.exists():
        raise FileNotFoundError("Repository data or FAISS index missing. Fetch & index the repo first.")

    data = json.loads(issues_path.read_text(encoding="utf-8"))
    index = faiss.read_index(str(index_path))
    return search_index(index, data["issues"], query_title, query_body, top_k=top_k)
