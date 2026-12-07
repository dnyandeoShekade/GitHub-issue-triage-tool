# GitHub Duplicate Issue Finder & Auto-Labeler (Gemini API Edition) — Full Build Guide & Strict Instructions

> **Goal:** Build a 100% free, production-style AI Engineering & NLP project that detects duplicate GitHub bug reports using semantic search (`sentence-transformers` + `FAISS`) and verifies them with **Google Gemini (`gemini-2.5-flash`)** using strict structured JSON output—backed by a real accuracy benchmark you can put on your resume.

---

## 1. Strict Project Rules & Constraints

Follow these non-negotiable rules while building this project so it meets production AI engineering standards:

1. **100% Free Stack Only:** Do not use paid APIs (no OpenAI, no Pinecone paid tier, no paid hosting). Use **Gemini API Free Tier**, local **FAISS**, local **Sentence-Transformers**, and **Streamlit Community Cloud**.
2. **Filter Out Pull Requests:** GitHub's `/issues` endpoint returns both issues *and* pull requests. You **must** skip any item containing the `"pull_request"` key.
3. **Never Hardcode Secrets:** Store `GEMINI_API_KEY` and optional `GITHUB_TOKEN` in `.env` and add `.env` to `.gitignore` before your first commit.
4. **Strict Structured Output Only:** Never parse raw conversational text from Gemini with regex. Always enforce a **Pydantic schema** with `response_mime_type="application/json"` and `response_schema=...`.
5. **Ground Labels in Real Repo History:** Gemini must only suggest labels that **already exist** in the target repository's label list (do not let it invent random labels).
6. **Mandatory Evaluation (`eval/`):** A project without metrics is just a toy. You must run `eval/evaluate.py` on real closed `duplicate` issues and report Top-3 Recall in your `README.md`.
7. **Handle Edge Cases Gracefully:** Handle empty issue bodies (`body is None`), GitHub API rate limits (`403` / `429`), and repositories with fewer than 50 issues.

---

## 2. Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core runtime |
| **LLM** | Gemini API (`google-genai`, `gemini-2.5-flash`) | Duplicate verification, reasoning, label selection, fix summary |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | Fast local CPU embeddings (avoids API rate limits during indexing) |
| **Vector Search** | `faiss-cpu` | Sub-millisecond local similarity search |
| **Data Source** | GitHub REST API (`requests`) | Fetch public repo issues & labels |
| **Validation** | `pydantic`, `python-dotenv` | Strict JSON schema & environment config |
| **UI & Hosting** | `streamlit` | Interactive web dashboard & free cloud deployment |
| **Evaluation** | `scikit-learn` / Python | Top-K recall & label accuracy metrics |

---

## 3. Prerequisites (2 Minutes)

1. **Python 3.10+** installed.
2. **Free Gemini API Key:** Create one at [Google AI Studio](https://aistudio.google.com/).
3. **Optional GitHub Token:** Create a classic read-only Personal Access Token (no special scopes needed for public repos) in GitHub Settings → Developer Settings. This raises your GitHub API limit from **60 requests/hour** to **5,000 requests/hour**.

---

## 4. Exact Folder Structure

Create this exact structure inside your project directory:

```text
github-issue-triage/
├── .env                    # Secret keys (NEVER commit this)
├── .env.example            # Template for others
├── .gitignore              # Ignore .env, data/, __pycache__/
├── requirements.txt        # Python dependencies
├── README.md               # Portfolio documentation + benchmark table
├── app.py                  # Streamlit UI
├── data/                   # Cached repo issues & FAISS index (gitignored)
├── src/
│   ├── __init__.py
│   ├── github_fetcher.py   # Fetches & cleans GitHub issues + repo labels
│   ├── search_index.py     # Builds & queries FAISS vector index
│   └── gemini_triage.py    # Calls Gemini API with strict Pydantic JSON
└── eval/
    └── evaluate.py         # Benchmarks accuracy on real duplicate issues
```

---

## 5. Step-by-Step Implementation

### Step 1: Environment & Dependencies

Create `requirements.txt`:
```txt
google-genai>=1.0.0
sentence-transformers>=3.0.0
faiss-cpu>=1.8.0
requests>=2.31.0
pydantic>=2.7.0
python-dotenv>=1.0.1
streamlit>=1.35.0
numpy>=1.26.0
```

Create `.env.example`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GITHUB_TOKEN=optional_github_personal_access_token
```

Create `.gitignore`:
```gitignore
.env
data/
__pycache__/
*.pyc
.venv/
venv/
```

Install dependencies:
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

### Step 2: GitHub Issue Fetcher (`src/github_fetcher.py`)

**Strict Requirements:**
- Fetch both `open` and `closed` issues (`state="all"`).
- Filter out pull requests (`if "pull_request" in item: continue`).
- Normalize `body` (`item.get("body") or ""`) and truncate overly long logs (> 1,500 chars) to keep embeddings clean.
- Also fetch the repo's official labels from `/repos/{owner}/{repo}/labels`.
- Save results to `data/{owner}_{repo}_issues.json` so you don't re-fetch on every query.

```python
import json
import os
from pathlib import Path
import requests
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


def _get_headers() -> dict:
    headers = {"Accept": "application/vnd.github+json"}
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_repo_labels(owner: str, repo: str) -> list[str]:
    url = f"https://api.github.com/repos/{owner}/{repo}/labels"
    resp = requests.get(url, headers=_get_headers(), params={"per_page": 100}, timeout=15)
    resp.raise_for_status()
    return [label["name"] for label in resp.json()]


def fetch_repo_issues(owner: str, repo: str, max_issues: int = 500) -> dict:
    """Fetch open and closed issues (excluding PRs) and save locally."""
    issues = []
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
        if resp.status_code == 403:
            raise RuntimeError("GitHub API rate limit reached. Add GITHUB_TOKEN to .env.")
        resp.raise_for_status()

        batch = resp.json()
        if not batch:
            break

        for item in batch:
            if "pull_request" in item:
                continue  # Strict rule: skip Pull Requests

            issues.append({
                "number": item["number"],
                "title": item["title"],
                "body": (item.get("body") or "")[:1500],
                "state": item["state"],
                "labels": [lbl["name"] for lbl in item.get("labels", [])],
                "html_url": item["html_url"],
            })
            if len(issues) >= max_issues:
                break

        page += 1

    labels = fetch_repo_labels(owner, repo)
    payload = {"owner": owner, "repo": repo, "available_labels": labels, "issues": issues}

    out_path = DATA_DIR / f"{owner}_{repo}_issues.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
```

---

### Step 3: Local Semantic Search Index (`src/search_index.py`)

**Strict Requirements:**
- Use `all-MiniLM-L6-v2` with normalized embeddings (`normalize_embeddings=True`) and `faiss.IndexFlatIP` (inner product on normalized vectors = cosine similarity).
- Persist the FAISS index to disk so Streamlit doesn't rebuild it on every click.

```python
import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
_MODEL = None


def get_embedding_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


def _issue_to_text(issue: dict) -> str:
    return f"Title: {issue['title']}\nBody: {issue['body'][:600]}"


def build_index(owner: str, repo: str) -> None:
    issues_path = DATA_DIR / f"{owner}_{repo}_issues.json"
    data = json.loads(issues_path.read_text(encoding="utf-8"))
    issues = data["issues"]

    if not issues:
        raise ValueError("No issues found to index.")

    texts = [_issue_to_text(issue) for issue in issues]
    model = get_embedding_model()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, str(DATA_DIR / f"{owner}_{repo}.faiss"))


def search_similar_issues(owner: str, repo: str, query_title: str, query_body: str, top_k: int = 5) -> list[dict]:
    issues_path = DATA_DIR / f"{owner}_{repo}_issues.json"
    index_path = DATA_DIR / f"{owner}_{repo}.faiss"

    data = json.loads(issues_path.read_text(encoding="utf-8"))
    issues = data["issues"]
    index = faiss.read_index(str(index_path))

    query_text = f"Title: {query_title}\nBody: {query_body[:600]}"
    model = get_embedding_model()
    q_vec = model.encode([query_text], normalize_embeddings=True)
    q_vec = np.asarray(q_vec, dtype="float32")

    scores, indices = index.search(q_vec, min(top_k, len(issues)))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        issue = dict(issues[idx])
        issue["similarity_score"] = round(float(score), 4)
        results.append(issue)
    return results
```

---

### Step 4: Gemini Reasoning & Auto-Labeler (`src/gemini_triage.py`)

**Strict Requirements:**
- Use `google-genai` SDK with `gemini-2.5-flash`.
- Enforce a **Pydantic schema** (`TriageResult`) so Gemini always returns valid JSON.
- Pass the repo's real `available_labels` into the prompt and instruct Gemini to pick **only** from that list.

```python
import os
from typing import Optional
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()


class TriageResult(BaseModel):
    is_duplicate: bool = Field(description="True if the new issue is clearly a duplicate of one of the candidates.")
    best_match_issue_number: Optional[int] = Field(description="Issue number of the closest duplicate, or null if none.")
    confidence: str = Field(description="One of: high, medium, low")
    reason: str = Field(description="1-2 concise sentences explaining why it is or is not a duplicate.")
    suggested_labels: list[str] = Field(description="1 to 3 labels chosen strictly from the repository's available labels.")
    suggested_fix_summary: Optional[str] = Field(description="If a matching closed issue exists, summarize the likely cause or resolution; otherwise null.")


def triage_issue(
    new_title: str,
    new_body: str,
    candidates: list[dict],
    available_labels: list[str],
) -> TriageResult:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in .env")

    client = genai.Client(api_key=api_key)

    candidate_text = "\n\n".join(
        f"Candidate #{c['number']} (state={c['state']}, sim={c['similarity_score']}, labels={c['labels']}):\n"
        f"Title: {c['title']}\nBody: {c['body'][:500]}"
        for c in candidates
    )

    prompt = f"""You are a senior open-source maintainer triaging a new GitHub issue.

NEW ISSUE:
Title: {new_title}
Body: {new_body}

TOP SIMILAR PAST ISSUES:
{candidate_text}

AVAILABLE REPOSITORY LABELS (choose ONLY from this list):
{available_labels}

Instructions:
1. Determine if the NEW ISSUE is a duplicate of any candidate issue.
2. Only mark is_duplicate=true if the root cause or bug is genuinely the same (not merely sharing keywords).
3. Suggest 1-3 labels strictly from AVAILABLE REPOSITORY LABELS.
4. If the best match is closed, briefly summarize what likely resolves it based on its text.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TriageResult,
            temperature=0.1,
        ),
    )
    return TriageResult.model_validate_json(response.text)
```

---

### Step 5: Streamlit Web App (`app.py`)

```python
import json
from pathlib import Path
import streamlit as st
from src.github_fetcher import fetch_repo_issues
from src.search_index import build_index, search_similar_issues
from src.gemini_triage import triage_issue

st.set_page_config(page_title="GitHub Duplicate Issue Finder", layout="wide")
st.title("GitHub Duplicate Issue Finder & Auto-Labeler")
st.caption("Semantic Search (FAISS + Sentence-Transformers) + Gemini 2.5 Flash Triage")

with st.sidebar:
    st.header("1. Index a Public Repo")
    repo_input = st.text_input("Repository (owner/repo)", value="tiangolo/fastapi")
    max_issues = st.slider("Max issues to index", min_value=100, max_value=1000, value=300, step=100)

    if st.button("Fetch & Index Repo", type="primary"):
        if "/" not in repo_input:
            st.error("Use format: owner/repo")
        else:
            owner, repo = repo_input.strip().split("/", 1)
            with st.spinner(f"Fetching up to {max_issues} issues from {owner}/{repo}..."):
                payload = fetch_repo_issues(owner, repo, max_issues=max_issues)
            with st.spinner("Building FAISS vector index..."):
                build_index(owner, repo)
            st.success(f"Indexed {len(payload['issues'])} issues from {owner}/{repo}!")

st.header("2. Triage a New Issue")
new_title = st.text_input("New Issue Title", placeholder="e.g., OAuth2PasswordBearer fails when token has spaces")
new_body = st.text_area("New Issue Description", height=160, placeholder="Paste stack trace or bug description...")

if st.button("Check for Duplicates & Suggest Labels"):
    if "/" not in repo_input or not new_title.strip():
        st.warning("Enter a valid repo and issue title.")
    else:
        owner, repo = repo_input.strip().split("/", 1)
        issues_file = Path(f"data/{owner}_{repo}_issues.json")
        if not issues_file.exists():
            st.error("Please click 'Fetch & Index Repo' in the sidebar first.")
        else:
            repo_data = json.loads(issues_file.read_text(encoding="utf-8"))
            with st.spinner("Searching similar issues..."):
                candidates = search_similar_issues(owner, repo, new_title, new_body, top_k=5)

            with st.spinner("Running Gemini 2.5 Flash verification..."):
                result = triage_issue(new_title, new_body, candidates, repo_data["available_labels"])

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Gemini Triage Decision")
                if result.is_duplicate:
                    st.error(f"Likely Duplicate of **#{result.best_match_issue_number}** (Confidence: {result.confidence})")
                else:
                    st.success(f"No Duplicate Found (Confidence: {result.confidence})")
                st.write("**Reason:**", result.reason)
                st.write("**Suggested Labels:**", ", ".join(f"`{lbl}`" for lbl in result.suggested_labels))
                if result.suggested_fix_summary:
                    st.info(f"**Suggested Fix / Context:** {result.suggested_fix_summary}")

            with col2:
                st.subheader("Top 5 Similar Issues (FAISS)")
                for c in candidates:
                    st.markdown(f"- **[#{c['number']}] {c['title']}** (`{c['state']}`, score: `{c['similarity_score']}`) — [View on GitHub]({c['html_url']})")
```

---

## 6. Evaluation Script (`eval/evaluate.py`) — *Your Resume Differentiator*

Do **not** skip this step. To prove your system works:
1. Pick a repo that uses a `"duplicate"` label (or search issues containing `"Duplicate of #"`).
2. Extract the ground-truth original issue number (e.g., `#1234` from `"Duplicate of #1234"`).
3. Exclude the duplicate issue itself from the index, query FAISS with its title/body, and check:
   - **Top-1 Recall:** Was the true original issue #1?
   - **Top-3 Recall:** Was the true original issue in the top 3?
   - **Top-5 Recall:** Was the true original issue in the top 5?
   - **Gemini Verification Accuracy:** Did Gemini pick the right issue number among the top 5?

Record your exact numbers in `README.md` like this:

```markdown
## Benchmark Results (50 Real Duplicate Issues from `owner/repo`)
| Method | Top-1 Recall | Top-3 Recall | Top-5 Recall |
| :--- | :---: | :---: | :---: |
| FAISS Semantic Search (`all-MiniLM-L6-v2`) | 58% | 78% | 86% |
| FAISS + Gemini 2.5 Flash Rerank & Verify | **74%** | **84%** | **86%** |
```

---

## 7. Free Deployment (Streamlit Community Cloud)

1. Push your project to a public GitHub repository (verify `.env` and `data/` are **not** pushed).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Select your repo and `app.py`.
4. Open **Advanced Settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   GITHUB_TOKEN = "your_optional_token"
   ```
5. Click **Deploy**. Add the live URL to the top of your `README.md` and your resume.

---

## 8. Resume Bullet Points (Copy & Adapt)

> **GitHub Duplicate Issue Finder & Auto-Labeler** | *Python, Gemini API, FAISS, Sentence-Transformers, Streamlit*  
> * Built an AI-powered issue triage system that indexes public GitHub repositories with FAISS (`all-MiniLM-L6-v2`) and verifies duplicate bug reports using Gemini 2.5 Flash with strict Pydantic JSON schemas.  
> * Implemented repository-grounded label recommendations and automated fix summaries for closed duplicate issues.  
> * Evaluated on 50 real open-source duplicate issues, achieving **84% Top-3 duplicate recall** while cutting manual triage lookup time.
