"""Streamlit web app for GitHub Duplicate Issue Finder & Auto-Labeler."""

import json
import os
import streamlit as st
from src.github_fetcher import DATA_DIR, fetch_repo_issues
from src.search_index import build_index, search_similar_issues
from src.gemini_triage import triage_issue

# Support Streamlit Community Cloud secrets seamlessly.
for key in ("GEMINI_API_KEY", "GITHUB_TOKEN"):
    if not os.getenv(key) and key in st.secrets:
        os.environ[key] = st.secrets[key]

st.set_page_config(page_title="GitHub Duplicate Issue Finder", layout="wide")
st.title("GitHub Duplicate Issue Finder & Auto-Labeler")
st.caption("Semantic Search (FAISS + Sentence-Transformers) + Gemini 3.5 Flash-Lite Triage")

with st.sidebar:
    st.header("1. Index a Public Repo")
    repo_input = st.text_input("Repository (owner/repo)", value="tiangolo/fastapi")
    max_issues = st.slider("Max issues to index", min_value=100, max_value=1000, value=300, step=100)

    if st.button("Fetch & Index Repo", type="primary"):
        if "/" not in repo_input:
            st.error("Use format: owner/repo")
        else:
            owner, repo = repo_input.strip().split("/", 1)
            try:
                with st.spinner(f"Fetching up to {max_issues} issues from {owner}/{repo}..."):
                    payload = fetch_repo_issues(owner, repo, max_issues=max_issues)
                with st.spinner("Building FAISS vector index..."):
                    build_index(owner, repo)
                st.success(f"Indexed {len(payload['issues'])} issues from {owner}/{repo}!")
            except Exception as exc:
                st.error(f"Failed to index repo: {exc}")

st.header("2. Triage a New Issue")
new_title = st.text_input(
    "New Issue Title",
    placeholder="e.g., OAuth2PasswordBearer fails when token has spaces",
)
new_body = st.text_area(
    "New Issue Description",
    height=160,
    placeholder="Paste stack trace or bug description...",
)

if st.button("Check for Duplicates & Suggest Labels"):
    if "/" not in repo_input or not new_title.strip():
        st.warning("Enter a valid repository and issue title.")
    else:
        owner, repo = repo_input.strip().split("/", 1)
        issues_file = DATA_DIR / f"{owner}_{repo}_issues.json"
        if not issues_file.exists():
            st.error("Please click 'Fetch & Index Repo' in the sidebar first.")
        else:
            try:
                repo_data = json.loads(issues_file.read_text(encoding="utf-8"))
                with st.spinner("Searching similar issues..."):
                    candidates = search_similar_issues(owner, repo, new_title, new_body, top_k=5)

                with st.spinner("Running Gemini 3.5 Flash-Lite verification..."):
                    result = triage_issue(
                        new_title,
                        new_body,
                        candidates,
                        repo_data.get("available_labels", []),
                    )

                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Gemini Triage Decision")
                    if result.is_duplicate:
                        st.error(
                            f"Likely Duplicate of **#{result.best_match_issue_number}** "
                            f"(Confidence: `{result.confidence}`)"
                        )
                    else:
                        st.success(f"No Duplicate Found (Confidence: `{result.confidence}`)")

                    st.write("**Reason:**", result.reason)
                    if result.suggested_labels:
                        st.write(
                            "**Suggested Labels:**",
                            ", ".join(f"`{lbl}`" for lbl in result.suggested_labels),
                        )
                    if result.suggested_fix_summary:
                        st.info(f"**Suggested Fix / Context:** {result.suggested_fix_summary}")

                with col2:
                    st.subheader("Top 5 Similar Issues (FAISS)")
                    for c in candidates:
                        st.markdown(
                            f"- **[#{c['number']}] {c['title']}** "
                            f"(`{c['state']}`, score: `{c['similarity_score']}`) — "
                            f"[View on GitHub]({c['html_url']})"
                        )
            except Exception as exc:
                st.error(f"Triage failed: {exc}")
