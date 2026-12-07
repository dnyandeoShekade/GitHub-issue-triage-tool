# GitHub Duplicate Issue Finder & Auto-Labeler

An AI-powered open-source issue triage tool that indexes public GitHub repositories using **FAISS** (`all-MiniLM-L6-v2` embeddings) and verifies duplicate bug reports with **Google Gemini 3.5 Flash-Lite** using strict Pydantic JSON schemas.

## Features
- **Semantic Duplicate Search:** Finds similar open and closed issues by meaning, not just keyword overlap.
- **Gemini 3.5 Flash-Lite Verification:** Confirms whether a new issue shares the same root cause and summarizes fixes from closed matches.
- **Repo-Grounded Auto-Labeling:** Recommends 1–3 labels strictly from the repository's existing label set.
- **Built-in Evaluation (`eval/`):** Benchmarks Top-1, Top-3, and Top-5 recall on real closed `Duplicate of #...` GitHub issues.

## Quick Start

1. **Create a virtual environment & install dependencies**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure API keys**
   Copy `.env.example` to `.env` and add your free key from [Google AI Studio](https://aistudio.google.com/):
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GITHUB_TOKEN=optional_github_personal_access_token
   ```

3. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

4. **Run the evaluation benchmark**
   ```bash
   python eval/evaluate.py --repo tiangolo/fastapi --limit 20
   # Include Gemini verification accuracy:
   python eval/evaluate.py --repo tiangolo/fastapi --limit 20 --use-gemini
   ```

## Benchmark Results (`tiangolo/fastapi`, 10 real duplicate pairs)
| Metric | Score |
| :--- | :---: |
| FAISS Top-1 Recall | 6/10 (60.0%) |
| FAISS Top-3 Recall | 7/10 (70.0%) |
| FAISS Top-5 Recall | 7/10 (70.0%) |
| Gemini 3.5 Flash-Lite Top-1 Exact Match | 3/10 (30.0%) |

## Tech Stack
- **LLM:** Google Gemini API (`google-genai`, `gemini-3.5-flash-lite`)
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Vector Search:** `faiss-cpu`
- **Validation:** `pydantic`
- **UI:** `streamlit`
