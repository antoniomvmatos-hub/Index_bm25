# CLAUDE.md — Hybrid Search RAG (NVIDIA 10-K)

Local RAG over NVIDIA's FY2026 10-K: hybrid retrieval (BM25 + dense) → RRF fusion → cross-encoder rerank → generation with `[S#]` citations → citation verification. Portfolio project; the point is **measured, explainable improvements**, not just working code.

Current session state and next steps (loaded automatically):
@HANDOFF.md

## Stack
- Python on Windows (PowerShell), virtualenv in `venv/`
- BM25: `rank_bm25` → `indexes/bm25_index.pkl`
- Dense: `BAAI/bge-large-en-v1.5` + ChromaDB → `indexes/chroma_db/`
- Fusion: Reciprocal Rank Fusion (k=60), 50 candidates per retriever
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Generators (Ollama, local): `llama3.2:3b` (default in `generate.py`), `qwen2.5:7b` (also the eval judge and the contextual-retrieval prefix generator)
- Semantic verification: LettuceDetect (`KRLabsOrg/lettucedect-base-modernbert-en-v1`)

## Pipeline (in order)
1. `parse_nvidia_10k.py` → `chunks/chunks_nvidia.jsonl` (deterministic parser; tables tagged `[TABELA]`; breadcrumb `Item > Subsection` per chunk). **Not in this repo** — only in the original `Index_bm25` folder.
2. `index_bm25.py`, `index_embeddings.py` → `indexes/`
3. `hybrid_search.py` (BM25 + dense + RRF) → `Rerank.py` (cross-encoder). Note: the file is `Rerank.py` but code imports it as `from rerank import ...`; this only works on case-insensitive filesystems (Windows).
4. `build_prompt.py` → `generate.py` → `verify_citations.py` (structural) → `verify_semantic.py` (LettuceDetect); `answer.py` runs it all end-to-end

## Commands
```powershell
.\venv\Scripts\Activate.ps1
python answer.py --query "<question>"                       # end-to-end answer
python index_bm25.py; python index_embeddings.py            # rebuild indexes (~7 min)
python evaluate_retrieval.py                                # recall@k, MRR: bm25 / dense / hybrid
python evaluate_retrieval_v2.py                             # same + hybrid_rerank (full pipeline; slower)
python evaluate_generation.py --no-judge > aval_<name>.txt 2>&1   # faithfulness, abstention (~15-20 min); default llama3.2:3b, use --model qwen2.5:7b
python diagnose_failures.py                                 # retrieval vs generation failures
```
Eval set: `eval_dataset.jsonl` (loaded by all eval/diagnose scripts) — 50 questions: 17 numeric, 13 factual, 8 out_of_scope, 7 multi_hop, 5 ambiguous. Out-of-scope questions have no `relevant_chunk_ids` and are excluded from retrieval metrics.

## Rules
- **Never overwrite a baseline.** Before re-indexing or re-evaluating, copy current chunks/indexes/results (`Copy-Item`) — `evaluate_generation.py` overwrites `eval_results/generation_results.json`.
- **One change per experiment.** Change one variable, re-run the same eval, compare against the saved baseline, report numbers (MRR, recall@k, faithfulness, verdict counts).
- **Keep the abstention sentence literal:** `I cannot answer this question based on the provided context.` Detection depends on the exact string.
- **Keep the verification order:** structural (cheap regex) first, semantic (LettuceDetect) only if structural passes and the answer is not an abstention.
- Never commit `venv/`, model files, or `.txt` scratch outputs. Chroma rewrites metadata on read: discard fake diffs with `git checkout -- indexes/chroma_db`.
- Never put secrets in code or docs.
- Prefer small, explained changes. Ask before long-running jobs (re-indexing, full evals, contextual generation).

## Conventions
- **Language:** all code, comments, docs, commit messages and skills in English.
- **Git:** never push to `main` directly. One branch per task: `YYYY-MM-DD/<short-task>` (e.g. `2026-12-19/fix-abstention`). Small commits with clear messages. Open a PR describing what, why, and before/after metrics; the owner reviews and squash-merges.
- **End of session:** run `/handoff` to update `HANDOFF.md`, and commit it with the work.
- `PROJECT_LOG.md` is the detailed human-readable history; `HANDOFF.md` is the current state. Don't duplicate between them.
