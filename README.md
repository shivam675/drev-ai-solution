# DrevTrade Local RAG QA

This project implements a replayable retrieval-augmented question-answering pipeline for a small local help center.

## Run

```bash
python main.py run
python validate.py
python test_pipeline.py
```

Optional local API:

```bash
python main.py serve --host 127.0.0.1 --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Ask endpoint:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"What order types are available?\",\"question_id\":\"api_q1\"}"
```

The basic path uses only the Python standard library. Optional semantic retrieval uses `sentence-transformers` with `all-MiniLM-L6-v2` if it is already installed and available. Optional answer generation uses local Ollama with the `ministral-3:3b` model at `http://localhost:11434`.

If SentenceTransformer is unavailable, retrieval falls back to BM25. If Ollama fails or returns unusable output, `answers.json` contains a formatted top-3 retrieval fallback with source chunk IDs.

## Pipeline

The CLI enforces these stages:

```text
INIT
 -> DOCUMENTS_LOADED
 -> DOCUMENTS_NORMALISED
 -> CHUNKS_CREATED
 -> INDEX_BUILT
 -> QUESTIONS_LOADED
 -> RETRIEVAL_COMPLETE
 -> ANSWERS_GENERATED
 -> ANSWERS_EVALUATED
 -> RESULTS_FINALISED
```

## Inputs

- `docs/` with `.md`, `.txt`, `.html`, or `.htm` files
- `questions.json` with a top-level `questions` list

The evaluator can replace either input. Generated artifacts are regenerated on each run.

## Outputs

- `normalized_docs.json`
- `chunks.json`
- `retrieval_results.json`
- `answers.json`
- `guardrail_report.json`
- `evaluation_report.json`
- `cache_report.json`
- `llm_calls.jsonl`
- `ollama_prompts.json` debug artifact showing exact top-k chunks sent to Ollama

## Guardrails

The pipeline checks for empty retrieval results, missing citations, invalid citations, possible unsupported claims, and prohibited certainty around guaranteed outcomes. Critical guardrail issues are printed in terminal output and recorded in `guardrail_report.json`. Questions with no violations are recorded as `info` outcomes so the report shows guardrails actually ran.

## API

- `GET /health` returns service status, document counts, chunk count, retrieval mode, embedding status, and Ollama model.
- `POST /ask` accepts JSON with `question`, optional `question_id`, and optional `top_k`. It returns the generated answer, retrieved chunks, guardrail issues, and exact chunk IDs sent to Ollama.
