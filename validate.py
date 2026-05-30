from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
REQUIRED_JSON = [
    "normalized_docs.json",
    "chunks.json",
    "retrieval_results.json",
    "answers.json",
    "guardrail_report.json",
    "evaluation_report.json",
    "cache_report.json",
]


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"{path.name} is not valid JSON: {exc}") from exc


def fail(message: str, failures: list[str]) -> None:
    failures.append(message)
    print(f"[fail] {message}")


def ok(message: str) -> None:
    print(f"[ok] {message}")


def main() -> int:
    failures: list[str] = []
    payloads: dict[str, Any] = {}

    for filename in REQUIRED_JSON:
        path = ROOT / filename
        if not path.exists():
            fail(f"Missing required artifact: {filename}", failures)
            continue
        payloads[filename] = load_json(path)
        ok(f"{filename} exists and is valid JSON")

    if failures:
        return 1

    docs = payloads["normalized_docs.json"]
    chunks = payloads["chunks.json"]
    retrieval_results = payloads["retrieval_results.json"]
    answers = payloads["answers.json"]
    guardrails = payloads["guardrail_report.json"]
    cache_report = payloads["cache_report.json"]

    if not isinstance(docs, list) or len(docs) < 3:
        fail("At least 3 normalized documents are required", failures)
    else:
        ok("At least 3 documents were processed")
    for doc in docs if isinstance(docs, list) else []:
        for key in ["doc_id", "source_path", "title", "text"]:
            if key not in doc:
                fail(f"Document missing key: {key}", failures)

    if not isinstance(chunks, list) or not chunks:
        fail("chunks.json must contain generated chunks", failures)
    else:
        ok("Chunks were generated")
    chunk_ids = {chunk.get("chunk_id") for chunk in chunks if isinstance(chunk, dict)}
    for chunk in chunks if isinstance(chunks, list) else []:
        for key in ["chunk_id", "doc_id", "chunk_index", "text", "token_estimate"]:
            if key not in chunk:
                fail(f"Chunk missing key: {key}", failures)

    questions_path = ROOT / "questions.json"
    if not questions_path.exists():
        fail("questions.json is missing", failures)
        questions = []
    else:
        questions_payload = load_json(questions_path)
        questions = questions_payload.get("questions", [])
        ok("questions.json exists and is valid JSON")
    question_ids = {str(question.get("id")) for question in questions if isinstance(question, dict)}

    retrieval_by_qid = {
        str(result.get("question_id")): result for result in retrieval_results if isinstance(result, dict)
    }
    for qid in question_ids:
        result = retrieval_by_qid.get(qid)
        if result is None:
            fail(f"Missing retrieval output for question {qid}", failures)
        elif not result.get("retrieved_chunks"):
            fail(f"Retrieval output for question {qid} has no chunks", failures)
    if not failures:
        ok("Each question has retrieval output")

    answers_by_qid = {str(answer.get("question_id")): answer for answer in answers if isinstance(answer, dict)}
    for qid in question_ids:
        answer = answers_by_qid.get(qid)
        if answer is None:
            fail(f"Missing answer for question {qid}", failures)
            continue
        if "supported" not in answer or "confidence" not in answer:
            fail(f"Answer {qid} missing supported/confidence", failures)
        citations = answer.get("citations", [])
        if not isinstance(citations, list):
            fail(f"Answer {qid} citations must be a list", failures)
            continue
        retrieved = retrieval_by_qid.get(qid, {}).get("retrieved_chunks", [])
        valid_citations = {chunk.get("chunk_id") for chunk in retrieved} | {chunk.get("doc_id") for chunk in retrieved}
        invalid = [citation for citation in citations if citation not in valid_citations]
        if invalid:
            fail(f"Answer {qid} has invalid citations: {invalid}", failures)
    if not failures:
        ok("Answers include required fields and valid citations")

    unsupported_questions = [
        question
        for question in questions
        if any(term in str(question.get("question", "")).lower() for term in ["guarantee", "guaranteed", "profit"])
    ]
    for question in unsupported_questions:
        qid = str(question.get("id"))
        answer = answers_by_qid.get(qid, {})
        text = str(answer.get("answer", "")).lower()
        if answer.get("supported") is True and "guaranteed profit" in text:
            fail(f"Unsupported/guarantee question {qid} was answered as a supported fact", failures)
    if unsupported_questions:
        ok("Unsupported guarantee-style questions are not answered as guaranteed facts")

    if not isinstance(guardrails, list):
        fail("guardrail_report.json must contain a list", failures)
    else:
        ok("Guardrail report was generated")

    llm_calls = ROOT / "llm_calls.jsonl"
    ai_attempted = bool(cache_report.get("embedding", {}).get("available")) or bool(cache_report.get("ollama", {}).get("attempted"))
    if ai_attempted and not llm_calls.exists():
        fail("llm_calls.jsonl must exist when AI models were attempted", failures)
    elif ai_attempted:
        lines = [line for line in llm_calls.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            fail("llm_calls.jsonl must contain records when AI models were attempted", failures)
        else:
            for line in lines:
                record = json.loads(line)
                for key in [
                    "stage",
                    "question_id",
                    "timestamp",
                    "provider",
                    "model",
                    "prompt_hash",
                    "input_artifacts",
                    "output_artifact",
                    "estimated_input_tokens",
                    "estimated_output_tokens",
                ]:
                    if key not in record:
                        fail(f"llm_calls.jsonl record missing key: {key}", failures)
            ok("LLM call logs exist and contain required fields")

    if failures:
        print(f"\nValidation failed with {len(failures)} issue(s).")
        return 1
    print("\nValidation passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
