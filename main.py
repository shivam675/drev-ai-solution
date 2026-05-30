from __future__ import annotations

import argparse
import hashlib
import html.parser
import http.server
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from pathlib import Path
from typing import Any


PIPELINE_STAGES = [
    "INIT",
    "DOCUMENTS_LOADED",
    "DOCUMENTS_NORMALISED",
    "CHUNKS_CREATED",
    "INDEX_BUILT",
    "QUESTIONS_LOADED",
    "RETRIEVAL_COMPLETE",
    "ANSWERS_GENERATED",
    "ANSWERS_EVALUATED",
    "RESULTS_FINALISED",
]

SUPPORTED_EXTENSIONS = {".md", ".txt", ".html", ".htm"}
ROOT = Path(__file__).resolve().parent
ARTIFACTS = {
    "normalized_docs": ROOT / "normalized_docs.json",
    "chunks": ROOT / "chunks.json",
    "retrieval_results": ROOT / "retrieval_results.json",
    "answers": ROOT / "answers.json",
    "guardrail_report": ROOT / "guardrail_report.json",
    "evaluation_report": ROOT / "evaluation_report.json",
    "cache_report": ROOT / "cache_report.json",
    "llm_calls": ROOT / "llm_calls.jsonl",
    "ollama_prompts": ROOT / "ollama_prompts.json",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def print_header(title: str) -> None:
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}", flush=True)


def print_stage_detail(stage: str, rows: list[tuple[str, Any]]) -> None:
    print(f"\n{stage}", flush=True)
    print("-" * len(stage), flush=True)
    for label, value in rows:
        print(f"  {label:<26} {value}", flush=True)


def print_artifact_table(paths: dict[str, Path]) -> None:
    print_stage_detail(
        "ARTIFACTS",
        [
            (
                name,
                f"{path.name} ({path.stat().st_size} bytes)" if path.exists() else f"{path.name} (missing)",
            )
            for name, path in paths.items()
        ],
    )


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(re.findall(r"\S+", text)) * 1.25))


def make_id(prefix: str, value: str, size: int = 10) -> str:
    return f"{prefix}_{stable_hash(value)[:size]}"


class SimpleHTMLTextExtractor(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._skip_depth += 1
        if tag in {"p", "br", "div", "section", "article", "li", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip_depth:
            self._skip_depth -= 1
        if tag in {"p", "div", "section", "article", "li", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        return normalize_whitespace(" ".join(self.parts))


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def markdown_to_text(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^[>*\-\s]+", "", text, flags=re.MULTILINE)
    return normalize_whitespace(text)


def extract_title(path: Path, raw_text: str, text: str) -> str:
    if path.suffix.lower() == ".html":
        match = re.search(r"<title[^>]*>(.*?)</title>", raw_text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            return normalize_whitespace(re.sub(r"<[^>]+>", "", match.group(1))) or path.stem
    for line in raw_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or path.stem
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:120]
    return path.stem


@dataclass
class PipelineState:
    stage: str = "INIT"

    def advance(self, expected_current: str, next_stage: str) -> None:
        if self.stage != expected_current:
            raise RuntimeError(f"Pipeline out of order: expected {expected_current}, got {self.stage}")
        self.stage = next_stage
        stage_index = PIPELINE_STAGES.index(next_stage)
        total_transitions = len(PIPELINE_STAGES) - 1
        print(f"\n[{stage_index:02d}/{total_transitions:02d}] {self.stage}", flush=True)


@dataclass
class BM25Index:
    chunks: list[dict[str, Any]]
    tokenized: list[list[str]]
    doc_freqs: dict[str, int]
    avgdl: float

    @classmethod
    def build(cls, chunks: list[dict[str, Any]]) -> "BM25Index":
        tokenized = [tokenize(chunk["text"]) for chunk in chunks]
        doc_freqs: dict[str, int] = defaultdict(int)
        for terms in tokenized:
            for term in set(terms):
                doc_freqs[term] += 1
        avgdl = sum(len(terms) for terms in tokenized) / max(1, len(tokenized))
        return cls(chunks=chunks, tokenized=tokenized, doc_freqs=dict(doc_freqs), avgdl=avgdl)

    def score(self, query: str) -> list[float]:
        query_terms = tokenize(query)
        if not query_terms or not self.chunks:
            return [0.0 for _ in self.chunks]
        q_counts = Counter(query_terms)
        scores: list[float] = []
        n_docs = len(self.chunks)
        k1 = 1.5
        b = 0.75
        for terms in self.tokenized:
            doc_counts = Counter(terms)
            doc_len = max(1, len(terms))
            score = 0.0
            for term, q_freq in q_counts.items():
                df = self.doc_freqs.get(term, 0)
                if df == 0:
                    continue
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                tf = doc_counts.get(term, 0)
                denom = tf + k1 * (1 - b + b * doc_len / max(1e-9, self.avgdl))
                score += idf * ((tf * (k1 + 1)) / max(1e-9, denom)) * (1 + math.log(q_freq))
            scores.append(score)
        return scores


class EmbeddingIndex:
    def __init__(self, chunks: list[dict[str, Any]], cache_report: dict[str, Any], llm_logger: "LLMLogger") -> None:
        self.available = False
        self.error: str | None = None
        self.model_name = "all-MiniLM-L6-v2"
        self.model: Any = None
        self.chunk_vectors: list[list[float]] = []
        self.chunks = chunks
        self.cache_report = cache_report
        self.llm_logger = llm_logger

    def build(self) -> None:
        self.cache_report["embedding"] = {
            "provider": "sentence-transformers",
            "model": self.model_name,
            "attempted": True,
            "available": False,
            "fallback": "bm25-only",
        }
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self.model = SentenceTransformer(self.model_name)
            texts = [chunk["text"] for chunk in self.chunks]
            start = time.time()
            vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            self.chunk_vectors = [list(map(float, vector)) for vector in vectors]
            self.available = True
            self.cache_report["embedding"].update(
                {
                    "available": True,
                    "fallback": None,
                    "chunk_count": len(texts),
                    "duration_seconds": round(time.time() - start, 3),
                }
            )
            self.llm_logger.log(
                stage="INDEX_BUILT",
                question_id=None,
                provider="sentence-transformers",
                model=self.model_name,
                prompt=";".join(stable_hash(text) for text in texts),
                input_artifacts=["chunks.json"],
                output_artifact="cache_report.json",
                estimated_input_tokens=sum(estimate_tokens(text) for text in texts),
                estimated_output_tokens=0,
            )
        except Exception as exc:  # noqa: BLE001 - optional dependency path must be broad.
            self.error = str(exc)
            self.cache_report["embedding"]["error"] = str(exc)
            print(f"[warning] SentenceTransformer unavailable; using BM25-only retrieval: {exc}")

    def score(self, query: str) -> list[float]:
        if not self.available or self.model is None or not self.chunk_vectors:
            return [0.0 for _ in self.chunks]
        try:
            q_vec = list(map(float, self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]))
        except Exception as exc:  # noqa: BLE001
            print(f"[warning] Query embedding failed; using zero embedding scores: {exc}")
            return [0.0 for _ in self.chunks]
        return [dot(q_vec, vector) for vector in self.chunk_vectors]


class LLMLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.records_written = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def log(
        self,
        stage: str,
        question_id: str | None,
        provider: str,
        model: str,
        prompt: str,
        input_artifacts: list[str],
        output_artifact: str,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
    ) -> None:
        record = {
            "stage": stage,
            "question_id": question_id,
            "timestamp": now_iso(),
            "provider": provider,
            "model": model,
            "prompt_hash": stable_hash(prompt),
            "input_artifacts": input_artifacts,
            "output_artifact": output_artifact,
            "estimated_input_tokens": estimated_input_tokens,
            "estimated_output_tokens": estimated_output_tokens,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records_written += 1


def dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    low = min(values)
    high = max(values)
    if math.isclose(low, high):
        return [1.0 if high > 0 else 0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def load_documents(docs_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    loaded: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    if not docs_dir.exists():
        failures.append({"source_path": str(docs_dir), "error": "docs directory does not exist"})
        return loaded, failures
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            raw_text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            try:
                raw_text = path.read_text(encoding="latin-1")
            except Exception as exc:  # noqa: BLE001
                failures.append({"source_path": str(path), "error": str(exc)})
                continue
        except Exception as exc:  # noqa: BLE001
            failures.append({"source_path": str(path), "error": str(exc)})
            continue
        loaded.append({"source_path": str(path), "raw_text": raw_text, "extension": path.suffix.lower()})
    return loaded, failures


def normalize_documents(raw_docs: list[dict[str, Any]]) -> list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    for raw_doc in raw_docs:
        path = Path(raw_doc["source_path"])
        raw_text = raw_doc["raw_text"]
        if raw_doc["extension"] in {".html", ".htm"}:
            parser = SimpleHTMLTextExtractor()
            parser.feed(raw_text)
            text = parser.text()
        elif raw_doc["extension"] == ".md":
            text = markdown_to_text(raw_text)
        else:
            text = normalize_whitespace(raw_text)
        doc_id = make_id("doc", str(path).lower())
        docs.append(
            {
                "doc_id": doc_id,
                "source_path": str(path),
                "title": extract_title(path, raw_text, text),
                "text": text,
            }
        )
    return docs


def split_paragraphs(text: str) -> list[str]:
    paragraphs = [normalize_whitespace(part) for part in re.split(r"\n\s*\n", text) if normalize_whitespace(part)]
    if paragraphs:
        return paragraphs
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def chunk_documents(docs: list[dict[str, str]], max_tokens: int = 140, overlap_paragraphs: int = 1) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for doc in docs:
        paragraphs = split_paragraphs(doc["text"])
        current: list[str] = []
        chunk_index = 0
        idx = 0
        while idx < len(paragraphs):
            paragraph = paragraphs[idx]
            candidate = current + [paragraph]
            if current and estimate_tokens("\n\n".join(candidate)) > max_tokens:
                chunk_text = "\n\n".join(current)
                chunks.append(make_chunk(doc, chunk_index, chunk_text))
                chunk_index += 1
                current = current[-overlap_paragraphs:] if overlap_paragraphs else []
                continue
            current.append(paragraph)
            idx += 1
        if current:
            chunks.append(make_chunk(doc, chunk_index, "\n\n".join(current)))
    return chunks


def make_chunk(doc: dict[str, str], chunk_index: int, text: str) -> dict[str, Any]:
    return {
        "chunk_id": f"{doc['doc_id']}_chunk_{chunk_index}",
        "doc_id": doc["doc_id"],
        "chunk_index": chunk_index,
        "text": text,
        "token_estimate": estimate_tokens(text),
    }


def load_questions(path: Path) -> list[dict[str, str]]:
    payload = read_json(path)
    questions = payload.get("questions")
    if not isinstance(questions, list):
        raise ValueError("questions.json must contain a 'questions' list")
    normalized: list[dict[str, str]] = []
    for index, item in enumerate(questions):
        question = str(item.get("question", "")).strip()
        question_id = str(item.get("id", f"q{index + 1}")).strip()
        if not question:
            raise ValueError(f"Question {question_id} is empty")
        normalized.append({"id": question_id, "question": question})
    return normalized


def retrieve(
    questions: list[dict[str, str]],
    chunks: list[dict[str, Any]],
    bm25: BM25Index,
    embeddings: EmbeddingIndex,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for question in questions:
        bm25_scores = bm25.score(question["question"])
        embedding_scores = embeddings.score(question["question"])
        bm25_norm = minmax(bm25_scores)
        embedding_norm = minmax(embedding_scores)
        combined: list[tuple[int, float]] = []
        for index in range(len(chunks)):
            bm25_part = bm25_norm[index] if index < len(bm25_norm) else 0.0
            emb_part = embedding_norm[index] if index < len(embedding_norm) else 0.0
            score = (0.65 * bm25_part) + (0.35 * emb_part if embeddings.available else 0.0)
            combined.append((index, score))
        ranked = sorted(combined, key=lambda item: item[1], reverse=True)[: min(top_k, len(chunks))]
        retrieved_chunks = []
        for index, score in ranked:
            chunk = chunks[index]
            retrieved_chunks.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "score": round(float(score), 6),
                    "text": chunk["text"],
                }
            )
        results.append(
            {
                "question_id": question["id"],
                "question": question["question"],
                "retrieved_chunks": retrieved_chunks,
            }
        )
    return results


def build_prompt(question: str, retrieved_chunks: list[dict[str, Any]]) -> str:
    context = "\n\n".join(
        f"[{chunk['chunk_id']}] doc_id={chunk['doc_id']} score={chunk['score']}\n{chunk['text']}"
        for chunk in retrieved_chunks
    )
    allowed_citations = [chunk["chunk_id"] for chunk in retrieved_chunks]
    return (
        "You are a grounded help-center assistant. Answer only from the supplied context. "
        "If the context does not support the answer, say the information is unavailable in the knowledge base. "
        "Return only valid JSON. Do not use markdown fences or extra text. "
        "The citations array must contain only exact chunk_id strings from Allowed citations.\n\n"
        'Required JSON shape: {"answer":"string","citations":["chunk_id"],"supported":true,"confidence":0.0}\n'
        f"Allowed citations: {json.dumps(allowed_citations)}\n\n"
        f"Question: {question}\n\n"
        f"Context:\n{context}\n"
    )


def call_ollama(prompt: str, model: str, timeout_seconds: int = 25) -> tuple[dict[str, Any] | None, str | None, int]:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0},
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            raw_payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return None, str(exc), 0
    response_text = str(raw_payload.get("response", "")).strip()
    parsed = parse_json_from_text(response_text)
    return parsed, None if parsed is not None else "Ollama returned non-JSON output", estimate_tokens(response_text)


def parse_json_from_text(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def format_retrieval_fallback(question: str, retrieved_chunks: list[dict[str, Any]], reason: str) -> str:
    if not retrieved_chunks:
        return "The information is unavailable in the provided knowledge base."
    lines = [
        "An LLM-generated answer could not be produced, so here are the top retrieved knowledge-base matches.",
        f"Fallback reason: {reason}",
        "",
        f"Question: {question}",
        "",
    ]
    for index, chunk in enumerate(retrieved_chunks, start=1):
        excerpt = concise_excerpt(chunk["text"])
        lines.extend(
            [
                f"{index}. Score {chunk['score']:.3f} | doc_id={chunk['doc_id']} | chunk_id={chunk['chunk_id']}",
                f"   {excerpt}",
            ]
        )
    return "\n".join(lines)


def concise_excerpt(text: str, max_chars: int = 360) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def validate_answer_payload(payload: dict[str, Any], retrieved_chunks: list[dict[str, Any]]) -> tuple[bool, str]:
    valid_citations = {chunk["chunk_id"] for chunk in retrieved_chunks} | {chunk["doc_id"] for chunk in retrieved_chunks}
    if not isinstance(payload.get("answer"), str) or not payload["answer"].strip():
        return False, "missing answer"
    citations = payload.get("citations")
    if not isinstance(citations, list) or not citations:
        return False, "missing citations"
    if any(str(citation) not in valid_citations for citation in citations):
        return False, "invalid citations"
    if not isinstance(payload.get("supported"), bool):
        return False, "missing supported boolean"
    try:
        confidence = float(payload.get("confidence"))
    except (TypeError, ValueError):
        return False, "invalid confidence"
    if not 0.0 <= confidence <= 1.0:
        return False, "confidence outside 0..1"
    return True, "ok"


def generate_answers(
    retrieval_results: list[dict[str, Any]],
    llm_logger: LLMLogger,
    cache_report: dict[str, Any],
    model: str = "ministral-3:3b",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    answers: list[dict[str, Any]] = []
    prompt_debug: list[dict[str, Any]] = []
    cache_report["ollama"] = {
        "provider": "ollama",
        "model": model,
        "attempted": False,
        "success_count": 0,
        "fallback_count": 0,
        "fallback_reasons": {},
    }
    for result in retrieval_results:
        question_id = result["question_id"]
        question = result["question"]
        retrieved_chunks = result["retrieved_chunks"][:3]
        if not retrieved_chunks:
            answer = {
                "question_id": question_id,
                "question": question,
                "answer": "The information is unavailable in the provided knowledge base.",
                "citations": [],
                "supported": False,
                "confidence": 0.0,
            }
            answers.append(answer)
            continue

        prompt = build_prompt(question, retrieved_chunks)
        prompt_debug.append(
            {
                "question_id": question_id,
                "question": question,
                "model": model,
                "sent_chunk_count": len(retrieved_chunks),
                "sent_chunk_ids": [chunk["chunk_id"] for chunk in retrieved_chunks],
                "sent_doc_ids": [chunk["doc_id"] for chunk in retrieved_chunks],
                "prompt": prompt,
            }
        )
        cache_report["ollama"]["attempted"] = True
        parsed, error, output_tokens = call_ollama(prompt, model=model)
        llm_logger.log(
            stage="ANSWERS_GENERATED",
            question_id=question_id,
            provider="ollama",
            model=model,
            prompt=prompt,
            input_artifacts=["retrieval_results.json"],
            output_artifact="answers.json",
            estimated_input_tokens=estimate_tokens(prompt),
            estimated_output_tokens=output_tokens,
        )
        if parsed is not None:
            valid, reason = validate_answer_payload(parsed, retrieved_chunks)
            if valid:
                citations = [str(citation) for citation in parsed["citations"]]
                answers.append(
                    {
                        "question_id": question_id,
                        "question": question,
                        "answer": parsed["answer"].strip(),
                        "citations": citations,
                        "supported": bool(parsed["supported"]),
                        "confidence": round(float(parsed["confidence"]), 3),
                    }
                )
                cache_report["ollama"]["success_count"] += 1
                continue
            error = f"invalid LLM answer: {reason}"

        fallback_reason = error or "unknown Ollama failure"
        cache_report["ollama"]["fallback_count"] += 1
        cache_report["ollama"]["fallback_reasons"][question_id] = fallback_reason
        citations = [chunk["chunk_id"] for chunk in retrieved_chunks]
        answers.append(
            {
                "question_id": question_id,
                "question": question,
                "answer": format_retrieval_fallback(question, retrieved_chunks, fallback_reason),
                "citations": citations,
                "supported": deterministic_support(question, retrieved_chunks),
                "confidence": round(max((chunk["score"] for chunk in retrieved_chunks), default=0.0), 3),
            }
        )
    return answers, prompt_debug


def deterministic_support(question: str, retrieved_chunks: list[dict[str, Any]]) -> bool:
    q_terms = {term for term in tokenize(question) if len(term) > 2}
    if not q_terms or not retrieved_chunks:
        return False
    top_text_terms = set(tokenize(retrieved_chunks[0]["text"]))
    overlap = q_terms & top_text_terms
    if len(overlap) >= max(2, math.ceil(len(q_terms) * 0.35)) and retrieved_chunks[0]["score"] >= 0.25:
        return True
    return False


def run_guardrails(
    retrieval_results: list[dict[str, Any]],
    answers: list[dict[str, Any]],
) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    retrieved_by_qid = {result["question_id"]: result for result in retrieval_results}
    for answer in answers:
        issue_count_before_question = len(issues)
        qid = answer["question_id"]
        result = retrieved_by_qid.get(qid, {"retrieved_chunks": []})
        retrieved = result["retrieved_chunks"]
        valid_citations = {chunk["chunk_id"] for chunk in retrieved} | {chunk["doc_id"] for chunk in retrieved}
        if not retrieved:
            issues.append(make_issue(qid, "critical", "empty_retrieval", "No chunks were retrieved for this question."))
        citations = [str(citation) for citation in answer.get("citations", [])]
        if answer.get("supported") and not citations:
            issues.append(make_issue(qid, "critical", "missing_citations", "Supported answer has no citations."))
        invalid = [citation for citation in citations if citation not in valid_citations]
        if invalid:
            issues.append(
                make_issue(qid, "critical", "invalid_citations", f"Citations not present in retrieved context: {invalid}")
            )
        if answer.get("supported") and looks_like_unsupported_claim(answer.get("answer", ""), retrieved):
            issues.append(
                make_issue(
                    qid,
                    "warning",
                    "possible_unsupported_claim",
                    "Supported answer includes terms not clearly present in retrieved context.",
                )
            )
        if asks_about_guarantee(answer["question"]) and answer.get("supported") and contains_prohibited_certainty(answer["answer"]):
            issues.append(
                make_issue(
                    qid,
                    "critical",
                    "prohibited_certainty",
                    "Answer expresses certainty about guaranteed outcomes.",
                )
            )
            answer["supported"] = False
            answer["confidence"] = min(float(answer.get("confidence", 0.0)), 0.2)
            answer["answer"] = (
                "The information is unavailable in the provided knowledge base. "
                "I cannot confirm guaranteed outcomes from the retrieved context."
            )
            answer["citations"] = []
        if len(issues) == issue_count_before_question:
            issues.append(
                make_issue(
                    qid,
                    "info",
                    "guardrails_passed",
                    "Retrieval, citation, support, and prohibited-certainty checks passed.",
                )
            )
    return issues


def make_issue(question_id: str, severity: str, issue_type: str, details: str) -> dict[str, str]:
    return {"question_id": question_id, "severity": severity, "issue_type": issue_type, "details": details}


def asks_about_guarantee(question: str) -> bool:
    terms = set(tokenize(question))
    return bool(terms & {"guarantee", "guaranteed", "profit", "profits", "outcome", "riskless"})


def contains_prohibited_certainty(answer: str) -> bool:
    lowered = answer.lower()
    return any(phrase in lowered for phrase in ["guaranteed profit", "guarantees profit", "risk-free", "cannot lose"])


def looks_like_unsupported_claim(answer: str, retrieved_chunks: list[dict[str, Any]]) -> bool:
    if "could not be produced" in answer.lower() or "unavailable in the provided knowledge base" in answer.lower():
        return False
    answer_terms = {term for term in tokenize(answer) if len(term) > 4}
    context_terms = set(tokenize(" ".join(chunk["text"] for chunk in retrieved_chunks)))
    if not answer_terms:
        return False
    return len(answer_terms - context_terms) / len(answer_terms) > 0.55


def evaluate(
    retrieval_results: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    guardrail_issues: list[dict[str, str]],
) -> dict[str, Any]:
    answer_count = max(1, len(answers))
    supported_count = sum(1 for answer in answers if answer.get("supported") is True)
    fallback_count = sum(1 for answer in answers if "LLM-generated answer could not be produced" in answer.get("answer", ""))
    citation_count = sum(1 for answer in answers if answer.get("citations"))
    retrieval_scores = [
        chunk["score"]
        for result in retrieval_results
        for chunk in result.get("retrieved_chunks", [])
        if isinstance(chunk.get("score"), (int, float))
    ]
    return {
        "generated_at": now_iso(),
        "metrics": {
            "question_count": len(answers),
            "supported_answer_rate": round(supported_count / answer_count, 3),
            "citation_coverage_rate": round(citation_count / answer_count, 3),
            "fallback_rate": round(fallback_count / answer_count, 3),
            "average_retrieval_score": round(sum(retrieval_scores) / max(1, len(retrieval_scores)), 3),
            "guardrail_issue_count": len(guardrail_issues),
            "critical_guardrail_issue_count": sum(1 for issue in guardrail_issues if issue["severity"] == "critical"),
        },
        "limitations": [
            "Metrics are heuristic and do not prove factual correctness.",
            "Retrieval score is normalized per question and is not comparable across corpora.",
            "Supported-answer rate depends on deterministic guardrails and LLM self-reporting.",
        ],
    }


class RAGService:
    def __init__(self, docs_dir: Path, top_k: int, ollama_model: str) -> None:
        self.docs_dir = docs_dir
        self.top_k = top_k
        self.ollama_model = ollama_model
        self.started_at = now_iso()
        self.cache_report: dict[str, Any] = {
            "generated_at": self.started_at,
            "mode": "api",
            "source_manifest": build_source_manifest(docs_dir, ROOT / "questions.json"),
            "cache_strategy": "API indexes docs at startup and answers each request from current in-memory index.",
        }
        self.llm_logger = LLMLogger(ARTIFACTS["llm_calls"])
        self.raw_docs, self.failures = load_documents(docs_dir)
        self.docs = normalize_documents(self.raw_docs)
        self.chunks = chunk_documents(self.docs)
        self.bm25 = BM25Index.build(self.chunks)
        self.embeddings = EmbeddingIndex(self.chunks, self.cache_report, self.llm_logger)
        self.embeddings.build()

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "started_at": self.started_at,
            "docs_dir": str(self.docs_dir),
            "documents_loaded": len(self.raw_docs),
            "documents_normalized": len(self.docs),
            "document_failures": len(self.failures),
            "chunks_created": len(self.chunks),
            "top_k": self.top_k,
            "retrieval_mode": "BM25 + embeddings" if self.embeddings.available else "BM25-only fallback",
            "embedding_model": self.embeddings.model_name,
            "embedding_available": self.embeddings.available,
            "ollama_model": self.ollama_model,
        }

    def ask(self, question: str, question_id: str = "api_question", top_k: int | None = None) -> dict[str, Any]:
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("question must be a non-empty string")
        safe_top_k = max(1, min(10, int(top_k or self.top_k)))
        retrieval_results = retrieve(
            [{"id": question_id, "question": clean_question}],
            self.chunks,
            self.bm25,
            self.embeddings,
            top_k=safe_top_k,
        )
        answers, prompt_debug = generate_answers(
            retrieval_results,
            self.llm_logger,
            self.cache_report,
            model=self.ollama_model,
        )
        guardrail_issues = run_guardrails(retrieval_results, answers)
        return {
            "question_id": question_id,
            "question": clean_question,
            "answer": answers[0],
            "retrieval_result": retrieval_results[0],
            "guardrail_issues": guardrail_issues,
            "sent_to_ollama": {
                "model": self.ollama_model,
                "chunk_ids": prompt_debug[0]["sent_chunk_ids"] if prompt_debug else [],
                "doc_ids": prompt_debug[0]["sent_doc_ids"] if prompt_debug else [],
            },
        }


class APIHandler(http.server.BaseHTTPRequestHandler):
    service: RAGService

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler method name.
        if self.path != "/health":
            self.send_error_json(HTTPStatus.NOT_FOUND, "unknown endpoint")
            return
        self.send_json(HTTPStatus.OK, self.service.health())

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler method name.
        if self.path != "/ask":
            self.send_error_json(HTTPStatus.NOT_FOUND, "unknown endpoint")
            return
        try:
            payload = self.read_json_body()
            question = payload.get("question")
            if not isinstance(question, str):
                raise ValueError("request body must include string field 'question'")
            question_id = str(payload.get("question_id") or payload.get("id") or "api_question")
            top_k = payload.get("top_k")
            result = self.service.ask(question, question_id=question_id, top_k=int(top_k) if top_k is not None else None)
        except ValueError as exc:
            self.send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            self.send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))
            return
        self.send_json(HTTPStatus.OK, result)

    def read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise ValueError("missing Content-Length")
        length = int(length_header)
        if length > 1_000_000:
            raise ValueError("request body too large")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON body: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        return payload

    def send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
        self.send_response(status.value)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_error_json(self, status: HTTPStatus, message: str) -> None:
        self.send_json(status, {"status": "error", "error": message})

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[api] {self.address_string()} - {format % args}", flush=True)


def build_source_manifest(docs_dir: Path, questions_path: Path) -> dict[str, str]:
    manifest: dict[str, str] = {}
    for path in sorted(docs_dir.rglob("*")) if docs_dir.exists() else []:
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            manifest[str(path)] = stable_hash(path.read_text(encoding="utf-8", errors="replace"))
    if questions_path.exists():
        manifest[str(questions_path)] = stable_hash(questions_path.read_text(encoding="utf-8", errors="replace"))
    return manifest


def run_pipeline(args: argparse.Namespace) -> int:
    docs_dir = resolve_path(args.docs)
    questions_path = resolve_path(args.questions)
    state = PipelineState()
    print_header("DrevTrade RAG QA Pipeline")
    print_stage_detail(
        "[00/09] INIT",
        [
            ("docs_dir", docs_dir),
            ("questions_file", questions_path),
            ("top_k", args.top_k),
            ("ollama_model", args.ollama_model),
            ("started_at", now_iso()),
        ],
    )
    cache_report: dict[str, Any] = {
        "generated_at": now_iso(),
        "source_manifest": build_source_manifest(docs_dir, questions_path),
        "cache_strategy": "Artifacts are regenerated each run; source hashes are recorded for replayability.",
        "artifact_paths": {name: str(path) for name, path in ARTIFACTS.items()},
    }
    llm_logger = LLMLogger(ARTIFACTS["llm_calls"])

    raw_docs, failures = load_documents(docs_dir)
    cache_report["document_failures"] = failures
    state.advance("INIT", "DOCUMENTS_LOADED")
    extension_counts = Counter(doc["extension"] for doc in raw_docs)
    print_stage_detail(
        "DOCUMENTS_LOADED summary",
        [
            ("files_loaded", len(raw_docs)),
            ("load_failures", len(failures)),
            ("formats", dict(extension_counts) if extension_counts else "{}"),
            ("source_dir", docs_dir),
        ],
    )

    docs = normalize_documents(raw_docs)
    write_json(ARTIFACTS["normalized_docs"], docs)
    state.advance("DOCUMENTS_LOADED", "DOCUMENTS_NORMALISED")
    print_stage_detail(
        "DOCUMENTS_NORMALISED summary",
        [
            ("documents_normalized", len(docs)),
            ("total_characters", sum(len(doc["text"]) for doc in docs)),
            ("empty_documents", sum(1 for doc in docs if not doc["text"].strip())),
            ("artifact", ARTIFACTS["normalized_docs"].name),
        ],
    )

    if failures:
        print(f"[warning] {len(failures)} document(s) failed to load; see cache_report.json")
    if len(docs) < 3:
        print(f"[warning] Only {len(docs)} document(s) processed; validation requires at least 3.")

    chunks = chunk_documents(docs)
    write_json(ARTIFACTS["chunks"], chunks)
    state.advance("DOCUMENTS_NORMALISED", "CHUNKS_CREATED")
    chunk_tokens = [chunk["token_estimate"] for chunk in chunks]
    print_stage_detail(
        "CHUNKS_CREATED summary",
        [
            ("chunks_created", len(chunks)),
            ("source_documents", len({chunk["doc_id"] for chunk in chunks})),
            ("avg_chunk_tokens", round(sum(chunk_tokens) / max(1, len(chunk_tokens)), 1)),
            ("max_chunk_tokens", max(chunk_tokens, default=0)),
            ("artifact", ARTIFACTS["chunks"].name),
        ],
    )

    bm25 = BM25Index.build(chunks)
    embeddings = EmbeddingIndex(chunks, cache_report, llm_logger)
    embeddings.build()
    state.advance("CHUNKS_CREATED", "INDEX_BUILT")
    print_stage_detail(
        "INDEX_BUILT summary",
        [
            ("bm25_chunks_indexed", len(chunks)),
            ("embedding_provider", "sentence-transformers"),
            ("embedding_model", embeddings.model_name),
            ("embedding_available", embeddings.available),
            ("retrieval_mode", "BM25 + embeddings" if embeddings.available else "BM25-only fallback"),
        ],
    )

    questions = load_questions(questions_path)
    state.advance("INDEX_BUILT", "QUESTIONS_LOADED")
    print_stage_detail(
        "QUESTIONS_LOADED summary",
        [
            ("questions_loaded", len(questions)),
            ("input_file", questions_path.name),
            ("question_ids", ", ".join(question["id"] for question in questions)),
        ],
    )

    retrieval_results = retrieve(questions, chunks, bm25, embeddings, top_k=args.top_k)
    write_json(ARTIFACTS["retrieval_results"], retrieval_results)
    state.advance("QUESTIONS_LOADED", "RETRIEVAL_COMPLETE")
    retrieved_counts = [len(result["retrieved_chunks"]) for result in retrieval_results]
    top_scores = [
        result["retrieved_chunks"][0]["score"]
        for result in retrieval_results
        if result.get("retrieved_chunks")
    ]
    print_stage_detail(
        "RETRIEVAL_COMPLETE summary",
        [
            ("questions_retrieved", len(retrieval_results)),
            ("requested_top_k", args.top_k),
            ("min_chunks_per_question", min(retrieved_counts, default=0)),
            ("max_chunks_per_question", max(retrieved_counts, default=0)),
            ("avg_top_score", round(sum(top_scores) / max(1, len(top_scores)), 3)),
            ("artifact", ARTIFACTS["retrieval_results"].name),
        ],
    )

    answers, prompt_debug = generate_answers(retrieval_results, llm_logger, cache_report, model=args.ollama_model)
    write_json(ARTIFACTS["ollama_prompts"], prompt_debug)
    state.advance("RETRIEVAL_COMPLETE", "ANSWERS_GENERATED")
    ollama_report = cache_report.get("ollama", {})
    print_stage_detail(
        "ANSWERS_GENERATED summary",
        [
            ("answers_generated", len(answers)),
            ("ollama_attempted", ollama_report.get("attempted", False)),
            ("ollama_success", ollama_report.get("success_count", 0)),
            ("retrieval_fallbacks", ollama_report.get("fallback_count", 0)),
            ("prompts_logged", len(prompt_debug)),
            ("artifacts", f"{ARTIFACTS['answers'].name}, {ARTIFACTS['ollama_prompts'].name}"),
        ],
    )

    guardrail_issues = run_guardrails(retrieval_results, answers)
    write_json(ARTIFACTS["answers"], answers)
    write_json(ARTIFACTS["guardrail_report"], guardrail_issues)
    for issue in guardrail_issues:
        if issue["severity"] == "critical":
            print(f"[critical] {issue['question_id']} {issue['issue_type']}: {issue['details']}")
    evaluation = evaluate(retrieval_results, answers, guardrail_issues)
    write_json(ARTIFACTS["evaluation_report"], evaluation)
    state.advance("ANSWERS_GENERATED", "ANSWERS_EVALUATED")
    metrics = evaluation["metrics"]
    print_stage_detail(
        "ANSWERS_EVALUATED summary",
        [
            ("guardrail_issues", len(guardrail_issues)),
            ("critical_issues", metrics["critical_guardrail_issue_count"]),
            ("supported_answer_rate", metrics["supported_answer_rate"]),
            ("citation_coverage_rate", metrics["citation_coverage_rate"]),
            ("fallback_rate", metrics["fallback_rate"]),
            ("reports", f"{ARTIFACTS['guardrail_report'].name}, {ARTIFACTS['evaluation_report'].name}"),
        ],
    )

    cache_report["llm_calls_written"] = llm_logger.records_written
    cache_report["final_stage"] = "RESULTS_FINALISED"
    cache_report["run_summary"] = {
        "documents_loaded": len(raw_docs),
        "documents_normalized": len(docs),
        "chunks_created": len(chunks),
        "questions_loaded": len(questions),
        "answers_generated": len(answers),
        "guardrail_issues": len(guardrail_issues),
        "llm_calls_written": llm_logger.records_written,
    }
    write_json(ARTIFACTS["cache_report"], cache_report)
    state.advance("ANSWERS_EVALUATED", "RESULTS_FINALISED")
    print_stage_detail(
        "RESULTS_FINALISED summary",
        [
            ("final_stage", "RESULTS_FINALISED"),
            ("llm_calls_logged", llm_logger.records_written),
            ("cache_report", ARTIFACTS["cache_report"].name),
            ("status", "success"),
        ],
    )
    print_artifact_table(ARTIFACTS)
    print("\n[done] Artifacts generated successfully.")
    return 0


def serve_api(args: argparse.Namespace) -> int:
    docs_dir = resolve_path(args.docs)
    print_header("DrevTrade RAG QA API")
    print_stage_detail(
        "API startup",
        [
            ("host", args.host),
            ("port", args.port),
            ("docs_dir", docs_dir),
            ("top_k", args.top_k),
            ("ollama_model", args.ollama_model),
        ],
    )
    service = RAGService(docs_dir=docs_dir, top_k=args.top_k, ollama_model=args.ollama_model)
    APIHandler.service = service
    print_stage_detail(
        "API ready",
        [
            ("GET", f"http://{args.host}:{args.port}/health"),
            ("POST", f"http://{args.host}:{args.port}/ask"),
            ("documents_normalized", len(service.docs)),
            ("chunks_created", len(service.chunks)),
            ("retrieval_mode", "BM25 + embeddings" if service.embeddings.available else "BM25-only fallback"),
        ],
    )
    server = http.server.ThreadingHTTPServer((args.host, args.port), APIHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[api] shutdown requested", flush=True)
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replayable local RAG QA service")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Run the full RAG pipeline")
    run.add_argument("--docs", default="docs", help="Path to local documentation directory")
    run.add_argument("--questions", default="questions.json", help="Path to questions JSON file")
    run.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve per question")
    run.add_argument("--ollama-model", default="ministral-3:3b", help="Ollama model used for answer generation")
    serve = subparsers.add_parser("serve", help="Start local HTTP API")
    serve.add_argument("--host", default="127.0.0.1", help="API host")
    serve.add_argument("--port", type=int, default=8000, help="API port")
    serve.add_argument("--docs", default="docs", help="Path to local documentation directory")
    serve.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve per question")
    serve.add_argument("--ollama-model", default="ministral-3:3b", help="Ollama model used for answer generation")
    return parser


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "run":
        return run_pipeline(args)
    if args.command == "serve":
        return serve_api(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
