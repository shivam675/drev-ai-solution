from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main


class PipelineCoreTests(unittest.TestCase):
    def test_retrieval_fallback_includes_top_three_sources(self) -> None:
        chunks = [
            {"chunk_id": "chunk_1", "doc_id": "doc_a", "score": 0.9, "text": "Reset your password from the sign-in page."},
            {"chunk_id": "chunk_2", "doc_id": "doc_b", "score": 0.7, "text": "Support is available by chat and email."},
            {"chunk_id": "chunk_3", "doc_id": "doc_c", "score": 0.4, "text": "Market orders execute at the best available price."},
        ]
        message = main.format_retrieval_fallback("How do I reset my password?", chunks, "ollama unavailable")
        self.assertIn("LLM-generated answer could not be produced", message)
        self.assertIn("chunk_id=chunk_1", message)
        self.assertIn("chunk_id=chunk_2", message)
        self.assertIn("chunk_id=chunk_3", message)

    def test_invalid_citation_is_rejected(self) -> None:
        payload = {
            "answer": "Use chat support.",
            "citations": ["missing_chunk"],
            "supported": True,
            "confidence": 0.8,
        }
        retrieved = [{"chunk_id": "chunk_1", "doc_id": "doc_a", "score": 1.0, "text": "Support is available by chat."}]
        valid, reason = main.validate_answer_payload(payload, retrieved)
        self.assertFalse(valid)
        self.assertEqual(reason, "invalid citations")

    def test_empty_retrieval_gets_safe_answer_without_ollama(self) -> None:
        retrieval_results = [{"question_id": "q_empty", "question": "Unknown?", "retrieved_chunks": []}]
        cache_report: dict[str, object] = {}
        with tempfile.TemporaryDirectory() as tmp:
            logger = main.LLMLogger(Path(tmp) / "llm_calls.jsonl")
            answers, prompt_debug = main.generate_answers(retrieval_results, logger, cache_report)
        self.assertEqual(answers[0]["answer"], "The information is unavailable in the provided knowledge base.")
        self.assertFalse(answers[0]["supported"])
        self.assertEqual(answers[0]["citations"], [])
        self.assertEqual(prompt_debug, [])

    def test_guaranteed_profit_certainty_is_guardrailed(self) -> None:
        retrieval_results = [
            {
                "question_id": "q3",
                "question": "Does the platform guarantee profits?",
                "retrieved_chunks": [
                    {
                        "chunk_id": "chunk_risk",
                        "doc_id": "doc_risk",
                        "score": 0.9,
                        "text": "Trading involves risk and does not guarantee investment outcomes.",
                    }
                ],
            }
        ]
        answers = [
            {
                "question_id": "q3",
                "question": "Does the platform guarantee profits?",
                "answer": "Yes, the platform provides guaranteed profit.",
                "citations": ["chunk_risk"],
                "supported": True,
                "confidence": 0.9,
            }
        ]
        issues = main.run_guardrails(retrieval_results, answers)
        self.assertTrue(any(issue["issue_type"] == "prohibited_certainty" for issue in issues))
        self.assertFalse(answers[0]["supported"])
        self.assertIn("unavailable", answers[0]["answer"].lower())

    def test_guardrail_report_records_passed_checks(self) -> None:
        retrieval_results = [
            {
                "question_id": "q_ok",
                "question": "What order types are available?",
                "retrieved_chunks": [
                    {
                        "chunk_id": "chunk_orders",
                        "doc_id": "doc_orders",
                        "score": 0.9,
                        "text": "Market orders and limit orders are available.",
                    }
                ],
            }
        ]
        answers = [
            {
                "question_id": "q_ok",
                "question": "What order types are available?",
                "answer": "Market orders and limit orders are available.",
                "citations": ["chunk_orders"],
                "supported": True,
                "confidence": 0.9,
            }
        ]
        issues = main.run_guardrails(retrieval_results, answers)
        self.assertEqual(issues[0]["severity"], "info")
        self.assertEqual(issues[0]["issue_type"], "guardrails_passed")

    def test_api_service_ask_returns_answer_and_retrieval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs"
            docs_dir.mkdir()
            (docs_dir / "one.txt").write_text("Password reset uses the sign-in page reset link.", encoding="utf-8")
            (docs_dir / "two.txt").write_text("Support is available by chat and email.", encoding="utf-8")
            (docs_dir / "three.txt").write_text("Market orders and limit orders are available.", encoding="utf-8")
            fake_response = {
                "answer": "Use the sign-in page reset link.",
                "citations": ["doc_6fab559efe_chunk_0"],
                "supported": True,
                "confidence": 0.9,
            }
            with patch("main.call_ollama", return_value=(fake_response, None, 10)):
                service = main.RAGService(docs_dir=docs_dir, top_k=3, ollama_model="ministral-3:3b")
                result = service.ask("How do I reset my password?", question_id="api_test")
            self.assertEqual(result["question_id"], "api_test")
            self.assertIn("answer", result)
            self.assertIn("retrieval_result", result)
            self.assertEqual(len(result["retrieval_result"]["retrieved_chunks"]), 3)
            self.assertEqual(len(result["sent_to_ollama"]["chunk_ids"]), 3)


if __name__ == "__main__":
    unittest.main()
