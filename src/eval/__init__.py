"""Evaluation harness for action-item detection, slot extraction, and end-to-end scoring."""

from src.eval.metrics import evaluate_corpus, evaluate_deadline_cases

__all__ = ["evaluate_corpus", "evaluate_deadline_cases"]
