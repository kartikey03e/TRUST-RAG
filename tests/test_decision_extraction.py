"""Tests for reading decisions out of model answers, and for the follow-up step."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_default_config
from src.decision_extractor import DecisionExtractor, parse_decision, summarize_decisions
from src.generator import BiomedicalGenerator
from src.retriever import EvidenceBlock


class TestParseDecision(unittest.TestCase):
    def check(self, expected, *texts):
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(parse_decision(text), expected)

    def test_final_answer_line(self):
        self.check("yes", "Reasoning.\n\nFINAL ANSWER: YES", "x\n**Final Answer: YES**\n\nBecause")
        self.check("no", "FINAL ANSWER: **NO**.", "**FINAL ANSWER:** NO", "Final Answer:\nNo")
        self.check("maybe", "FINAL ANSWER: <MAYBE>\nFINAL ANSWER: MAYBE")

    def test_other_labels(self):
        self.check("no", "Therefore the answer is no.", "Conclusion: NO")
        self.check("yes", "The answer to this question is 'yes'.")

    def test_unlabelled(self):
        self.check("yes", "we can conclude:\n\n**YES**, a coordinator helps.", "So, YES.", "yes")

    def test_cut_off_or_missing(self):
        self.check(
            None, "", None, "Source 1 suggests that some form of", "FINAL ANSWER:",
            "The final answer is no longer in doubt", "There is no", "Maybe the drug helps",
        )

    def test_echoed_instructions_are_not_decisions(self):
        template = get_default_config()["generation"]["prompt_template"]
        self.check(
            None, template, "state your answer as exactly one of: YES, NO, or MAYBE.",
            "FINAL ANSWER: YES, NO, or MAYBE", "YES, NO, or MAYBE", "Answer: yes/no/maybe",
        )

    def test_conflicts(self):
        self.check("no", "FINAL ANSWER: YES\nOn reflection:\nFINAL ANSWER: NO")
        self.check("no", "The answer is yes.\nFINAL ANSWER: NO")
        self.check(None, "YES, in adults.\nNO, in children.")


class TestExtractor(unittest.TestCase):
    def test_methods_and_summary(self):
        records = [
            {"raw_output": "FINAL ANSWER: YES", "finish_reason": "stop"},
            {"raw_output": "It appears that", "followup_output": "NO", "finish_reason": "length"},
            {"raw_output": "It appears that", "followup_output": "I cannot say"},
            {"raw_output": "It appears that"},
        ]
        got = DecisionExtractor().extract_batch(records)
        self.assertEqual(
            [(d["decision"], d["method"]) for d in got],
            [("yes", "stated"), ("no", "followup"), ("unparsed", "unparsed"), ("unparsed", "unparsed")],
        )
        summary = summarize_decisions(records, got)
        self.assertEqual((summary["unparsed"], summary["hit_token_limit"]), (2, 1))


class TestGenerator(unittest.TestCase):
    def setUp(self):
        self.gen = BiomedicalGenerator.from_config(model_key="qwen")
        self.calls = []

    def generate(self, *replies):
        replies = iter(replies)

        def fake(prompt, max_tokens):
            self.calls.append((prompt, max_tokens))
            return next(replies)

        self.gen._complete = fake
        return self.gen.generate("Q?", [EvidenceBlock("1", "Evidence.", 0.1, 1)], "1")

    def test_no_followup_when_decision_stated(self):
        res = self.generate(("FINAL ANSWER: NO", "stop"))
        self.assertEqual(len(self.calls), 1)
        self.assertIsNone(res.followup_output)

    def test_one_followup_when_cut_off(self):
        res = self.generate(("Source 1 suggests", "length"), ("MAYBE", "stop"))
        self.assertEqual(len(self.calls), 2)
        self.assertIn("Source 1 suggests", self.calls[1][0])
        saved = res.to_dict()
        self.assertEqual((saved["finish_reason"], saved["followup_output"]), ("length", "MAYBE"))

    def test_refuses_to_mix_settings(self):
        self.gen.check_resumable([{"settings_id": self.gen.settings_id}], "f")
        with self.assertRaises(ValueError):
            self.gen.check_resumable([{"raw_output": "old answer"}], "f")


if __name__ == "__main__":
    unittest.main()
