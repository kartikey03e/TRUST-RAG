"""
Pilot the generation settings on a fixed sample of TRAINING questions.

Writes only to results/pilot/. Uses training questions so that prompts are never
tuned on validation or test data.

    python scripts/pilot_generation.py --model qwen
    python scripts/pilot_generation.py --model medgemma --batch 2

Each batch is a different set of questions. Use a new batch after changing the
prompt, so the change is not judged on the questions that prompted it.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_default_config, resolve_path, set_seed
from src.decision_extractor import DecisionExtractor, summarize_decisions
from src.generator import BiomedicalGenerator
from src.retriever import EvidenceBlock
from src.utils import load_jsonl, save_json

MIN_STATED = 0.95
MAX_CUT_OFF = 0.02


def pick_questions(records: list[dict], n: int, batch: int, seed: int) -> list[dict]:
    """Return the given batch of n questions; batches never overlap."""
    rng = random.Random(seed)
    remaining = records
    for _ in range(batch):
        sample = rng.sample(remaining, n)
        used = {r["pmid"] for r in sample}
        remaining = [r for r in remaining if r["pmid"] not in used]
    return sample


def run_pilot(model_key: str, n: int, batch: int = 1) -> dict:
    config = get_default_config()
    set_seed(config["seed"])
    results_dir = resolve_path(config["results"]["base_dir"])
    records = load_jsonl(resolve_path(config["data"]["processed_dir"]) / "train.jsonl")
    sample = pick_questions(records, n, batch, config["seed"])

    evidence = {
        r["question_pmid"]: [
            EvidenceBlock(pmid=p, text=t, score=s, n_chunks=c)
            for p, t, s, c in zip(
                r["evidence_pmids"], r["evidence_texts"], r["evidence_scores"], r["n_chunks"]
            )
        ]
        for r in load_jsonl(results_dir / "retrieval" / "train_retrieval.jsonl")
    }

    out_dir = results_dir / "pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{model_key}_train{n}" + (f"_batch{batch}" if batch > 1 else "")
    out_path = out_dir / f"{name}_outputs.jsonl"
    generator = BiomedicalGenerator.from_config(config, model_key=model_key)
    generator.generate_batch(sample, evidence, output_path=out_path)
    generator.unload_model()

    outputs = load_jsonl(out_path)
    decisions = DecisionExtractor().extract_batch(outputs)
    gold = {str(r["pmid"]): r["final_decision"].lower() for r in sample}
    correct = [d["decision"] == gold[g["question_pmid"]] for g, d in zip(outputs, decisions)]

    summary = summarize_decisions(outputs, decisions)
    summary["accuracy"] = round(sum(correct) / len(correct), 4)
    summary["mean_seconds"] = round(sum(g["generation_time"] for g in outputs) / len(outputs), 1)
    summary["settings_id"] = generator.settings_id
    summary["passed"] = (
        summary["stated"] / len(outputs) >= MIN_STATED
        and summary["hit_token_limit"] / len(outputs) < MAX_CUT_OFF
    )
    save_json(summary, out_dir / f"{name}_summary.json")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--model", required=True, choices=["qwen", "medgemma"])
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    print(run_pilot(args.model, args.n, args.batch))
