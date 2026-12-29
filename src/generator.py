"""
TRUST-RAG V2 — LLM Generator
==============================
Unified generation interface for Qwen 2.5 7B and MedGemma 4B IT.
Handles model loading (with quantization), prompt formatting, and
batch inference with checkpoint/resume support.

Supports three backends:
  - "hf"     : HuggingFace transformers (original, for CUDA / Colab)
  - "ollama" : Ollama HTTP API (for local Qwen via Ollama)
  - "mlx"    : Apple MLX (for local MedGemma via mlx-vlm)

Backend is auto-detected based on platform and config.

Usage
-----
    from src.generator import BiomedicalGenerator
    gen = BiomedicalGenerator.from_config(config, model_key="medgemma")
    output = gen.generate(question="...", evidence_blocks=[...])
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import get_default_config, resolve_path
from src.decision_extractor import parse_decision
from src.retriever import EvidenceBlock
from src.utils import (
    append_jsonl,
    clear_gpu_memory,
    get_logger,
    load_jsonl,
    print_gpu_memory,
    timer,
)

logger = get_logger(__name__)


@dataclass
class GenerationResult:
    """Result from a single generation call."""

    question: str
    question_pmid: str
    evidence_pmids: list[str]
    evidence_texts: list[str]
    retrieval_scores: list[float]
    raw_output: str
    model_name: str
    generation_time: float = 0.0
    finish_reason: str = ""  # "stop" = finished; "length" = hit the token limit
    followup_output: str | None = None  # decision-only reply, if one was needed
    settings_id: str = ""  # fingerprint of the prompt and generation settings

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "question_pmid": self.question_pmid,
            "evidence_pmids": self.evidence_pmids,
            "evidence_texts": self.evidence_texts,
            "retrieval_scores": [round(s, 6) for s in self.retrieval_scores],
            "raw_output": self.raw_output,
            "model_name": self.model_name,
            "generation_time": round(self.generation_time, 3),
            "finish_reason": self.finish_reason,
            "followup_output": self.followup_output,
            "settings_id": self.settings_id,
        }


class BiomedicalGenerator:
    """Unified LLM generator for biomedical question answering."""

    def __init__(
        self,
        model_name: str,
        prompt_template: str,
        max_new_tokens: int = 768,
        temperature: float = 0.1,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        do_sample: bool = True,
        quantization: str | None = None,
        dtype: str = "float16",
        device: str = "cuda",
        backend: str = "hf",
        local_name: str | None = None,
        followup_template: str | None = None,
        followup_max_tokens: int = 16,
        context_window: int = 4096,
        seed: int = 42,
    ):
        self.model_name = model_name
        self.prompt_template = prompt_template
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.do_sample = do_sample
        self.quantization = quantization
        self.dtype = dtype
        self.device = device
        self.backend = backend
        self.local_name = local_name
        self.followup_template = followup_template
        self.followup_max_tokens = followup_max_tokens
        self.context_window = context_window
        self.seed = seed

        self._model = None
        self._tokenizer = None
        # MLX-specific
        self._mlx_model = None
        self._mlx_processor = None

    @classmethod
    def from_config(
        cls,
        config: dict | None = None,
        model_key: str = "medgemma",
    ) -> "BiomedicalGenerator":
        """Construct a generator from config for a specific model."""
        if config is None:
            config = get_default_config()

        gen_cfg = config["generation"]
        model_cfg = gen_cfg["models"][model_key]

        from src.config import get_device

        device = get_device()

        # Determine backend: on CUDA use HuggingFace, otherwise use local backend
        if device == "cuda":
            backend = "hf"
        else:
            backend = model_cfg.get("local_backend", "hf")

        local_name = model_cfg.get("local_name")

        return cls(
            model_name=model_cfg["name"],
            prompt_template=gen_cfg["prompt_template"],
            max_new_tokens=model_cfg["max_new_tokens"],
            temperature=model_cfg["temperature"],
            top_p=model_cfg["top_p"],
            repetition_penalty=model_cfg["repetition_penalty"],
            do_sample=model_cfg["do_sample"],
            quantization=model_cfg.get("quantization"),
            dtype=model_cfg.get("dtype", "float16"),
            device=device,
            backend=backend,
            local_name=local_name,
            followup_template=gen_cfg.get("followup_template"),
            followup_max_tokens=gen_cfg.get("followup_max_tokens", 16),
            context_window=gen_cfg.get("context_window", 4096),
            seed=config.get("seed", 42),
        )

    @property
    def active_model_name(self) -> str:
        """The model that actually runs, which differs between backends."""
        if self.backend == "hf":
            return self.model_name
        return self.local_name or self.model_name

    @property
    def settings_id(self) -> str:
        """Fingerprint of everything that shapes an answer.

        Saved with each answer so a resumed run cannot silently mix answers
        produced under different prompts or limits.
        """
        settings = [
            self.backend, self.active_model_name, self.quantization, self.dtype,
            self.prompt_template, self.followup_template, self.max_new_tokens,
            self.followup_max_tokens, self.context_window, self.temperature,
            self.top_p, self.repetition_penalty, self.do_sample, self.seed,
        ]
        return hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:12]

    # ── Model loading ────────────────────────────────────────────────────

    def load_model(self) -> None:
        """Load the model using the appropriate backend."""
        if self.backend == "ollama":
            self._load_model_ollama()
        elif self.backend == "mlx":
            self._load_model_mlx()
        else:
            self._load_model_hf()

    def _load_model_hf(self) -> None:
        """Load the model and tokenizer via HuggingFace transformers (original)."""
        if self._model is not None:
            logger.info("Model already loaded")
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info(f"Loading model: {self.model_name}")
        print_gpu_memory("before model load")

        import os
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

        # Tokenizer kwargs
        tok_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if token:
            tok_kwargs["token"] = token

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                **tok_kwargs,
            )
        except Exception as e:
            if "gated" in str(e).lower() or "401" in str(e) or "restricted" in str(e).lower():
                logger.error(
                    f"Model '{self.model_name}' is a gated Hugging Face repository. "
                    f"Please set your HF_TOKEN (e.g., `os.environ['HF_TOKEN'] = 'your_token'`) "
                    f"or run `huggingface_hub.login()` in Colab."
                )
            raise e

        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        # Model kwargs
        model_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if token:
            model_kwargs["token"] = token

        if self.quantization == "4bit":
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            model_kwargs["device_map"] = "auto"
        else:
            dtype_map = {
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "float32": torch.float32,
            }
            model_kwargs["torch_dtype"] = dtype_map.get(self.dtype, torch.float16)
            model_kwargs["device_map"] = "auto"

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name, **model_kwargs
        )

        print_gpu_memory("after model load")
        logger.info(f"Model loaded: {self.model_name}")

    def _load_model_ollama(self) -> None:
        """Verify Ollama is running and the model is available."""
        import json
        import urllib.request

        ollama_model = self.local_name or self.model_name
        logger.info(f"Connecting to Ollama for model: {ollama_model}")

        try:
            req = urllib.request.Request("http://localhost:11434/api/tags")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode())
            available = [m["name"] for m in data.get("models", [])]
            if ollama_model not in available:
                logger.warning(
                    f"Model '{ollama_model}' not found in Ollama. "
                    f"Available: {available}. Attempting to pull..."
                )
                # Try to use it anyway — Ollama may pull on first request
            else:
                logger.info(f"Ollama model verified: {ollama_model}")
        except Exception as e:
            raise ConnectionError(
                f"Cannot connect to Ollama at localhost:11434. "
                f"Please start Ollama first: https://ollama.ai. Error: {e}"
            ) from e

        # Mark as loaded (Ollama manages its own model memory)
        self._model = "ollama"

    def _load_model_mlx(self) -> None:
        """Load the model via Apple MLX (mlx-vlm)."""
        if self._mlx_model is not None:
            logger.info("MLX model already loaded")
            return

        import mlx_vlm

        mlx_model_name = self.local_name or self.model_name
        logger.info(f"Loading MLX model: {mlx_model_name}")

        self._mlx_model, self._mlx_processor = mlx_vlm.load(mlx_model_name)

        logger.info(f"MLX model loaded: {mlx_model_name}")

    def unload_model(self) -> None:
        """Free model from memory."""
        if self._model is not None and self._model != "ollama":
            del self._model
            self._model = None
        elif self._model == "ollama":
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        if self._mlx_model is not None:
            del self._mlx_model
            self._mlx_model = None
        if self._mlx_processor is not None:
            del self._mlx_processor
            self._mlx_processor = None
        clear_gpu_memory()
        logger.info(f"Model unloaded: {self.model_name}")

    # ── Prompt formatting ────────────────────────────────────────────────

    def format_prompt(
        self,
        question: str,
        evidence_blocks: list[EvidenceBlock],
    ) -> str:
        """Format the prompt with question and evidence."""
        return self.prompt_template.format(
            question=question,
            evidence=self._format_evidence(evidence_blocks),
        )

    @staticmethod
    def _format_evidence(evidence_blocks: list[EvidenceBlock]) -> str:
        evidence_parts = []
        for i, block in enumerate(evidence_blocks, 1):
            evidence_parts.append(f"[Source {i} — PMID {block.pmid}]\n{block.text}")

        return "\n\n".join(evidence_parts)

    # ── Generation ───────────────────────────────────────────────────────

    def generate(
        self,
        question: str,
        evidence_blocks: list[EvidenceBlock],
        question_pmid: str = "",
    ) -> GenerationResult:
        """Generate an answer for a single question.

        Parameters
        ----------
        question : str
            The biomedical question.
        evidence_blocks : list[EvidenceBlock]
            Retrieved evidence blocks.
        question_pmid : str
            Gold PMID for this question (for record-keeping only).

        Returns
        -------
        GenerationResult
        """
        start_time = time.perf_counter()
        raw_output, finish_reason = self._complete(
            self.format_prompt(question, evidence_blocks), self.max_new_tokens
        )

        # Ask the same model once for its decision rather than guessing it.
        followup_output = None
        if self.followup_template and parse_decision(raw_output) is None:
            followup_output, _ = self._complete(
                self.followup_template.format(
                    question=question,
                    evidence=self._format_evidence(evidence_blocks),
                    reasoning=raw_output,
                ),
                self.followup_max_tokens,
            )

        return GenerationResult(
            question=question,
            question_pmid=question_pmid,
            evidence_pmids=[b.pmid for b in evidence_blocks],
            evidence_texts=[b.text for b in evidence_blocks],
            retrieval_scores=[b.score for b in evidence_blocks],
            raw_output=raw_output,
            model_name=self.active_model_name,
            generation_time=time.perf_counter() - start_time,
            finish_reason=finish_reason,
            followup_output=followup_output,
            settings_id=self.settings_id,
        )

    def _complete(self, prompt: str, max_tokens: int) -> tuple[str, str]:
        """Run one prompt. Returns (text, "stop" or "length")."""
        if self.backend == "ollama":
            return self._complete_ollama(prompt, max_tokens)
        if self.backend == "mlx":
            return self._complete_mlx(prompt, max_tokens)
        return self._complete_hf(prompt, max_tokens)

    def _complete_hf(self, prompt: str, max_tokens: int) -> tuple[str, str]:
        """HuggingFace transformers (CUDA)."""
        import torch

        if self._model is None:
            self.load_model()

        # The chat template already adds the special tokens.
        text = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        ).to(self._model.device)
        n_prompt = inputs["input_ids"].shape[1]
        if n_prompt + max_tokens > self.context_window:
            logger.warning(
                f"Prompt ({n_prompt} tokens) plus answer limit ({max_tokens}) "
                f"exceeds context_window ({self.context_window})"
            )

        torch.manual_seed(self.seed)
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                repetition_penalty=self.repetition_penalty,
                do_sample=self.do_sample,
                pad_token_id=self._tokenizer.pad_token_id,
            )

        # Decode only the generated part, not the prompt
        generated_ids = outputs[0][n_prompt:]
        eos = self._model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        finished = len(generated_ids) > 0 and int(generated_ids[-1]) in eos_ids
        output = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        return output.strip(), "stop" if finished else "length"

    def _complete_ollama(self, prompt: str, max_tokens: int) -> tuple[str, str]:
        """Ollama HTTP API (local Qwen). Ollama applies the chat template."""
        import urllib.request

        if self._model is None:
            self.load_model()

        payload = json.dumps({
            "model": self.active_model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "num_ctx": self.context_window,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "repeat_penalty": self.repetition_penalty,
                "seed": self.seed,
            },
        }).encode("utf-8")

        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            result = json.loads(resp.read().decode())

        return result.get("response", "").strip(), result.get("done_reason", "")

    def _complete_mlx(self, prompt: str, max_tokens: int) -> tuple[str, str]:
        """Apple MLX (local MedGemma)."""
        import mlx.core as mx
        import mlx_vlm
        from mlx_vlm.prompt_utils import apply_chat_template

        if self._mlx_model is None:
            self.load_model()

        formatted = apply_chat_template(
            self._mlx_processor, self._mlx_model.config, prompt
        )
        mx.random.seed(self.seed)
        result = mlx_vlm.generate(
            self._mlx_model,
            self._mlx_processor,
            prompt=formatted,
            max_tokens=max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
            repetition_context_size=64,  # same window Ollama uses by default
            verbose=False,
        )
        return result.text.strip(), result.finish_reason or ""

    def check_resumable(self, cached: list[dict], path: str | Path) -> None:
        """Refuse to extend a file of answers made with different settings."""
        stale = sum(r.get("settings_id") != self.settings_id for r in cached)
        if stale:
            raise ValueError(
                f"{path} has {stale} answers generated with different settings. "
                f"Move that file elsewhere before generating, or skip generation "
                f"to keep using it."
            )

    def generate_batch(
        self,
        records: list[dict],
        evidence_map: dict[str, list[EvidenceBlock]],
        output_path: str | Path | None = None,
        resume: bool = True,
    ) -> list[GenerationResult]:
        """Generate answers for a batch of records with checkpoint/resume.

        Parameters
        ----------
        records : list[dict]
            Dataset records with 'question' and 'pmid'.
        evidence_map : dict
            Mapping from PMID → list of EvidenceBlock.
        output_path : str | Path | None
            If provided, each result is appended to this JSONL file.
        resume : bool
            If True and output_path exists, skip already-processed questions.

        Returns
        -------
        list[GenerationResult]
        """
        # Load existing results for resume
        completed_pmids = set()
        if resume and output_path and Path(output_path).exists():
            existing = load_jsonl(output_path)
            self.check_resumable(existing, output_path)
            completed_pmids = {r["question_pmid"] for r in existing}
            logger.info(f"Resuming: {len(completed_pmids)} questions already completed")

        results = []
        for i, rec in enumerate(records):
            pmid = str(rec["pmid"])

            if pmid in completed_pmids:
                continue

            question = rec["question"]
            evidence = evidence_map.get(pmid, [])

            if not evidence:
                logger.warning(f"No evidence for PMID {pmid}, skipping")
                continue

            result = self.generate(
                question=question,
                evidence_blocks=evidence,
                question_pmid=pmid,
            )
            results.append(result)

            # Save incrementally
            if output_path:
                append_jsonl(result.to_dict(), output_path)

            if (i + 1) % 10 == 0:
                logger.info(
                    f"Generated {i + 1}/{len(records)} | "
                    f"Last: {result.generation_time:.1f}s"
                )

        logger.info(f"Generation complete: {len(results)} new results")
        return results
