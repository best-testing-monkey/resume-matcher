# job_matcher.py
"""Job-resume matching via SemIf-style logit reading on Qwen3.

Prompts are built with the tokenizer's chat template and a system prompt.
Scoring compares the full option phrases (mean log-probability per option,
softmaxed), not just their first tokens.

On CUDA GPUs the default model is Qwen3-4B-Instruct-2507 (bnb 4-bit).
On CPU-only machines it falls back to Qwen3-1.7B in bfloat16.

Library usage:
    from job_matcher import Matcher
    m = Matcher()
    result = m.score(resume_text, job_text)

CLI usage:
    python job_matcher.py --resume cv.md --jobs "jobs/*.md"
    python job_matcher.py --resumes "pool/*.md" --jobs "jobs/**/*.txt" --out results.jsonl
    python job_matcher.py --resumes "pool/*.md" --jobs "jobs/*.md" --min-strong 0.5
    python job_matcher.py --resumes "pool/*.md" --jobs "jobs/*.md" --mode rank

Modes: classify (default, 3-way full-phrase read), criteria (per-criterion
yes/no), category (constrained yes/no/maybe verdict with confidence),
embed (bi-encoder cosine similarity, cached per file section in SQLite),
rank (small cross-encoder yes/no read; a cheap requirements check).
"""

import argparse
import copy
import glob
import json
import os
import re
import sqlite3
import sys
import time
from array import array
from importlib.util import find_spec
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TorchAoConfig,
)

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
CPU_MODEL_ID = "Qwen/Qwen3-1.7B"
EMBED_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
RERANK_MODEL_ID = "Qwen/Qwen3-Reranker-0.6B"
RERANK_SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".'
)
RERANK_INSTRUCTION = (
    "You are a strict technical recruiter. Answer yes only if the resume shows "
    "evidence for every must-have requirement, skill and seniority level in the "
    "job posting"
)
MIN_RESUME_WORDS = 220  # about 500 tokens on the sample CVs
MAX_PAIR_TOKENS = 7500  # resume + job; the llama.cpp context is 8192, the rest is instructions
MIN_JOB_TOKENS = 500  # a job cut shorter than this is not worth scoring
JOB_QUERY = (
    "Instruct: Given a scraped web page, retrieve the passages that describe the "
    "job itself: duties, requirements, skills, experience, contract terms\n"
    "Query: job description"
)
SECTION_CHARS = 8000  # embed documents longer than this in paragraph-packed spans
OPTIONS = ["strong match", "possible match", "no match"]
SYSTEM_PROMPT = (
    "You are a strict technical recruiter. Judge how well the candidate "
    "matches the job based only on evidence in the resume. Answer with "
    "exactly one of: strong match, possible match, no match."
)
CRITERIA = [
    "the candidate's role and experience fit the job's role",
    "the candidate has the job's must-have skills and tools",
    "the candidate's seniority matches the job's level",
    "the candidate meets practical requirements (language, location, hours)",
]
CATEGORIES = ["yes", "no", "maybe"]
CATEGORY_SYSTEM_PROMPT = (
    "You are a strict technical recruiter. Judge how well the candidate "
    "matches the job based only on evidence in the resume. Answer with "
    "exactly one word: yes, no, or maybe."
)
CATEGORY_QUESTION = "Does this candidate match this job? Answer yes, no, or maybe."


def _path(value):
    """Path for a local file, or the database equivalent for db:// references."""
    if str(value).startswith("db://"):
        import jobstore

        return jobstore.path(str(value))
    return Path(value)


def _is_remote() -> bool:
    return bool(os.environ.get("JOBHUNTER_DATABASE_URL"))


def _default_model_id() -> str:
    return MODEL_ID if torch.cuda.is_available() else CPU_MODEL_ID


def _shared_prefix(sequences: list[list[int]]) -> int:
    """Number of leading tokens all sequences share, leaving each at least one."""
    limit = min(len(s) for s in sequences) - 1
    n = 0
    while n < limit and all(s[n] == sequences[0][n] for s in sequences):
        n += 1
    return n


class _BaseMatcher:
    """Shared prompt building and scoring. Subclasses provide _option_logprobs."""

    options: list[str]

    def _build_prompt(
        self,
        resume: str,
        job: str,
        question: str | None = None,
        system: str | None = None,
    ) -> str:
        q = question or "How well does this candidate match this job?"
        messages = [
            {"role": "system", "content": system or SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Job description:\n{job}\n\n"
                    f"Candidate resume:\n{resume}\n\n"
                    f"{q}"
                ),
            },
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def score(self, resume: str, job: str) -> dict[str, float]:
        """Score one (resume, job) pair. Returns {option: probability}."""
        prompt = self._build_prompt(resume, job)
        logps = torch.tensor(self._option_logprobs([prompt], self.options)[0])
        probs = torch.softmax(logps, dim=0)
        return dict(zip(self.options, probs.tolist()))

    def score_category(self, resume: str, job: str) -> dict[str, float]:
        """Constrained single-category read: yes / no / maybe.

        Single-token labels avoid the mean-logprob inflation that multi-token
        labels (e.g. 'mismatch') get from their highly predictable tails.
        The category with the highest probability is the verdict; its
        probability is the confidence factor.
        """
        prompt = self._build_prompt(
            resume, job, question=CATEGORY_QUESTION, system=CATEGORY_SYSTEM_PROMPT
        )
        logps = torch.tensor(self._option_logprobs([prompt], CATEGORIES)[0])
        probs = torch.softmax(logps, dim=0)
        return dict(zip(CATEGORIES, probs.tolist()))

    def score_criteria(self, resume: str, job: str) -> dict:
        """Score each hard-requirement criterion yes/no, combine into a verdict.

        P(strong) is the joint probability that all criteria hold (treated as
        independent), P(no match) that all fail; the remainder is possible.
        Returns {"criteria": {criterion: P(yes)}, "probs": {option: probability}}.
        """
        per_criterion: dict[str, float] = {}
        p_all_yes = 1.0
        p_all_no = 1.0
        prompts = [
            self._build_prompt(
                resume, job, f"Is it true that {c}? Answer yes or no."
            )
            for c in CRITERIA
        ]
        for criterion, logps in zip(
            CRITERIA, self._option_logprobs(prompts, ["yes", "no"])
        ):
            p_yes, p_no = torch.softmax(torch.tensor(logps), dim=0).tolist()
            per_criterion[criterion] = p_yes
            p_all_yes *= p_yes
            p_all_no *= p_no
        probs = {
            "strong match": p_all_yes,
            "possible match": max(0.0, 1.0 - p_all_yes - p_all_no),
            "no match": p_all_no,
        }
        return {"criteria": per_criterion, "probs": probs}

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """Score multiple pairs. Model stays loaded throughout."""
        return [self.score(r, j) for r, j in pairs]


class Matcher(_BaseMatcher):
    """HuggingFace/transformers backend (CUDA 4-bit bnb, CPU bf16/int8)."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        options: list[str] = OPTIONS,
        int8: bool = False,
    ):
        self.options = options

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_config,
                device_map="auto",
            )
        else:
            kwargs = {"dtype": torch.bfloat16, "device_map": "cpu"}
            if int8:
                if find_spec("torchao"):
                    from torchao.quantization import Int8WeightOnlyConfig

                    kwargs["quantization_config"] = TorchAoConfig(
                        Int8WeightOnlyConfig()
                    )
                else:
                    print(
                        "warning: --int8 given but torchao not installed; "
                        "loading unquantized bf16",
                        file=sys.stderr,
                    )
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self.model.eval()

    @torch.no_grad()
    def _option_logprobs(
        self, prompts: list[str], options: list[str]
    ) -> list[list[float]]:
        """Mean log-probability of each option phrase after each prompt.

        The tokens all prompts share are read once and reused.
        """
        ids = [
            self.tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts
        ]
        option_ids = [
            self.tokenizer.encode(o, add_special_tokens=False) for o in options
        ]
        n = _shared_prefix(ids)
        device = self.model.device
        shared = self.model(
            torch.tensor([ids[0][:n]], device=device),
            use_cache=True,
            logits_to_keep=1,
        ).past_key_values
        results = []
        for prompt_ids in ids:
            rest = prompt_ids[n:]
            seen: dict[tuple[int, ...], torch.Tensor] = {}
            scores = []
            for option in option_ids:
                tail = tuple(rest + option[:-1])
                if tail not in seen:
                    logits = self.model(
                        torch.tensor([tail], device=device),
                        past_key_values=copy.deepcopy(shared),
                    ).logits[0]
                    seen[tail] = torch.log_softmax(logits[len(rest) - 1 :], dim=-1)
                token_logps = seen[tail][range(len(option)), option]
                scores.append(token_logps.mean().item())
            results.append(scores)
        return results

    def __del__(self):
        if hasattr(self, "model"):
            del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class LlamaMatcher(_BaseMatcher):
    """llama.cpp backend for GGUF models; fast on CPU, any quant level.

    The HF tokenizer is only used for chat-template formatting and option
    tokenization; all inference runs through llama.cpp.
    """

    def __init__(
        self,
        model_path: str,
        options: list[str] = OPTIONS,
        tokenizer_id: str = MODEL_ID,
        n_ctx: int = 8192,
        n_gpu_layers: int = 0,
    ):
        import llama_cpp
        from llama_cpp import Llama

        self.options = options
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            logits_all=True,
            n_threads=os.cpu_count() or 4,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )
        model = self.llm._model.model
        self.can_rewind = not (
            llama_cpp.llama_model_is_recurrent(model)
            or llama_cpp.llama_model_is_hybrid(model)
        )

    def _option_logprobs(
        self, prompts: list[str], options: list[str]
    ) -> list[list[float]]:
        """Mean log-probability of each option phrase after each prompt.

        The tokens all prompts share are read once and reused, except on
        recurrent and hybrid models, which cannot be rewound.
        """
        import numpy as np

        tokens = [
            self.llm.tokenize(p.encode("utf-8"), add_bos=True, special=True)
            for p in prompts
        ]
        option_tokens = [
            self.llm.tokenize(o.encode("utf-8"), add_bos=False) for o in options
        ]
        n = _shared_prefix(tokens) if self.can_rewind else 0
        self.llm.reset()
        if n:
            self.llm.eval(tokens[0][:n])
        results = []
        for prompt_tokens in tokens:
            rest = prompt_tokens[n:]
            seen: dict[tuple[int, ...], np.ndarray] = {}
            scores = []
            for option in option_tokens:
                tail = tuple(rest + option[:-1])
                if tail not in seen:
                    self.llm.n_tokens = n
                    self.llm.eval(tail)
                    seen[tail] = np.array(
                        self.llm.scores[n + len(rest) - 1 : n + len(tail)],
                        dtype=np.float64,
                    )
                logps = [
                    row[t] - row.max() - np.log(np.exp(row - row.max()).sum())
                    for row, t in zip(seen[tail], option)
                ]
                scores.append(sum(logps) / len(logps))
            results.append(scores)
        return results


class EmbeddingCache:
    """SQLite cache of section embeddings.

    Keyed by (path, start, end, mtime, model): file name + last-modified
    time capture which content it is, start/end mark the character span of
    the section within the file, and model because vectors are only
    comparable within one embedding model. Rows for older mtimes of the same
    path are pruned on write.
    """

    def __init__(self, db_path: str):
        self.db = sqlite3.connect(db_path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS sections ("
            "path TEXT, start INT, end INT, mtime INT, model TEXT, vector BLOB, "
            "PRIMARY KEY (path, start, end, mtime, model))"
        )

    def get(
        self, path: str, start: int, end: int, mtime: int, model: str
    ) -> list[float] | None:
        row = self.db.execute(
            "SELECT vector FROM sections WHERE path=? AND start=? AND end=? "
            "AND mtime=? AND model=?",
            (path, start, end, mtime, model),
        ).fetchone()
        if row is None:
            return None
        vec = array("f")
        vec.frombytes(row[0])
        return list(vec)

    def put(
        self,
        path: str,
        start: int,
        end: int,
        mtime: int,
        model: str,
        vector: list[float],
    ) -> None:
        self.db.execute(
            "DELETE FROM sections WHERE path=? AND model=? AND mtime<>?",
            (path, model, mtime),
        )
        self.db.execute(
            "INSERT OR REPLACE INTO sections VALUES (?,?,?,?,?,?)",
            (path, start, end, mtime, model, array("f", vector).tobytes()),
        )
        self.db.commit()


def _sections(text: str, max_chars: int = SECTION_CHARS) -> list[tuple[int, int]]:
    """Character spans to embed: one span for short documents, paragraph-
    packed spans for long ones. Character offsets (not tokens) keep cache
    keys stable across tokenizer changes."""
    if len(text) <= max_chars:
        return [(0, len(text))]
    spans = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            split = text.rfind("\n\n", start, end)
            if split > start:
                end = split
        spans.append((start, end))
        start = end
        while start < len(text) and text[start] == "\n":
            start += 1
    return spans


class Embedder:
    """Bi-encoder embeddings: one vector per document, cosine between them.

    Section vectors are cached in SQLite keyed by (path, start, end, mtime),
    so re-runs only embed what changed. Pooling follows the model family:
    last-token for Qwen3-Embedding, mean with a 'passage: ' prefix for E5.
    """

    def __init__(
        self, model_id: str = EMBED_MODEL_ID, cache_path: str = "embeddings.sqlite"
    ):
        from transformers import AutoModel

        self.model_id = model_id
        self.is_e5 = "e5" in model_id.lower()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
        )
        self.model.eval()
        if _is_remote() and cache_path != ":memory:":
            from remote_store import RemoteEmbeddingCache

            self.cache = RemoteEmbeddingCache()
        else:
            self.cache = EmbeddingCache(cache_path)

    @torch.no_grad()
    def _embed_text(self, text: str) -> torch.Tensor:
        """Normalized embedding vector for one text span."""
        ids = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=8192
        ).to(self.model.device)
        hidden = self.model(**ids).last_hidden_state[0]
        vec = hidden.mean(0) if self.is_e5 else hidden[-1]
        return torch.nn.functional.normalize(vec.float(), dim=0)

    def embed_document(self, path: Path) -> torch.Tensor:
        """Mean of the document's (cached) section vectors, renormalized."""
        mtime = path.stat().st_mtime_ns
        text = path.read_text(encoding="utf-8")
        vecs = []
        for start, end in _sections(text):
            cached = self.cache.get(str(path), start, end, mtime, self.model_id)
            if cached is None:
                span = text[start:end]
                if self.is_e5:
                    span = "passage: " + span
                vec = self._embed_text(span)
                self.cache.put(
                    str(path), start, end, mtime, self.model_id, vec.tolist()
                )
            else:
                vec = torch.tensor(cached, device=self.model.device)
            vecs.append(vec)
        return torch.nn.functional.normalize(torch.stack(vecs).mean(0), dim=0)

    def similarity(self, resume_path: Path, job_path: Path) -> float:
        """Cosine similarity between two documents' embedding vectors."""
        return float(self.embed_document(resume_path) @ self.embed_document(job_path))


class Reranker:
    """Cross-encoder yes/no read with Qwen3-Reranker: one forward pass per pair.

    The prompt layout is the one the reranker was trained on, so it is built
    by hand instead of with the chat template.
    """

    def __init__(self, model_id: str = RERANK_MODEL_ID):
        cuda = torch.cuda.is_available()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16 if cuda else torch.float32,
            device_map="cuda" if cuda else "cpu",
        )
        self.model.eval()
        self.yes_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.no_id = self.tokenizer.convert_tokens_to_ids("no")

    @torch.no_grad()
    def score(self, resume: str, job: str) -> float:
        """P(yes) that the resume meets the job's requirements."""
        prompt = (
            f"<|im_start|>system\n{RERANK_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n<Instruct>: {RERANK_INSTRUCTION}\n"
            f"<Query>: {job}\n<Document>: {resume}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        ids = self.tokenizer(
            prompt, add_special_tokens=False, return_tensors="pt"
        ).to(self.model.device)
        logits = self.model(**ids, logits_to_keep=1).logits[0, -1]
        pair = logits[[self.yes_id, self.no_id]].float()
        return torch.softmax(pair, dim=0)[0].item()


def _fit_text(text: str, tokenizer, budget: int) -> str:
    """Cut text to at most budget tokens, at a paragraph boundary when possible."""
    kept: list[str] = []
    used = 0
    for paragraph in text.split("\n\n"):
        n = len(tokenizer(paragraph + "\n\n", add_special_tokens=False)["input_ids"])
        if used + n > budget:
            break
        kept.append(paragraph)
        used += n
    if kept:
        return "\n\n".join(kept)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][:budget]
    return tokenizer.decode(ids)


def _clean_paragraphs(text: str) -> list[str]:
    """Split a scraped job into paragraphs without link targets, images, repeats."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    paragraphs: list[str] = []
    seen: set[str] = set()
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        key = " ".join(paragraph.lower().split())
        if key in seen or not re.search(r"[^\W\d_]{2,}", paragraph):
            continue
        seen.add(key)
        paragraphs.append(paragraph)
    return paragraphs


def _shorten_job(text: str, tokenizer, budget: int, scorer=None) -> tuple[str, str]:
    """Shorten a job to at most budget tokens; returns the text and how.

    First drops link targets, images and repeated paragraphs. If that is not
    enough and a scorer is given (paragraphs -> how much each reads like the
    job itself), keeps the title paragraph and the best-scoring paragraphs, in
    their original order. Without a scorer the cleaned text is cut at a
    paragraph boundary.
    """
    count = lambda t: len(tokenizer(t, add_special_tokens=False)["input_ids"])
    paragraphs = _clean_paragraphs(text)
    cleaned = "\n\n".join(paragraphs)
    if count(cleaned) <= budget:
        return cleaned, "cleaned"
    if scorer is None or len(paragraphs) < 2:
        return _fit_text(cleaned, tokenizer, budget), "cut"
    sizes = [count(p + "\n\n") for p in paragraphs]
    scores = scorer(paragraphs)
    n = len(paragraphs)
    chosen: set[int] = set()
    used = 0
    if sizes[0] <= budget:
        chosen.add(0)
        used = sizes[0]
    order = sorted(
        range(1, n), key=lambda i: scores[i] - 0.05 * i / n, reverse=True
    )
    for i in order:
        if used + sizes[i] <= budget:
            chosen.add(i)
            used += sizes[i]
    if not chosen:
        return _fit_text(cleaned, tokenizer, budget), "cut"
    return "\n\n".join(paragraphs[i] for i in sorted(chosen)), "selected"


def _fit_pairs(
    resumes: dict[str, str],
    jobs: dict[str, str],
    tokenizer,
    max_tokens: int = MAX_PAIR_TOKENS,
    scorer=None,
) -> tuple[dict[str, str], set[str]]:
    """Check every resume + job pair fits the context before any model loads.

    Raises ValueError when a resume leaves too little room for a job. Jobs
    that are too long are shortened to fit (see _shorten_job); returns the
    jobs and the set of shortened ones.
    """
    count = lambda t: len(tokenizer(t, add_special_tokens=False)["input_ids"])
    longest = max((count(t), path) for path, t in resumes.items())
    budget = max_tokens - longest[0]
    if budget < MIN_JOB_TOKENS:
        raise ValueError(
            f"{longest[1]} has {longest[0]} tokens; at most "
            f"{max_tokens - MIN_JOB_TOKENS} fit alongside a job (limit {max_tokens} "
            "for resume + job). Shorten the resume."
        )
    fitted: dict[str, str] = {}
    cut: set[str] = set()
    for path, text in jobs.items():
        tokens = count(text)
        if tokens > budget:
            fitted[path], how = _shorten_job(text, tokenizer, budget, scorer)
            cut.add(path)
            print(
                f"warning: {path} has {tokens} tokens; shortened to {count(fitted[path])} "
                f"({how}) to fit {budget}. It probably contains content that is not "
                "part of the job (navigation, boilerplate), so check the scraper "
                "for this source",
                file=sys.stderr,
            )
        else:
            fitted[path] = text
    return fitted, cut


def _expand_patterns(patterns: list[str], source_file: str | None) -> list[Path]:
    """Expand glob patterns / manifest file into a concrete, deduplicated path list."""
    paths: list[Path] = []

    if source_file:
        with open(source_file) as f:
            patterns = [line.strip() for line in f if line.strip()]

    for pat in patterns:
        if pat.startswith("db://"):
            ref = _path(pat)
            matches = ref.parent.glob(ref.name)
        else:
            matches = [Path(m) for m in glob.glob(pat, recursive=True)]
        if not matches:
            print(f"warning: pattern matched nothing: {pat}", file=sys.stderr)
        paths.extend(matches)

    seen = set()
    unique = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def main():
    parser = argparse.ArgumentParser(
        description="Score resume-to-job matches. Model loads once, scores all pairs, exits."
    )
    parser.add_argument("--resume", help="Single resume file (markdown/text)")
    parser.add_argument("--resumes", nargs="+", help="Glob pattern(s) for resume files")
    parser.add_argument("--jobs", nargs="+", help="Glob pattern(s) for job files")
    parser.add_argument("--jobs-file", help="Text file with one glob pattern per line")
    parser.add_argument(
        "--progress",
        action="store_true",
        help="In embed mode, print 'embedded i/n' to stderr after each listing",
    )
    parser.add_argument("--out", help="Output JSONL file (default: stdout)")
    parser.add_argument(
        "--model",
        default=None,
        help=f"Override model ID (default: {MODEL_ID} on CUDA, {CPU_MODEL_ID} "
        "on CPU); a path to a .gguf file selects the llama.cpp backend",
    )
    parser.add_argument(
        "--mode",
        choices=["classify", "criteria", "category", "embed", "rank"],
        default="classify",
        help="Scoring mode: classify (3-way full-phrase read, default), "
        "criteria (per-criterion yes/no), category (constrained "
        "yes/no/maybe verdict with confidence), embed (bi-encoder cosine "
        "similarity, cached per section in SQLite), rank (small "
        "cross-encoder yes/no read)",
    )
    parser.add_argument(
        "--criteria",
        action="store_true",
        help="Alias for --mode criteria",
    )
    parser.add_argument(
        "--embed-model",
        default=EMBED_MODEL_ID,
        help=f"Embedding model for --mode embed (default: {EMBED_MODEL_ID})",
    )
    parser.add_argument(
        "--rank-model",
        default=RERANK_MODEL_ID,
        help=f"Reranker model for --mode rank (default: {RERANK_MODEL_ID})",
    )
    parser.add_argument(
        "--embed-cache",
        default=None,
        help="SQLite cache file for section embeddings "
        "(default: embeddings.sqlite; not used with a remote database)",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Read listings and cache embeddings in a remote database "
        "(postgresql://, libsql://; default: $JOBHUNTER_DATABASE_URL). "
        "--jobs then defaults to db://jobs/*.md",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="CPU only: load int8 weight-only via torchao instead of bf16",
    )
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=0,
        help="GGUF backend only: number of layers to offload to GPU via "
        "llama.cpp (0 = CPU-only, -1 = all layers); requires a CUDA-enabled "
        "llama-cpp-python build",
    )
    parser.add_argument(
        "--min-strong",
        type=float,
        default=0.2,
        help="Minimum P(strong match) to write a record (default: 0.2); "
        "in category mode, minimum confidence of the verdict; in embed and "
        "rank mode, minimum similarity / match score",
    )
    parser.add_argument(
        "--time-budget",
        type=float,
        default=None,
        help="Wall-clock seconds (from process start) after which scoring "
        "stops gracefully, leaving already-written records intact; "
        "ignored in embed mode",
    )
    args = parser.parse_args()
    start_time = time.monotonic()

    mode = "criteria" if args.criteria else args.mode

    if not args.resume and not args.resumes:
        parser.error("provide --resume or --resumes")
    if args.database_url:
        os.environ["JOBHUNTER_DATABASE_URL"] = args.database_url
    if _is_remote():
        if args.embed_cache:
            parser.error("--embed-cache cannot be used with a remote database")
        import remote_store

        remote_store.import_local(
            Path(__file__).parent, log=lambda m: print(m, file=sys.stderr)
        )  # first run only; a no-op afterwards
        if not args.jobs and not args.jobs_file:
            args.jobs = ["db://jobs/*.md"]
        if any(p.startswith("db://jobs") for p in args.jobs or []):
            remote_store.prefetch_listings()
    args.embed_cache = args.embed_cache or "embeddings.sqlite"

    if not args.jobs and not args.jobs_file:
        parser.error("provide --jobs or --jobs-file")

    if args.resume:
        resume_paths = [_path(args.resume)]
    else:
        resume_paths = _expand_patterns(args.resumes, None)

    job_paths = _expand_patterns(args.jobs or [], args.jobs_file)

    if not resume_paths:
        print("no resume files found", file=sys.stderr)
        sys.exit(1)
    if not job_paths:
        print("no job files found", file=sys.stderr)
        sys.exit(1)

    resumes = {str(p): p.read_text(encoding="utf-8") for p in resume_paths}
    for path, text in resumes.items():
        words = len(text.split())
        if words < MIN_RESUME_WORDS:
            print(
                f"warning: {path} has {words} words (under {MIN_RESUME_WORDS}, "
                "about 500 tokens); its scores are unreliable",
                file=sys.stderr,
            )

    jobs: dict[str, str] = {}
    cut: set[str] = set()
    if mode != "embed":
        jobs = {str(jp): jp.read_text(encoding="utf-8") for jp in job_paths}
        tokenizer = AutoTokenizer.from_pretrained(
            RERANK_MODEL_ID if mode == "rank" else MODEL_ID
        )
        embedder = None

        def jobness(paragraphs: list[str]) -> list[float]:
            nonlocal embedder
            if embedder is None:
                embedder = Embedder(args.embed_model, ":memory:")
                if not torch.cuda.is_available():
                    embedder.model = embedder.model.float()
            query = embedder._embed_text(JOB_QUERY)
            return [float(embedder._embed_text(p[:400]) @ query) for p in paragraphs]

        try:
            jobs, cut = _fit_pairs(resumes, jobs, tokenizer, scorer=jobness)
            embedder = None
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            sys.exit(1)

    out_f = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
    try:
        if mode == "embed":
            embedder = Embedder(args.embed_model, args.embed_cache)
            job_vecs = {}
            for i, jp in enumerate(job_paths, 1):
                job_vecs[str(jp)] = embedder.embed_document(jp)
                if args.progress:
                    print(f"embedded {i}/{len(job_paths)}", file=sys.stderr, flush=True)
            for resume_path in resumes:
                rvec = embedder.embed_document(_path(resume_path))
                for job_path, jvec in job_vecs.items():
                    sim = float(rvec @ jvec)
                    if sim < args.min_strong:
                        continue
                    record = {
                        "resume_file": resume_path,
                        "job_file": job_path,
                        "probs": {"similarity": sim},
                        "top": "similarity",
                    }
                    out_f.write(json.dumps(record) + "\n")
                    out_f.flush()
            return

        if mode == "rank":
            reranker = Reranker(args.rank_model)
            scored = 0
            for job_path, job_text in jobs.items():
                if args.time_budget and time.monotonic() - start_time > args.time_budget:
                    print(
                        f"time budget ({args.time_budget}s) reached, stopping early "
                        f"({scored} pairs scored)",
                        file=sys.stderr,
                    )
                    break
                for resume_path, resume_text in resumes.items():
                    p = reranker.score(resume_text, job_text)
                    scored += 1
                    if p < args.min_strong:
                        continue
                    record = {
                        "resume_file": resume_path,
                        "job_file": job_path,
                        "probs": {"match": p},
                        "top": "match",
                    }
                    if job_path in cut:
                        record["truncated"] = True
                    out_f.write(json.dumps(record) + "\n")
                    out_f.flush()
            return

        model_arg = args.model or _default_model_id()
        if model_arg.endswith(".gguf"):
            matcher = LlamaMatcher(model_arg, n_gpu_layers=args.gpu_layers)
        else:
            matcher = Matcher(model_id=model_arg, int8=args.int8)

        for job_path, job_text in jobs.items():
            if args.time_budget and time.monotonic() - start_time > args.time_budget:
                print(
                    f"time budget ({args.time_budget}s) reached, stopping early",
                    file=sys.stderr,
                )
                break
            for resume_path, resume_text in resumes.items():
                criteria = None
                if mode == "criteria":
                    result = matcher.score_criteria(resume_text, job_text)
                    probs = result["probs"]
                    criteria = result["criteria"]
                elif mode == "category":
                    probs = matcher.score_category(resume_text, job_text)
                else:
                    probs = matcher.score(resume_text, job_text)
                confidence = probs.get("strong match", max(probs.values()))
                if confidence < args.min_strong:
                    continue
                record = {
                    "resume_file": resume_path,
                    "job_file": job_path,
                    "probs": probs,
                    "top": max(probs, key=probs.get),
                }
                if job_path in cut:
                    record["truncated"] = True
                if criteria is not None:
                    record["criteria"] = criteria
                out_f.write(json.dumps(record) + "\n")
                out_f.flush()
    finally:
        if args.out:
            out_f.close()


if __name__ == "__main__":
    main()

