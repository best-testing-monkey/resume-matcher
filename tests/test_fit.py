"""Tests for the pre-load length check (no model needed)."""
import pytest

import job_matcher as jm


class WordTokenizer:
    """One token per whitespace-separated word."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}

    def decode(self, ids):
        return " ".join("w" for _ in ids)


def words(n):
    return " ".join(["w"] * n)


def test_short_pair_unchanged():
    jobs, cut = jm._fit_pairs({"r": words(100)}, {"j": words(200)}, WordTokenizer(), 1000)
    assert jobs == {"j": words(200)} and cut == set()


def test_long_job_is_cut_at_a_paragraph():
    job = "\n\n".join(words(300) for _ in range(5))
    jobs, cut = jm._fit_pairs({"r": words(100)}, {"j": job}, WordTokenizer(), 1000)
    assert cut == {"j"}
    assert jobs["j"].count("\n\n") == 2
    assert len(jobs["j"].split()) <= 900


def test_one_huge_paragraph_is_cut_by_tokens():
    jobs, cut = jm._fit_pairs({"r": words(100)}, {"j": words(5000)}, WordTokenizer(), 1000)
    assert cut == {"j"} and len(jobs["j"].split()) == 900


def test_resume_too_long_fails():
    with pytest.raises(ValueError, match="Shorten the resume"):
        jm._fit_pairs({"r": words(900)}, {"j": words(10)}, WordTokenizer(), 1000)
