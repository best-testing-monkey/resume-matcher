"""Tests for the pre-load length check (no model needed)."""
import pytest

import job_matcher as jm


class WordTokenizer:
    """One token per whitespace-separated word."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}

    def decode(self, ids):
        return " ".join("word" for _ in ids)


def words(n, tag="word"):
    return " ".join([tag] * n)


def test_short_pair_unchanged():
    jobs, cut = jm._fit_pairs({"r": words(100)}, {"j": words(200)}, WordTokenizer(), 1000)
    assert jobs == {"j": words(200)} and cut == set()


def test_long_job_is_cut_at_a_paragraph():
    job = "\n\n".join(words(300, chr(97 + i) * 3) for i in range(5))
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


def test_clean_paragraphs_drops_links_images_and_repeats():
    text = "[Home](/x)\n\n![logo](a.png)\n\nWe need a tester. See https://x.y/z\n\n[Home](/x)\n\n123"
    assert jm._clean_paragraphs(text) == ["Home", "We need a tester. See"]


def test_shorten_job_cleans_first():
    text = "\n\n".join(["[a](/u) " + words(50)] * 5)
    out, how = jm._shorten_job(text, WordTokenizer(), 100)
    assert how == "cleaned" and len(out.split()) == 51


def test_shorten_job_selects_best_paragraphs_in_order():
    paras = [f"title {i}" if i == 0 else f"p{i} " + words(40, chr(97 + i) * 3) for i in range(6)]
    scores = [0.0, 0.1, 0.9, 0.2, 0.8, 0.3]
    out, how = jm._shorten_job("\n\n".join(paras), WordTokenizer(), 100, lambda ps: scores)
    assert how == "selected"
    assert out.split("\n\n") == [paras[0], paras[2], paras[4]]


def test_shorten_job_without_scorer_cuts():
    paras = [f"{i} " + words(40, chr(97 + i) * 3) for i in range(3)]
    out, how = jm._shorten_job("\n\n".join(paras), WordTokenizer(), 100)
    assert how == "cut" and out.count("\n\n") == 1
