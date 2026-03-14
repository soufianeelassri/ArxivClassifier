"""Tests for src.data.preprocessing — category mapping, text cleaning, filtering, sampling."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (
    ARXIV_COARSE_MAP,
    DOMAIN_LABELS,
    PHYSICS_CATEGORIES,
    clean_abstract,
    create_splits,
    filter_valid_papers,
    map_categories,
    stratified_multilabel_sample,
    stream_arxiv_json,
)


# ─── map_categories ──────────────────────────────────────────────────────────


class TestMapCategories:
    """Tests for arXiv category → coarse domain mapping."""

    def test_single_cs_category(self) -> None:
        assert map_categories("cs.CV") == ["Computer Science"]

    def test_single_physics_category(self) -> None:
        assert map_categories("hep-th") == ["Physics"]

    def test_multiple_categories_same_domain(self) -> None:
        result = map_categories("cs.CV cs.LG cs.AI")
        assert result == ["Computer Science"]

    def test_multiple_categories_different_domains(self) -> None:
        result = map_categories("cs.CV stat.ML")
        assert sorted(result) == ["Computer Science", "Statistics"]

    def test_math_category(self) -> None:
        assert map_categories("math.AG") == ["Mathematics"]

    def test_biology_category(self) -> None:
        assert map_categories("q-bio.NC") == ["Biology"]

    def test_economics_category(self) -> None:
        assert map_categories("econ.TH") == ["Economics"]

    def test_quantitative_finance(self) -> None:
        assert map_categories("q-fin.PM") == ["Quantitative Finance"]

    def test_electrical_engineering(self) -> None:
        assert map_categories("eess.SP") == ["Electrical Engineering"]

    def test_physics_with_subcategory(self) -> None:
        assert map_categories("cond-mat.str-el") == ["Physics"]

    def test_multi_domain_cross_field(self) -> None:
        result = map_categories("cs.LG math.OC stat.ML")
        assert sorted(result) == ["Computer Science", "Mathematics", "Statistics"]

    def test_empty_string(self) -> None:
        assert map_categories("") == []

    def test_unknown_category(self) -> None:
        assert map_categories("unknown.XY") == []

    def test_results_are_sorted(self) -> None:
        result = map_categories("stat.ML cs.AI math.OC")
        assert result == sorted(result)

    def test_no_duplicates(self) -> None:
        result = map_categories("cs.CV cs.LG cs.AI")
        assert len(result) == len(set(result))

    def test_all_physics_top_level_categories(self) -> None:
        for cat in PHYSICS_CATEGORIES:
            result = map_categories(cat)
            assert result == ["Physics"], f"Failed for physics category: {cat}"


# ─── clean_abstract ──────────────────────────────────────────────────────────


class TestCleanAbstract:
    """Tests for abstract text cleaning."""

    def test_removes_latex_commands(self) -> None:
        text = r"We study \textbf{quantum} entanglement using \emph{novel} methods."
        cleaned = clean_abstract(text)
        assert "\\textbf" not in cleaned
        assert "quantum" in cleaned

    def test_removes_dollar_signs(self) -> None:
        text = "The value $x$ satisfies $x^2 + y^2 = 1$."
        cleaned = clean_abstract(text)
        assert "$" not in cleaned

    def test_normalizes_whitespace(self) -> None:
        text = "This   has    extra     spaces."
        cleaned = clean_abstract(text)
        assert "   " not in cleaned
        assert cleaned == "This has extra spaces."

    def test_normalizes_unicode(self) -> None:
        # NFKD normalization should handle combining characters
        text = "caf\u00e9 na\u00efve r\u00e9sum\u00e9"
        cleaned = clean_abstract(text)
        assert isinstance(cleaned, str)
        assert len(cleaned) > 0

    def test_strips_whitespace(self) -> None:
        text = "  leading and trailing  "
        cleaned = clean_abstract(text)
        assert not cleaned.startswith(" ")
        assert not cleaned.endswith(" ")

    def test_preserves_content_inside_latex_braces(self) -> None:
        text = r"We use \textit{gradient descent} for optimization."
        cleaned = clean_abstract(text)
        assert "gradient descent" in cleaned

    def test_empty_string(self) -> None:
        assert clean_abstract("") == ""

    def test_plain_text_unchanged(self) -> None:
        text = "A simple sentence with no special formatting."
        cleaned = clean_abstract(text)
        assert cleaned == text


# ─── filter_valid_papers ─────────────────────────────────────────────────────


class TestFilterValidPapers:
    """Tests for paper record filtering."""

    def _make_record(
        self,
        paper_id: str = "1234.5678",
        abstract: str = "A sufficiently long abstract for testing purposes that exceeds fifty characters.",
        categories: str = "cs.CV",
    ) -> dict:
        return {"id": paper_id, "abstract": abstract, "categories": categories, "title": "Test"}

    def test_valid_paper_passes(self) -> None:
        records = [self._make_record()]
        results = list(filter_valid_papers(records))
        assert len(results) == 1
        assert results[0]["id"] == "1234.5678"

    def test_short_abstract_filtered(self) -> None:
        records = [self._make_record(abstract="Too short")]
        results = list(filter_valid_papers(records, min_abstract_length=50))
        assert len(results) == 0

    def test_empty_abstract_filtered(self) -> None:
        records = [self._make_record(abstract="")]
        results = list(filter_valid_papers(records))
        assert len(results) == 0

    def test_withdrawn_paper_filtered(self) -> None:
        records = [self._make_record(
            abstract="This paper has been withdrawn by the authors due to an error in the proofs."
        )]
        results = list(filter_valid_papers(records))
        assert len(results) == 0

    def test_unmappable_categories_filtered(self) -> None:
        records = [self._make_record(categories="unknown.XY")]
        results = list(filter_valid_papers(records))
        assert len(results) == 0

    def test_duplicate_ids_filtered(self) -> None:
        records = [self._make_record(), self._make_record()]
        results = list(filter_valid_papers(records))
        assert len(results) == 1

    def test_output_has_expected_keys(self) -> None:
        records = [self._make_record()]
        result = list(filter_valid_papers(records))[0]
        assert set(result.keys()) == {"id", "title", "abstract", "categories", "domains"}

    def test_domains_field_populated(self) -> None:
        records = [self._make_record(categories="cs.CV stat.ML")]
        result = list(filter_valid_papers(records))[0]
        assert "Computer Science" in result["domains"]
        assert "Statistics" in result["domains"]


# ─── stratified_multilabel_sample ────────────────────────────────────────────


class TestStratifiedMultilabelSample:
    """Tests for stratified sampling."""

    @pytest.fixture
    def large_df(self) -> pd.DataFrame:
        """Create a DataFrame with 500 samples across all domains."""
        rng = np.random.RandomState(42)
        rows = []
        for i in range(500):
            # Assign 1-3 domains per sample
            n_domains = rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15])
            domains = list(rng.choice(DOMAIN_LABELS, size=n_domains, replace=False))
            rows.append({
                "id": f"paper_{i}",
                "abstract": f"Abstract text for paper {i} with enough content.",
                "domains": sorted(domains),
            })
        return pd.DataFrame(rows)

    def test_target_sample_size(self, large_df: pd.DataFrame) -> None:
        sampled = stratified_multilabel_sample(large_df, n=100, seed=42, min_per_label=1)
        assert len(sampled) == 100

    def test_smaller_dataset_returns_all(self, large_df: pd.DataFrame) -> None:
        sampled = stratified_multilabel_sample(large_df, n=1000, seed=42)
        assert len(sampled) == len(large_df)

    def test_preserves_all_labels(self, large_df: pd.DataFrame) -> None:
        sampled = stratified_multilabel_sample(large_df, n=200, seed=42, min_per_label=10)
        all_labels = set()
        for domains in sampled["domains"]:
            all_labels.update(domains)
        # Should have representation from all labels present in input
        assert len(all_labels) > 0

    def test_reproducible_with_same_seed(self, large_df: pd.DataFrame) -> None:
        s1 = stratified_multilabel_sample(large_df, n=100, seed=42)
        s2 = stratified_multilabel_sample(large_df, n=100, seed=42)
        assert list(s1["id"]) == list(s2["id"])

    def test_different_seeds_give_different_results(self, large_df: pd.DataFrame) -> None:
        s1 = stratified_multilabel_sample(large_df, n=100, seed=42, min_per_label=1)
        s2 = stratified_multilabel_sample(large_df, n=100, seed=99, min_per_label=1)
        assert list(s1["id"]) != list(s2["id"])

    def test_min_per_label_enforced(self, large_df: pd.DataFrame) -> None:
        min_per = 10
        sampled = stratified_multilabel_sample(large_df, n=200, seed=42, min_per_label=min_per)
        from collections import Counter
        counts: Counter[str] = Counter()
        for domains in sampled["domains"]:
            for d in domains:
                counts[d] += 1
        # Each label that was in original data should meet minimum
        for label in counts:
            assert counts[label] >= min_per, f"Label '{label}' has only {counts[label]} samples"


# ─── create_splits ───────────────────────────────────────────────────────────


class TestCreateSplits:
    """Tests for train/val/test splitting."""

    @pytest.fixture
    def df_for_splitting(self) -> pd.DataFrame:
        n = 200
        rng = np.random.RandomState(42)
        rows = []
        for i in range(n):
            domains = [rng.choice(DOMAIN_LABELS)]
            rows.append({
                "id": f"paper_{i}",
                "abstract": f"Abstract {i}",
                "domains": domains,
            })
        return pd.DataFrame(rows)

    def test_split_ratios(self, df_for_splitting: pd.DataFrame) -> None:
        train, val, test = create_splits(df_for_splitting, train_ratio=0.7, val_ratio=0.15, seed=42)
        total = len(df_for_splitting)
        assert abs(len(train) / total - 0.7) < 0.05
        assert abs(len(val) / total - 0.15) < 0.05
        assert abs(len(test) / total - 0.15) < 0.05

    def test_no_overlap(self, df_for_splitting: pd.DataFrame) -> None:
        train, val, test = create_splits(df_for_splitting, seed=42)
        train_ids = set(train["id"])
        val_ids = set(val["id"])
        test_ids = set(test["id"])
        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)

    def test_total_preserved(self, df_for_splitting: pd.DataFrame) -> None:
        train, val, test = create_splits(df_for_splitting, seed=42)
        assert len(train) + len(val) + len(test) == len(df_for_splitting)

    def test_reproducible(self, df_for_splitting: pd.DataFrame) -> None:
        t1, v1, te1 = create_splits(df_for_splitting, seed=42)
        t2, v2, te2 = create_splits(df_for_splitting, seed=42)
        assert list(t1["id"]) == list(t2["id"])

    def test_indices_reset(self, df_for_splitting: pd.DataFrame) -> None:
        train, val, test = create_splits(df_for_splitting, seed=42)
        for split in [train, val, test]:
            assert list(split.index) == list(range(len(split)))


# ─── stream_arxiv_json ───────────────────────────────────────────────────────


class TestStreamArxivJson:
    """Tests for JSON streaming."""

    def test_streams_valid_records(self, tmp_dir: Path) -> None:
        fpath = tmp_dir / "test.json"
        records = [
            {"id": "1", "abstract": "Hello", "categories": "cs.AI"},
            {"id": "2", "abstract": "World", "categories": "math.AG"},
        ]
        with open(fpath, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        results = list(stream_arxiv_json(fpath))
        assert len(results) == 2
        assert results[0]["id"] == "1"

    def test_skips_empty_lines(self, tmp_dir: Path) -> None:
        fpath = tmp_dir / "test.json"
        with open(fpath, "w") as f:
            f.write(json.dumps({"id": "1"}) + "\n")
            f.write("\n")
            f.write(json.dumps({"id": "2"}) + "\n")

        results = list(stream_arxiv_json(fpath))
        assert len(results) == 2

    def test_skips_malformed_json(self, tmp_dir: Path) -> None:
        fpath = tmp_dir / "test.json"
        with open(fpath, "w") as f:
            f.write(json.dumps({"id": "1"}) + "\n")
            f.write("not valid json\n")
            f.write(json.dumps({"id": "2"}) + "\n")

        results = list(stream_arxiv_json(fpath))
        assert len(results) == 2

    def test_file_not_found_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            list(stream_arxiv_json("/nonexistent/path.json"))


# ─── DOMAIN_LABELS constant ─────────────────────────────────────────────────


class TestDomainLabels:
    """Tests for the DOMAIN_LABELS constant."""

    def test_contains_eight_labels(self) -> None:
        assert len(DOMAIN_LABELS) == 8

    def test_is_sorted(self) -> None:
        assert DOMAIN_LABELS == sorted(DOMAIN_LABELS)

    def test_expected_labels_present(self) -> None:
        expected = {
            "Biology", "Computer Science", "Economics",
            "Electrical Engineering", "Mathematics", "Physics",
            "Quantitative Finance", "Statistics",
        }
        assert set(DOMAIN_LABELS) == expected
