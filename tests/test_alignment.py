import importlib
import io
import math
import random
import re
import sys
import time
import types
import pytest

from algorithms import (
    AlignmentBlock,
    argmax_matches,
    coalesce_skips,
    csls_similarity,
    dp_align,
    fill_in_gaps,
    longest_increasing_subsequence,
    longest_increasing_subsequence_indices,
    merge_adjacent_embeddings,
    perfect_match,
)
from get_chapter import GERMAN_CHAPTER_TITLES, get_german_chapter, get_polish_chapter


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cos_mat(emb_a, emb_b):
    return [[_dot(a, b) for b in emb_b] for a in emb_a]


def _rand_unit(rng, dim=64):
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def _blend_unit(a, b, wb=1.0):
    v = [x + wb * y for x, y in zip(a, b)]
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def _assert_lossless_partition(blocks, n_known, n_learn):
    """Verify blocks partition [0..n_known) and [0..n_learn) contiguously with zero gaps/overlaps."""
    cur_k, cur_l = 0, 0
    for b in blocks:
        assert b.k_start == cur_k, f"Expected k_start={cur_k}, got {b}"
        assert b.l_start == cur_l, f"Expected l_start={cur_l}, got {b}"
        assert b.k_end >= b.k_start and b.l_end >= b.l_start
        assert (b.k_end > b.k_start) or (b.l_end > b.l_start)
        cur_k, cur_l = b.k_end, b.l_end
    assert cur_k == n_known
    assert cur_l == n_learn


def _import_main_without_ml_deps(monkeypatch):
    """Import main.py without loading heavy torch/spacy/SentenceTransformer models."""
    fake_torch = types.ModuleType("torch")
    fake_tqdm = types.ModuleType("tqdm")
    fake_tqdm.tqdm = lambda x: x
    fake_nlp = types.ModuleType("nlp")
    fake_nlp.compare_embeddings = _cos_mat
    fake_nlp.get_embeddings = None
    fake_nlp.split_to_sentences = None

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "tqdm", fake_tqdm)
    monkeypatch.setitem(sys.modules, "nlp", fake_nlp)
    monkeypatch.delitem(sys.modules, "main", raising=False)
    return importlib.import_module("main")


class TestCSLSAndMergedEmbeddings:
    def test_csls_formula_and_empty(self):
        assert csls_similarity([]) == []
        sims = [
            [0.9, 0.2, 0.1],
            [0.2, 0.8, 0.1],
            [0.1, 0.1, 0.7],
        ]
        # With k=2: row_means = [0.55, 0.50, 0.40], col_means = [0.55, 0.50, 0.40]
        out = csls_similarity(sims, k=2)
        assert math.isclose(out[0][0], 0.9 - 0.55, abs_tol=1e-9)
        assert math.isclose(out[1][1], 0.8 - 0.50, abs_tol=1e-9)
        assert math.isclose(out[0][1], 0.2 - 0.525, abs_tol=1e-9)

    def test_csls_removes_hubness_so_true_match_beats_generic_hub(self):
        # Column 2 is a "hub" (generic sentence with inflated raw similarity 0.75-0.80 everywhere).
        # For row 0, raw argmax falsely picks hub col 2 (0.80 > 0.78).
        sims = [
            [0.78, 0.10, 0.80, 0.10],
            [0.10, 0.82, 0.76, 0.10],
            [0.10, 0.10, 0.85, 0.10],
            [0.10, 0.10, 0.75, 0.84],
        ]
        raw_best_l, raw_best_k = argmax_matches(sims)
        assert raw_best_k[0] == 2  # Hub steals row 0 under raw cosine similarity

        debiased = csls_similarity(sims, k=3)
        _, csls_best_k = argmax_matches(debiased)
        assert csls_best_k == [0, 1, 2, 3]  # CSLS restores exact diagonal

    def test_merge_adjacent_embeddings_normalizes_and_handles_zero_norm(self):
        assert merge_adjacent_embeddings([[1.0, 0.0]]) == []
        merged = merge_adjacent_embeddings([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        assert len(merged) == 2
        # Pair 0: (1, 1) / sqrt(2)
        assert math.isclose(merged[0][0], math.sqrt(0.5), abs_tol=1e-9)
        assert math.isclose(merged[0][1], math.sqrt(0.5), abs_tol=1e-9)
        # Pair 1: (0, 1) + (0, -1) = (0, 0) -> safely zero vector, no NaN
        assert merged[1] == [0.0, 0.0]


class TestLongestIncreasingSubsequence:
    def test_empty_and_single(self):
        assert longest_increasing_subsequence_indices([]) == []
        assert longest_increasing_subsequence([]) == []
        assert longest_increasing_subsequence_indices([42]) == [0]
        assert longest_increasing_subsequence([42]) == [42]

    def test_classic_sequence_returns_strictly_increasing_indices_and_values(self):
        seq = [3, 4, -1, 5, 8, 2, 3, 12, 7, 9, 10]
        idxs = longest_increasing_subsequence_indices(seq)
        vals = [seq[i] for i in idxs]
        assert len(idxs) == 6
        assert idxs == sorted(idxs) and len(set(idxs)) == len(idxs)
        assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
        assert longest_increasing_subsequence(seq) == vals

    def test_duplicates_are_strictly_increasing(self):
        seq = [2, 2, 2, 3, 3, 4]
        vals = longest_increasing_subsequence(seq)
        assert vals == [2, 3, 4]


class TestPerfectMatch:
    def test_duplicate_non_mutual_neighbor_does_not_drop_valid_anchor(self):
        best_l = [0, 5, 5, 6]
        best_k = [0, 99, 99, 99, 99, 1, 3]
        assert perfect_match(best_l, best_k) == [(0, 0), (1, 5), (3, 6)]

    def test_filters_crossing_noise_and_preserves_monotonicity(self):
        best_l = [0, 1, 5, 2, 3, 4]
        best_k = [0, 1, 3, 4, 5, 2]
        anchors = perfect_match(best_l, best_k)
        assert anchors == [(0, 0), (1, 1), (3, 2), (4, 3), (5, 4)]

    def test_empty_and_no_mutual_matches(self):
        assert perfect_match([], []) == []
        assert perfect_match([1, 0], [0, 1]) == []


class TestDPAlignAndFillInGaps:
    def test_dp_align_recovers_skips_1to1_1to2_and_2to1(self):
        rng = random.Random(42)
        e_pl, e_de = [], []

        # 2 unrelated DE front-matter lines (expected: 0:1 skips)
        e_de.append(_rand_unit(rng))
        e_de.append(_rand_unit(rng))
        # 4 clean 1:1 pairs
        for _ in range(4):
            u = _rand_unit(rng)
            e_pl.append(_blend_unit(u, _rand_unit(rng), 0.30))
            e_de.append(_blend_unit(u, _rand_unit(rng), 0.30))
        # 1 true 1:2 split (PL[4] <-> DE[6..8])
        u1, u2 = _rand_unit(rng), _rand_unit(rng)
        e_pl.append(_blend_unit(_blend_unit(u1, u2), _rand_unit(rng), 0.20))
        e_de.append(_blend_unit(u1, _rand_unit(rng), 0.20))
        e_de.append(_blend_unit(u2, _rand_unit(rng), 0.20))
        # 4 clean 1:1 pairs
        for _ in range(4):
            u = _rand_unit(rng)
            e_pl.append(_blend_unit(u, _rand_unit(rng), 0.30))
            e_de.append(_blend_unit(u, _rand_unit(rng), 0.30))
        # 1 true 2:1 merge (PL[9..11] <-> DE[12])
        v1, v2 = _rand_unit(rng), _rand_unit(rng)
        e_pl.append(_blend_unit(v1, _rand_unit(rng), 0.20))
        e_pl.append(_blend_unit(v2, _rand_unit(rng), 0.20))
        e_de.append(_blend_unit(_blend_unit(v1, v2), _rand_unit(rng), 0.20))
        # 3 clean 1:1 pairs + 1 trailing PL-only sentence (expected: 1:0 skip)
        for _ in range(3):
            u = _rand_unit(rng)
            e_pl.append(_blend_unit(u, _rand_unit(rng), 0.30))
            e_de.append(_blend_unit(u, _rand_unit(rng), 0.30))
        e_pl.append(_rand_unit(rng))

        s11 = csls_similarity(_cos_mat(e_de, e_pl))
        s12 = csls_similarity(_cos_mat(merge_adjacent_embeddings(e_de), e_pl))
        s21 = csls_similarity(_cos_mat(e_de, merge_adjacent_embeddings(e_pl)))

        blocks = dp_align(s11, s12, s21, skip_penalty=-0.05)
        _assert_lossless_partition(blocks, len(e_pl), len(e_de))

        assert blocks[0] == AlignmentBlock(0, 0, 0, 1, "0:1")
        assert blocks[1] == AlignmentBlock(0, 0, 1, 2, "0:1")
        assert AlignmentBlock(4, 5, 6, 8, "1:2") in blocks
        assert AlignmentBlock(9, 11, 12, 13, "2:1") in blocks
        assert blocks[-1] == AlignmentBlock(14, 15, 16, 16, "1:0")

    def test_fill_in_gaps_cracks_gap_blocked_by_distant_distractor(self):
        # 10x10 chapter where sentence 2 ("Was?") has a slightly stronger raw/CSLS match
        # with distant sentence 8, so global perfect_match omits (2, 2), leaving a 3:3 gap
        # [1:4] x [1:4] between anchors (0,0) and (4,4).
        n = 10
        sims = [[-0.15] * n for _ in range(n)]
        for i in range(n):
            sims[i][i] = 0.55
        # Make sentences 1, 2, 3 slightly weaker locally, with 2 stolen by distant 8
        sims[1][1] = 0.35
        sims[2][2] = 0.40
        sims[2][8] = 0.50  # distant distractor outside the [1:4] x [1:4] gap!
        sims[3][3] = 0.35

        anchors = [(0, 0), (4, 4), (5, 5), (6, 6), (7, 7), (9, 9)]
        blocks = fill_in_gaps(anchors, sims, skip_penalty=-0.05)
        _assert_lossless_partition(blocks, n, n)

        # Inside local submatrix [1:4] x [1:4], distractor 8 is invisible -> exact 1:1 recovery!
        assert AlignmentBlock(1, 2, 1, 2, "1:1") in blocks
        assert AlignmentBlock(2, 3, 2, 3, "1:1") in blocks
        assert AlignmentBlock(3, 4, 3, 4, "1:1") in blocks
        assert AlignmentBlock(8, 9, 8, 9, "1:1") in blocks

    def test_dp_align_handles_tiny_1x1_1x2_and_2x1_matrices(self):
        assert dp_align([[0.6]]) == [AlignmentBlock(0, 1, 0, 1, "1:1")]
        assert dp_align([[0.3], [0.35]], scores_12=[[0.55]]) == [
            AlignmentBlock(0, 1, 0, 2, "1:2")
        ]
        assert dp_align([[0.3, 0.35]], scores_21=[[0.55]]) == [
            AlignmentBlock(0, 2, 0, 1, "2:1")
        ]

    def test_dp_align_chapter_scale_performance(self):
        rng = random.Random(7)
        n = 450
        s11 = [[rng.uniform(-0.2, 0.2) for _ in range(n)] for _ in range(n)]
        for i in range(n):
            s11[i][i] = 0.6

        t0 = time.perf_counter()
        blocks = dp_align(s11)
        elapsed = time.perf_counter() - t0

        assert elapsed < 1.0, f"450x450 DP unexpectedly slow: {elapsed:.2f}s"
        _assert_lossless_partition(blocks, n, n)
        assert len(blocks) == n

    def test_coalesce_skips_merges_only_adjacent_same_side_skips(self):
        raw = [
            AlignmentBlock(0, 0, 0, 1, "0:1"),
            AlignmentBlock(0, 0, 1, 2, "0:1"),
            AlignmentBlock(0, 1, 2, 3, "1:1"),
            AlignmentBlock(1, 2, 3, 3, "1:0"),
            AlignmentBlock(2, 3, 3, 3, "1:0"),
            AlignmentBlock(3, 3, 3, 4, "0:1"),
        ]
        assert coalesce_skips(raw) == [
            AlignmentBlock(0, 0, 0, 2, "0:1"),
            AlignmentBlock(0, 1, 2, 3, "1:1"),
            AlignmentBlock(1, 3, 3, 3, "1:0"),
            AlignmentBlock(3, 3, 3, 4, "0:1"),
        ]


class TestMainPipelineAndFormatting:
    def _extract_sentences(self, text: str, lang: str):
        results = []
        for line in text.splitlines():
            m = re.match(rf"^(?:\d+(?:-\d+)?\[{lang}\]:|\[{lang}\] )(.*)$", line)
            if m:
                results.append(m.group(1))
        return results

    def test_anchor_after_gap_is_printed_with_exact_delimiter_not_swallowed(self, monkeypatch):
        main = _import_main_without_ml_deps(monkeypatch)
        sents_pl = [f"pl_{i}" for i in range(6)]
        sents_de = [f"de_{i}" for i in range(6)]
        buf = io.StringIO()
        main.print_perfect_matches(buf, [(0, 0), (2, 2), (4, 4)], sents_de, sents_pl, "de", "pl")
        out = buf.getvalue()

        assert "0[pl]:pl_0\n0[de]:de_0\n--" in out
        assert "2[pl]:pl_2\n2[de]:de_2\n--" in out
        assert "4[pl]:pl_4\n4[de]:de_4\n--" in out
        assert "1-2[pl]:pl_1\n1-2[de]:de_1\n~^" in out
        assert "3-4[pl]:pl_3\n3-4[de]:de_3\n~^" in out
        assert "5-6[pl]:pl_5\n5-6[de]:de_5\n~^" in out
        assert self._extract_sentences(out, "pl") == sents_pl
        assert self._extract_sentences(out, "de") == sents_de

    def test_align_sentences_end_to_end_both_modes_lossless(self, monkeypatch):
        main = _import_main_without_ml_deps(monkeypatch)
        rng = random.Random(123)

        # Build 2 DE front-matter + 3x 1:1 + 1x 1:2 + 3x 1:1
        e_pl, e_de = [], []
        e_de.append(_rand_unit(rng))
        e_de.append(_rand_unit(rng))
        for _ in range(3):
            u = _rand_unit(rng)
            e_pl.append(_blend_unit(u, _rand_unit(rng), 0.25))
            e_de.append(_blend_unit(u, _rand_unit(rng), 0.25))
        u1, u2 = _rand_unit(rng), _rand_unit(rng)
        e_pl.append(_blend_unit(_blend_unit(u1, u2), _rand_unit(rng), 0.2))
        e_de.append(_blend_unit(u1, _rand_unit(rng), 0.2))
        e_de.append(_blend_unit(u2, _rand_unit(rng), 0.2))
        for _ in range(3):
            u = _rand_unit(rng)
            e_pl.append(_blend_unit(u, _rand_unit(rng), 0.25))
            e_de.append(_blend_unit(u, _rand_unit(rng), 0.25))

        sents_pl = [f"pl_{i}" for i in range(len(e_pl))]
        sents_de = [f"de_{i}" for i in range(len(e_de))]

        for use_anchor_gaps in (False, True):
            blocks = main.align_sentences(e_de, e_pl, use_anchor_gaps=use_anchor_gaps)
            _assert_lossless_partition(blocks, len(e_pl), len(e_de))

            buf = io.StringIO()
            main.print_aligned_blocks(buf, blocks, sents_de, sents_pl, "de", "pl")
            out = buf.getvalue()
            assert self._extract_sentences(out, "pl") == sents_pl
            assert self._extract_sentences(out, "de") == sents_de
            # Coalesced front-matter skip block
            assert "0-2[de]:de_0\n[de] de_1\n~^" in out

        # Global DP specifically recovers the 1:2 split natively
        dp_blocks = main.align_sentences(e_de, e_pl, use_anchor_gaps=False)
        assert AlignmentBlock(3, 4, 5, 7, "1:2") in dp_blocks

    def test_empty_embeddings_handled_safely(self, monkeypatch):
        main = _import_main_without_ml_deps(monkeypatch)
        assert main.align_sentences([], []) == []
        assert main.align_sentences([], [[1.0, 0.0]]) == [AlignmentBlock(0, 1, 0, 0, "1:0")]
        assert main.align_sentences([[1.0, 0.0]], []) == [AlignmentBlock(0, 0, 0, 1, "0:1")]


class TestGetChapter:
    def test_chapter_1_boundaries_fixed(self):
        pl1 = get_polish_chapter(1)
        de1 = get_german_chapter(1)

        assert pl1.startswith("ROZDZIAŁ PIERWSZY")
        assert not pl1.startswith("ROZDZIAROZDZIAŁ")
        assert de1.startswith("Ein grässlicher Geburtstag")
        assert "ISBN" not in de1
        assert 14_000 < len(de1) < 20_000

    def test_all_18_chapters_have_clean_starts_and_balanced_lengths(self):
        for n in range(1, 19):
            pl = get_polish_chapter(n)
            de = get_german_chapter(n)
            assert pl.startswith("ROZDZIAŁ ")
            assert de.startswith(GERMAN_CHAPTER_TITLES[n - 1])
            ratio = len(de) / len(pl)
            assert 0.85 < ratio < 1.25, f"Chapter {n} length ratio unexpected: {ratio:.2f}"

    def test_out_of_range_raises_value_error(self):
        with pytest.raises(ValueError):
            get_polish_chapter(0)
        with pytest.raises(ValueError):
            get_polish_chapter(19)
        with pytest.raises(ValueError):
            get_german_chapter(0)
        with pytest.raises(ValueError):
            get_german_chapter(19)
