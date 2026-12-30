from dataclasses import dataclass
import heapq
import math
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class AlignmentBlock:
    """A contiguous aligned span [k_start:k_end] in known text and [l_start:l_end] in target text."""

    k_start: int
    k_end: int
    l_start: int
    l_end: int
    kind: str = "1:1"  # "anchor", "1:1", "1:2", "2:1", "1:0", "0:1", or "gap"


def _to_matrix(sims) -> List[List[float]]:
    """Convert a 2D sequence, NumPy array, or PyTorch tensor to a plain list-of-lists of floats."""
    if hasattr(sims, "tolist"):
        return sims.tolist()
    return [[float(v) for v in row] for row in sims]


def merge_adjacent_embeddings(embeddings):
    """Return L2-normalized sums of consecutive embedding pairs: (e_i + e_{i+1}) / ||e_i + e_{i+1}||.

    Supports PyTorch tensors (vectorized) as well as plain 2D Python sequences.
    """
    if hasattr(embeddings, "norm") and hasattr(embeddings, "shape"):
        # Vectorized PyTorch path
        if embeddings.shape[0] < 2:
            return embeddings[:0]
        merged = embeddings[:-1] + embeddings[1:]
        norms = merged.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
        return merged / norms

    vecs = _to_matrix(embeddings)
    if len(vecs) < 2:
        return []
    merged_list: List[List[float]] = []
    for i in range(len(vecs) - 1):
        summed = [a + b for a, b in zip(vecs[i], vecs[i + 1])]
        norm = math.sqrt(sum(v * v for v in summed))
        if norm > 1e-12:
            merged_list.append([v / norm for v in summed])
        else:
            merged_list.append([0.0] * len(summed))
    return merged_list


def csls_similarity(sims, k: int = 10):
    """Debias a cosine similarity matrix using CSLS margin scoring (Artetxe & Schwenk, 2019).

    csls(i, j) = sim(i, j) - 0.5 * (mean_top_k(row i) + mean_top_k(col j))

    Uses a vectorized PyTorch path when given a tensor and pure Python otherwise.
    """
    if hasattr(sims, "topk") and hasattr(sims, "shape"):
        if sims.numel() == 0:
            return sims.clone()
        k_row = min(k, sims.shape[1])
        k_col = min(k, sims.shape[0])
        row_mean = sims.topk(k_row, dim=1).values.mean(dim=1, keepdim=True)
        col_mean = sims.topk(k_col, dim=0).values.mean(dim=0, keepdim=True)
        return sims - 0.5 * (row_mean + col_mean)

    mat = _to_matrix(sims)
    n_rows = len(mat)
    n_cols = len(mat[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return []

    k_row = min(k, n_cols)
    k_col = min(k, n_rows)
    row_means = [sum(heapq.nlargest(k_row, row)) / k_row for row in mat]
    col_means = [
        sum(heapq.nlargest(k_col, (mat[i][j] for i in range(n_rows)))) / k_col
        for j in range(n_cols)
    ]
    return [
        [mat[i][j] - 0.5 * (row_means[i] + col_means[j]) for j in range(n_cols)]
        for i in range(n_rows)
    ]


def argmax_matches(sims) -> Tuple[List[int], List[int]]:
    """Return (best_l_matches, best_k_matches) for similarity matrix sims[l][k]."""
    if hasattr(sims, "argmax") and hasattr(sims, "shape"):
        if sims.numel() == 0:
            return [], []
        best_k = list(map(int, sims.argmax(dim=1)))
        best_l = list(map(int, sims.argmax(dim=0)))
        return best_l, best_k

    mat = _to_matrix(sims)
    n_learn = len(mat)
    n_known = len(mat[0]) if n_learn else 0
    if n_learn == 0 or n_known == 0:
        return [], []
    best_k = [max(range(n_known), key=lambda k: mat[l][k]) for l in range(n_learn)]
    best_l = [max(range(n_learn), key=lambda l: mat[l][k]) for k in range(n_known)]
    return best_l, best_k


def longest_increasing_subsequence_indices(X: Sequence[int]) -> List[int]:
    """Return indices forming a strictly increasing subsequence of maximum length in O(n log n)."""
    sequence_length = len(X)
    if sequence_length == 0:
        return []

    predecessor = [-1] * sequence_length
    min_index_seq = [-1] * (sequence_length + 1)
    subsequence_length = 0

    for i in range(sequence_length):
        left = 1
        right = subsequence_length + 1

        # Binary search for the smallest tail element >= X[i]
        while left < right:
            middle = left + ((right - left) // 2)
            if X[min_index_seq[middle]] < X[i]:
                left = middle + 1
            else:
                right = middle

        new_length = left
        predecessor[i] = min_index_seq[new_length - 1]
        min_index_seq[new_length] = i

        if new_length > subsequence_length:
            subsequence_length = new_length

    indices: List[int] = []
    k = min_index_seq[subsequence_length]
    while k >= 0:
        indices.append(k)
        k = predecessor[k]

    indices.reverse()
    return indices


def longest_increasing_subsequence(X: Sequence[int]) -> List[int]:
    """Return values of a longest strictly increasing subsequence of X."""
    return [X[i] for i in longest_increasing_subsequence_indices(X)]


def perfect_match(
    best_l_matches: Sequence[int], best_k_matches: Sequence[int]
) -> List[Tuple[int, int]]:
    """Find the longest strictly monotonic chain of mutual best matches (k, l) in O(n log n).

    A pair (k, l) is a mutual best match when known sentence k's best match is target sentence l
    (best_l_matches[k] == l) AND target sentence l's best match is known sentence k
    (best_k_matches[l] == k). Because mutual matches are a bijection, running LIS over their
    target indices yields the maximum-cardinality monotonic anchor set with no index collisions.
    """
    mutual = [
        (k, l)
        for k, l in enumerate(best_l_matches)
        if 0 <= l < len(best_k_matches) and best_k_matches[l] == k
    ]
    lis_positions = longest_increasing_subsequence_indices([l for _, l in mutual])
    return [mutual[pos] for pos in lis_positions]


def dp_align(
    scores_11,
    scores_12=None,
    scores_21=None,
    skip_penalty: float = -0.05,
) -> List[AlignmentBlock]:
    """Weighted monotonic sentence alignment via Needleman-Wunsch / Vecalign-style DP.

    Maximizes total similarity across five move types:
      - 1:1 (single known <-> single target)
      - 1:2 (1 known <-> 2 consecutive target)
      - 2:1 (2 consecutive known <-> 1 target)
      - 0:1 (target-only skip with `skip_penalty`)
      - 1:0 (known-only skip with `skip_penalty`)

    Matrix orientation matches `compare_embeddings(emb_learn, emb_known)`:
      - scores_11: [L, K]
      - scores_12: [L-1, K]   (optional; defaults to average of adjacent 1:1 scores)
      - scores_21: [L, K-1]   (optional; defaults to average of adjacent 1:1 scores)
    """
    s11 = _to_matrix(scores_11)
    n_learn = len(s11)
    n_known = len(s11[0]) if n_learn else 0
    if n_learn == 0 or n_known == 0:
        return []

    if scores_12 is not None:
        s12 = _to_matrix(scores_12)
    elif n_learn >= 2:
        s12 = [
            [0.5 * (s11[i][j] + s11[i + 1][j]) for j in range(n_known)]
            for i in range(n_learn - 1)
        ]
    else:
        s12 = []

    if scores_21 is not None:
        s21 = _to_matrix(scores_21)
    elif n_known >= 2:
        s21 = [
            [0.5 * (s11[i][j] + s11[i][j + 1]) for j in range(n_known - 1)]
            for i in range(n_learn)
        ]
    else:
        s21 = []

    neg_inf = -1e18
    dp = [[neg_inf] * (n_known + 1) for _ in range(n_learn + 1)]
    backtrack = [[0] * (n_known + 1) for _ in range(n_learn + 1)]
    dp[0][0] = 0.0

    # Move codes: 1 = 1:1, 2 = 1:2 (1 known, 2 learn), 3 = 2:1 (2 known, 1 learn),
    #             4 = 0:1 (skip learn), 5 = 1:0 (skip known)
    for i in range(n_learn + 1):
        dp_i = dp[i]
        bt_i = backtrack[i]
        dp_im1 = dp[i - 1] if i > 0 else None
        dp_im2 = dp[i - 2] if i > 1 else None
        s11_row = s11[i - 1] if i > 0 else None
        s12_row = s12[i - 2] if (i > 1 and n_learn > 1) else None
        s21_row = s21[i - 1] if (i > 0 and n_known > 1) else None

        for j in range(n_known + 1):
            if i == 0 and j == 0:
                continue
            best = neg_inf
            move = 0

            if i > 0 and j > 0:
                val = dp_im1[j - 1] + s11_row[j - 1]
                if val > best:
                    best, move = val, 1
            if i > 1 and j > 0:
                val = dp_im2[j - 1] + s12_row[j - 1]
                if val > best:
                    best, move = val, 2
            if i > 0 and j > 1:
                val = dp_im1[j - 2] + s21_row[j - 2]
                if val > best:
                    best, move = val, 3
            if i > 0:
                val = dp_im1[j] + skip_penalty
                if val > best:
                    best, move = val, 4
            if j > 0:
                val = dp_i[j - 1] + skip_penalty
                if val > best:
                    best, move = val, 5

            dp_i[j] = best
            bt_i[j] = move

    blocks: List[AlignmentBlock] = []
    i, j = n_learn, n_known
    while i > 0 or j > 0:
        move = backtrack[i][j]
        if move == 1:
            blocks.append(AlignmentBlock(j - 1, j, i - 1, i, "1:1"))
            i -= 1
            j -= 1
        elif move == 2:
            blocks.append(AlignmentBlock(j - 1, j, i - 2, i, "1:2"))
            i -= 2
            j -= 1
        elif move == 3:
            blocks.append(AlignmentBlock(j - 2, j, i - 1, i, "2:1"))
            i -= 1
            j -= 2
        elif move == 4:
            blocks.append(AlignmentBlock(j, j, i - 1, i, "0:1"))
            i -= 1
        elif move == 5:
            blocks.append(AlignmentBlock(j - 1, j, i, i, "1:0"))
            j -= 1
        else:
            raise RuntimeError(f"Invalid DP backtrack state at ({i}, {j})")

    blocks.reverse()
    return blocks


def _slice_2d(mat: List[List[float]], r0: int, r1: int, c0: int, c1: int) -> List[List[float]]:
    return [row[c0:c1] for row in mat[r0:r1]]


def fill_in_gaps(
    perfect_matches: Sequence[Tuple[int, int]],
    sims,
    sims_12=None,
    sims_21=None,
    skip_penalty: float = -0.05,
) -> List[AlignmentBlock]:
    """Fill every gap between monotonic anchors using local submatrix DP alignment.

    Restricting each gap [k0:k1] x [l0:l1] to its local submatrix eliminates distant
    distractors (e.g., repeated short dialogue elsewhere in the chapter) while preserving
    pre-calibrated global CSLS scores.
    """
    s11 = _to_matrix(sims)
    n_learn = len(s11)
    n_known = len(s11[0]) if n_learn else 0
    s12: Optional[List[List[float]]] = _to_matrix(sims_12) if sims_12 is not None else None
    s21: Optional[List[List[float]]] = _to_matrix(sims_21) if sims_21 is not None else None

    if n_learn == 0 and n_known == 0:
        return []

    def align_span(k0: int, k1: int, l0: int, l1: int) -> List[AlignmentBlock]:
        if k0 == k1 and l0 == l1:
            return []
        if k0 == k1:
            return [AlignmentBlock(k0, k0, l0, l1, "0:1")]
        if l0 == l1:
            return [AlignmentBlock(k0, k1, l0, l0, "1:0")]

        sub_11 = _slice_2d(s11, l0, l1, k0, k1)
        sub_12 = (
            _slice_2d(s12, l0, l1 - 1, k0, k1)
            if (s12 is not None and l1 - l0 >= 2)
            else None
        )
        sub_21 = (
            _slice_2d(s21, l0, l1, k0, k1 - 1)
            if (s21 is not None and k1 - k0 >= 2)
            else None
        )
        local_blocks = dp_align(sub_11, sub_12, sub_21, skip_penalty=skip_penalty)
        return [
            AlignmentBlock(
                k0 + b.k_start,
                k0 + b.k_end,
                l0 + b.l_start,
                l0 + b.l_end,
                b.kind,
            )
            for b in local_blocks
        ]

    all_blocks: List[AlignmentBlock] = []
    next_k = 0
    next_l = 0
    for k, l in perfect_matches:
        all_blocks.extend(align_span(next_k, k, next_l, l))
        all_blocks.append(AlignmentBlock(k, k + 1, l, l + 1, "anchor"))
        next_k = k + 1
        next_l = l + 1

    all_blocks.extend(align_span(next_k, n_known, next_l, n_learn))
    return all_blocks


def coalesce_skips(blocks: Sequence[AlignmentBlock]) -> List[AlignmentBlock]:
    """Merge consecutive same-side skip blocks (0:1 or 1:0) into a single readable span."""
    merged: List[AlignmentBlock] = []
    for block in blocks:
        if (
            merged
            and block.kind in ("0:1", "1:0")
            and merged[-1].kind == block.kind
            and merged[-1].k_end == block.k_start
            and merged[-1].l_end == block.l_start
        ):
            prev = merged[-1]
            merged[-1] = AlignmentBlock(
                prev.k_start, block.k_end, prev.l_start, block.l_end, prev.kind
            )
        else:
            merged.append(block)
    return merged


if __name__ == "__main__":
    sequence = [3, 4, -1, 5, 8, 2, 3, 12, 7, 9, 10]
    result = longest_increasing_subsequence(sequence)
    print(result)
