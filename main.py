from typing import List, Sequence, Tuple
import textwrap
import torch
from tqdm import tqdm

from algorithms import (
    AlignmentBlock,
    argmax_matches,
    coalesce_skips,
    csls_similarity,
    dp_align,
    fill_in_gaps,
    merge_adjacent_embeddings,
    perfect_match,
)
from get_chapter import get_german_chapter, get_polish_chapter
from nlp import compare_embeddings, get_embeddings, split_to_sentences


def compute_debiased_scores(embeddings_learn, embeddings_known, csls_k: int = 10):
    """Compute CSLS-debiased similarity matrices for 1:1, 1:2, and 2:1 alignments."""
    sims_11 = compare_embeddings(embeddings_learn, embeddings_known)
    csls_11 = csls_similarity(sims_11, k=csls_k)

    merged_learn = merge_adjacent_embeddings(embeddings_learn)
    csls_12 = (
        csls_similarity(compare_embeddings(merged_learn, embeddings_known), k=csls_k)
        if len(merged_learn) > 0
        else None
    )

    merged_known = merge_adjacent_embeddings(embeddings_known)
    csls_21 = (
        csls_similarity(compare_embeddings(embeddings_learn, merged_known), k=csls_k)
        if len(merged_known) > 0
        else None
    )
    return csls_11, csls_12, csls_21


def align_sentences(
    embeddings_learn,
    embeddings_known,
    csls_k: int = 10,
    skip_penalty: float = -0.05,
    use_anchor_gaps: bool = False,
) -> List[AlignmentBlock]:
    """Align target and known sentence embeddings using CSLS margin scoring and Vecalign-style DP.

    By default runs globally optimal monotonic DP across 1:1, 1:2, 2:1, 1:0, and 0:1 moves.
    Set `use_anchor_gaps=True` to lock bidirectional LIS anchors first and run local submatrix DP
    inside each bounded gap via `fill_in_gaps`.
    """
    if len(embeddings_learn) == 0 and len(embeddings_known) == 0:
        return []
    if len(embeddings_learn) == 0:
        return [AlignmentBlock(0, len(embeddings_known), 0, 0, "1:0")]
    if len(embeddings_known) == 0:
        return [AlignmentBlock(0, 0, 0, len(embeddings_learn), "0:1")]

    csls_11, csls_12, csls_21 = compute_debiased_scores(
        embeddings_learn, embeddings_known, csls_k=csls_k
    )
    if use_anchor_gaps:
        best_l_matches, best_k_matches = argmax_matches(csls_11)
        anchors = perfect_match(best_l_matches, best_k_matches)
        return fill_in_gaps(
            anchors, csls_11, csls_12, csls_21, skip_penalty=skip_penalty
        )
    return dp_align(csls_11, csls_12, csls_21, skip_penalty=skip_penalty)


def match_by_sim_score(
    embeddings_learn, embeddings_known, csls_k: int = 10
) -> List[Tuple[int, int]]:
    """Find monotonic 1:1 mutual-best-match anchors on CSLS-debiased similarities."""
    sims = compare_embeddings(embeddings_learn, embeddings_known)
    csls = csls_similarity(sims, k=csls_k)
    best_l_matches, best_k_matches = argmax_matches(csls)

    perfect_matches = perfect_match(best_l_matches, best_k_matches)
    print(f"{len(best_l_matches)=}, {len(best_k_matches)=}, {len(perfect_matches)=}")
    return perfect_matches


def print_aligned_blocks(
    f_handle,
    blocks: Sequence[AlignmentBlock],
    sents_learn: Sequence[str],
    sents_known: Sequence[str],
    lg_learn: str,
    lg_known: str,
) -> None:
    """Write aligned blocks to `f_handle` (`--` for 1:1 pairs, `~^` for splits/merges/skips)."""
    for block in coalesce_skips(blocks):
        is_single_pair = (
            block.kind in ("anchor", "1:1")
            and (block.k_end - block.k_start == 1)
            and (block.l_end - block.l_start == 1)
        )
        if is_single_pair:
            printable_sents = textwrap.dedent(f"""\
                {block.k_start}[{lg_known}]:{sents_known[block.k_start]}
                {block.l_start}[{lg_learn}]:{sents_learn[block.l_start]}
                --""")
            print(printable_sents, file=f_handle)
        else:
            lines = []
            if block.k_start < block.k_end:
                known_span = f"\n[{lg_known}] ".join(
                    sents_known[block.k_start : block.k_end]
                )
                lines.append(f"{block.k_start}-{block.k_end}[{lg_known}]:{known_span}")
            if block.l_start < block.l_end:
                learn_span = f"\n[{lg_learn}] ".join(
                    sents_learn[block.l_start : block.l_end]
                )
                lines.append(f"{block.l_start}-{block.l_end}[{lg_learn}]:{learn_span}")
            lines.append("~^")
            print("\n".join(lines), file=f_handle)


def print_perfect_matches(
    f_handle, perfect_matches, sents_learn, sents_known, lg_learn, lg_known
):
    blocks: List[AlignmentBlock] = []
    next_k = 0
    next_l = 0
    for k, l in perfect_matches:
        if next_k < k or next_l < l:
            blocks.append(AlignmentBlock(next_k, k, next_l, l, "gap"))
        blocks.append(AlignmentBlock(k, k + 1, l, l + 1, "anchor"))
        next_k = k + 1
        next_l = l + 1

    if next_k < len(sents_known) or next_l < len(sents_learn):
        blocks.append(
            AlignmentBlock(next_k, len(sents_known), next_l, len(sents_learn), "gap")
        )

    print_aligned_blocks(f_handle, blocks, sents_learn, sents_known, lg_learn, lg_known)


def prepare_file(chapter_n, lg_know, lg_learn):
    f_name = f"chapters/ch{chapter_n}{lg_know}{lg_learn}.txt"
    return open(f_name, "w", encoding="utf-8")


def process_sentences(ch_text, lg_text):
    return split_to_sentences(ch_text[:], lg_text)


def calculate_similarity(embeddings_learn, embeddings_known, window_size, DIMINISH_FACTOR):
    sims = compare_embeddings(embeddings_learn, embeddings_known)
    last_k = 0
    last_l = 0
    matches = []
    for l, sim in tqdm(enumerate(sims)):
        k_min = max(last_k - window_size, 0)
        k_max = min(last_k + window_size, len(sim) - 1)
        k_mid = (k_min + k_max) // 2

        for k_diminish in list(range(k_min)) + list(range(k_max, len(sim))):
            sim[k_diminish] = sim[k_diminish] / (1 + abs(k_diminish - k_mid) * DIMINISH_FACTOR)

        k = torch.argmax(sim)
        if k > last_k:
            matches.append((last_l, l, last_k, k))
            last_k = k
            last_l = l
    matches.append((last_l, len(sims), last_k, len(sim)))
    return matches


def print_matches(f_handle, matches, sents_learn, sents_known, lg_learn, lg_known):
    for last_l, l, last_k, k in matches:
        learn_sentences_to_print = f"\n[{lg_learn}] ".join(sents_learn[last_l:l])
        known_sentences_to_print = f"\n[{lg_known}] ".join(sents_known[last_k:k])
        printable_sents = f"{last_k}-{k}[{lg_known}]:{known_sentences_to_print}\n{last_l}-{l}[{lg_learn}]:{learn_sentences_to_print}\n--"
        print(printable_sents, file=f_handle)


def match_sentences(ch_known, ch_learn, chapter_n):
    lg_known = "pl"
    lg_learn = "de"

    with prepare_file(chapter_n, lg_know=lg_known, lg_learn=lg_learn) as f_handle:
        sents_learn = split_to_sentences(ch_learn, lg_learn)
        sents_known = split_to_sentences(ch_known, lg_known)
        print(f"{len(sents_learn)=}\n{len(sents_known)=}")

        embeddings_learn = get_embeddings(sents_learn)
        embeddings_known = get_embeddings(sents_known)

        blocks = align_sentences(embeddings_learn, embeddings_known)
        print_aligned_blocks(
            f_handle, blocks, sents_learn, sents_known, lg_learn, lg_known
        )


def main():
    for chapter_n in range(1, 19):
        print(f"Chapter {chapter_n}")
        ch_de = get_german_chapter(chapter_n).replace("\n", " ")
        ch_pl = get_polish_chapter(chapter_n).replace("\n", " ")
        print(f"{len(ch_pl)=},{len(ch_de)=}")
        print(f"{ch_de[:50]=}...{ch_de[-50:]=}")
        print(f"{ch_pl[:50]=}...{ch_pl[-50:]=}")
        match_sentences(ch_pl, ch_de, chapter_n)


if __name__ == "__main__":
    main()
