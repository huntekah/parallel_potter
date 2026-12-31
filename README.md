<div align="center">

# ⚡ parallel_potter

**Turn two published book translations into one sentence-aligned bilingual edition — powered by CSLS multilingual embeddings & Vecalign-style Dynamic Programming.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](main.py)
[![spaCy](https://img.shields.io/badge/spaCy-NLP-09A3D5?style=flat-square&logo=spacy&logoColor=white)](nlp.py)
[![Sentence-Transformers](https://img.shields.io/badge/CSLS_+_MiniLM--L12--v2-Embeddings-F6C453?style=flat-square)](nlp.py)
[![PyTorch](https://img.shields.io/badge/PyTorch-Vecalign_DP-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](algorithms.py)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-34D399?style=flat-square)](LICENSE)

<br/>

<img src="assets/hero-showcase.png" alt="parallel_potter transforms two separate Polish and German Harry Potter books into a sentence-by-sentence interleaved bilingual edition" width="100%" />

</div>

---

## Why This Exists

Learning a new language by reading a book you already love is one of the most enjoyable ways to build vocabulary — **if** you don't have to stop every ten seconds to look up words. Machine translation ruins literary voice, humor, and idioms.

**`parallel_potter`** takes a different approach: grab **two real human translations** of the same novel (here, *Harry Potter and the Chamber of Secrets* in Polish and German) and automatically weave them together **sentence by sentence**.

That's trickier than zipping line-by-line:
- Translators constantly **split one sentence into two** or merge two into one (Chapter 18 has **334** Polish sentences vs. **304** German sentences).
- Literary idioms diverge wildly (*„krążyć mnóstwo pogłosek”* ↔ *„kochte die Gerüchteküche über”*).
- Even proper names get localized (**Zgredek** ↔ **Dobby**, **Hermiona** ↔ **Hermine**, **Privet Drive** ↔ **Ligusterweg**, **Komnata Tajemnic** ↔ **Kammer des Schreckens**).

By embedding every sentence into a shared multilingual vector space, debiasing cosine similarity with **CSLS margin scoring**, and solving monotonic alignment via **Vecalign-style Dynamic Programming** (`1:1`, `1:2`, `2:1`, `1:0`, `0:1` using normalized merged embeddings), `parallel_potter` aligns all **18 chapters (13,840 sentences)** with **zero cumulative drift, zero bloated 4+ sentence spans, and zero dropped sentences**.

---

## What It Delivers (Real Verbatim Output)

Every example below is pulled directly from the generated files in [`chapters/`](chapters/):

| Alignment Showcase | Polish (`[pl]` · Known) | German (`[de]` · Learning) | Source |
| :--- | :--- | :--- | :--- |
| **1:1 Literary Idiom** | *Kiedy reszta szkoły powróciła z ferii bożonarodzeniowych, natychmiast zaczęło krążyć mnóstwo pogłosek na temat jej zniknięcia, bo oczywiście wszyscy pomyśleli, że padła ofiarą kolejnej napaści.* | *Als die andern aus den Weihnachtsferien zurückkamen, **kochte die Gerüchteküche über**, denn natürlich glaubten alle, sie wäre angegriffen worden.* | [`ch13plde.txt`](chapters/ch13plde.txt) |
| **2:1 Merge (*Zgredek ↔ Dobby*)** | `254-256` *- Mój pan dał **Zgredkowi** skarpetkę - powiedział zdumionym tonem.*<br/>`[pl]` *- Pan dał ją **Zgredkowi**.* | `225-226` *»Meister hat **Dobby** eine Socke geschenkt«, sagte der Elf verwundert, »Meister hat sie **Dobby** gegeben.«* | [`ch18plde.txt`](chapters/ch18plde.txt) |
| **1:2 Split → Instant 1:1 Lock** | `12-13` *Harry próbował coś odpowiedzieć, ale jego słowa zagłuszyło długie i głośne beknięcie ich syna Dudleya.*<br/>`13` *- Chcę więcej bekonu - oświadczył.* | `13-15` *Harry wollte widersprechen, doch seine Worte gingen in einem lang gezogenen, lauten Rülpser unter.*<br/>`[de]` *Urheber dessen war Dudley, der Sohn der Dursleys.*<br/>`15` *»Mehr Schinken.«* | [`ch1plde.txt`](chapters/ch1plde.txt) |
| **Hogwarts Dialogue (1:1)** | *Ron wyglądał, jakby mu przed chwilą powiedziano, że od jutra ma zamieszkać w **Zakazanym Lesie**.* | *Ron sah aus, als ob man ihm gerade gesagt hätte, er müsse fort und im **Verbotenen Wald** leben.* | [`ch16plde.txt`](chapters/ch16plde.txt) |

<details>
<summary><strong>Peek at the raw interleaved file format</strong> (<code>--</code> exact 1:1 pairs &amp; <code>~^</code> native 1:2 / 2:1 blocks from <code>chapters/ch18plde.txt</code>)</summary>

```text
253[pl]:Trzymał w ręku obrzydliwą, mokrą skarpetkę Harry’ego i wpatrywał się w nią, jakby była bezcennym skarbem.
224[de]:Er hielt Harrys eklige Socke empor und musterte sie, als wäre sie ein unschätzbares Geschenk.
--
254-256[pl]:- Mój pan dał Zgredkowi skarpetkę - powiedział zdumionym tonem.
[pl] - Pan dał ją Zgredkowi.
225-226[de]:»Meister hat Dobby eine Socke geschenkt«, sagte der Elf verwundert, »Meister hat sie Dobby gegeben.«
~^
256[pl]:- Co znowu? - warknął pan Malfoy.
226[de]:»Was soll das heißen?«, fauchte Mr Malfoy.
--
...
272-273[pl]:- Harry Potter uwolnił Zgredka! - zawołał skrzat ochrypłym głosem, wpatrując się w Harry’ego ogromnymi oczami, w których odbijało się światło księżyca.
243-245[de]:»Harry Potter hat Dobby befreit!«, sagte der Elf schrill und starrte Harry an;
[de] das Mondlicht vom Fenster spiegelte sich in seinen Kugelaugen.
~^
273[pl]:- Harry Potter uwolnił Zgredka!
245[de]:»Harry Potter hat Dobby befreit!«
--
```

- **`--`** marks exact `1:1` aligned sentence pairs.
- **`~^`** marks native `1:2` splits, `2:1` merges, or `1:0` / `0:1` skips — preserving every sentence in exact reading order.

</details>

---

## Real Alignment Analytics (v1 → v2 Upgrade)

Measured directly across all **18 regenerated chapters** (**13,840 sentences**: 7,081 PL + 6,759 DE across **6,568 blocks**):

<img src="assets/alignment-analytics.png" alt="Real sentence alignment trajectory for Chapter 13 and precision breakdown across all 18 chapters comparing v1 vs v2" width="100%" />

| Metric (Full Novel) | v1 (Raw CosSim + Bidirectional LIS) | v2 (CSLS + Vecalign-style DP) | Delta |
| :--- | :---: | :---: | :---: |
| **Cleanly Aligned Chapters** | 17 / 18 *(Ch. 1 boundary bug)* | **18 / 18** | Ch. 1 fixed |
| **Exact `1:1` Blocks** | 59.9% *(2,447 pairs, Ch. 2–18)* | **72.4%** *(4,752 pairs)* | **+12.5 pts** (nearly 2×) |
| **Peak Chapter `1:1` Precision** | 67.6% *(Ch. 16)* | **80.2%** *(Ch. 14)* | **+12.6 pts** |
| **Paired Blocks (`1:1` + `1:2` + `2:1`)** | — | **90.0%** *(100% ≤ 2 sentences)* | 1,160 native splits/merges |
| **Bloated 4+ Sentence Spans** | 9.2% *(377 spans, up to 10 sents)* | **0.0%** *(0 spans)* | **−377 spans eliminated** |

<details>
<summary><strong>Browse all 18 generated bilingual chapters</strong> (click any file to read)</summary>

| # | Chapter | German Title | Sentences (PL / DE) | Blocks | Exact 1:1 (v1 → v2) | 1:2 / 2:1 | File |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :--- |
| 1 | The Worst Birthday | *Ein grässlicher Geburtstag* | 192 / 219 | 188 | 51.3% → **72.9%** | 16.0% | [`ch1plde.txt`](chapters/ch1plde.txt) |
| 2 | Dobby's Warning | *Dobbys Warnung* | 263 / 244 | 239 | 54.4% → **64.9%** | 22.2% | [`ch2plde.txt`](chapters/ch2plde.txt) |
| 3 | The Burrow | *Der Fuchsbau* | 369 / 346 | 335 | 61.6% → **69.3%** | 20.0% | [`ch3plde.txt`](chapters/ch3plde.txt) |
| 4 | At Flourish and Blotts | *Bei Flourish & Blotts* | 436 / 403 | 389 | 62.8% → **70.2%** | 20.6% | [`ch4plde.txt`](chapters/ch4plde.txt) |
| 5 | The Whomping Willow | *Die Peitschende Weide* | 399 / 394 | 378 | 61.2% → **74.3%** | 16.7% | [`ch5plde.txt`](chapters/ch5plde.txt) |
| 6 | Gilderoy Lockhart | *Gilderoy Lockhart* | 363 / 394 | 342 | 60.8% → **69.9%** | 18.4% | [`ch6plde.txt`](chapters/ch6plde.txt) |
| 7 | Mudbloods and Murmurs | *Die unheimliche Stimme* | 417 / 394 | 389 | 59.2% → **73.5%** | 17.0% | [`ch7plde.txt`](chapters/ch7plde.txt) |
| 8 | The Deathday Party | *Die Todestagsfeier* | 343 / 320 | 312 | 48.6% → **66.0%** | 21.8% | [`ch8plde.txt`](chapters/ch8plde.txt) |
| 9 | The Writing on the Wall | *Die Schrift an der Wand* | 444 / 398 | 403 | 58.2% → **72.5%** | 17.4% | [`ch9plde.txt`](chapters/ch9plde.txt) |
| 10 | The Rogue Bludger | *Der besessene Klatscher* | 427 / 387 | 387 | 53.8% → **69.3%** | 19.4% | [`ch10plde.txt`](chapters/ch10plde.txt) |
| 11 | The Duelling Club | *Der Duellierclub* | 484 / 469 | 455 | 56.5% → **67.7%** | 19.3% | [`ch11plde.txt`](chapters/ch11plde.txt) |
| 12 | The Polyjuice Potion | *Der Vielsaft-Trank* | 460 / 423 | 411 | 58.2% → **76.9%** | 18.0% | [`ch12plde.txt`](chapters/ch12plde.txt) |
| 13 | The Very Secret Diary | *Der sehr geheime Taschenkalender* | 443 / 435 | 428 | 58.4% → **74.8%** | 15.0% | [`ch13plde.txt`](chapters/ch13plde.txt) |
| 14 | Cornelius Fudge | *Cornelius Fudge* | 321 / 302 | 303 | 61.2% → **80.2%** | 11.9% | [`ch14plde.txt`](chapters/ch14plde.txt) |
| 15 | Aragog | *Aragog* | 357 / 355 | 333 | 63.5% → **74.2%** | 19.2% | [`ch15plde.txt`](chapters/ch15plde.txt) |
| 16 | The Chamber of Secrets | *Die Kammer des Schreckens* | 524 / 505 | 503 | 67.6% → **77.9%** | 12.9% | [`ch16plde.txt`](chapters/ch16plde.txt) |
| 17 | The Heir of Slytherin | *Der Erbe Slytherins* | 505 / 467 | 459 | 66.0% → **69.5%** | 20.3% | [`ch17plde.txt`](chapters/ch17plde.txt) |
| 18 | Dobby's Reward | *Dobbys Belohnung* | 334 / 304 | 314 | 57.8% → **75.8%** | 13.1% | [`ch18plde.txt`](chapters/ch18plde.txt) |

</details>

---

## How It Works

```mermaid
flowchart LR
    A["Raw Books (PL + DE)"] --> B["Chapter Split (get_chapter.py)"]
    B --> C["Sentence Split (spaCy)"]
    C --> D["Embeddings (MiniLM-L12-v2)"]
    D --> E["Adjacent Merges (e_i + e_i+1)"]
    D --> F["1:1 / 1:2 / 2:1 Cosine Matrices"]
    E --> F
    F --> G["CSLS Margin Debiasing"]
    G --> H["Vecalign-style Monotonic DP"]
    H --> I["Interleaved Reader (chapters/chNplde.txt)"]
```

1. **Multilingual Embeddings & Zero-Cost Merged Pairs (`nlp.py`, `algorithms.py`)**: Chapters are segmented with language-specific spaCy models (`pl_core_news_sm`, `de_core_news_sm`, `en_core_web_sm`) and embedded with `paraphrase-multilingual-MiniLM-L12-v2`. Adjacent pairs are combined via L2-normalized vector sums $(e_i + e_{i+1}) / \|e_i + e_{i+1}\|$ to score `1:2` and `2:1` candidates with zero extra model inference.
2. **CSLS Margin Debiasing (`csls_similarity`)**: Raw cosine similarity suffers from *hubness* (short/generic lines scoring high against everything). Subtracting half the mean top-$k$ row and column similarities isolates true translations along the diagonal.
3. **Weighted Monotonic DP (`dp_align` & `fill_in_gaps`)**: A Needleman–Wunsch / Vecalign-style DP maximizes total CSLS score across `1:1`, `1:2`, `2:1`, `1:0`, and `0:1` moves (~115 ms per chapter in pure Python). For very large texts, `use_anchor_gaps=True` locks `O(n log n)` mutual-best-match LIS anchors (`perfect_match`) first and runs `dp_align` locally inside each bounded gap via `fill_in_gaps`.

---

## Bonus: Terminal RSVP Speed Reader (`fast_reader.py`)

Also tucked into the repo is a lightweight **Rapid Serial Visual Presentation (RSVP)** terminal reader that flashes 2-word chunks centered in place at a configurable WPM:

<div align="center">
  <img src="assets/fast-reader-demo.gif" alt="Animated demo of fast_reader.py flashing Polish Harry Potter text at 287 WPM in the terminal" width="84%" />
</div>

```bash
python fast_reader.py --file chapters/ch5pl.txt --wpm 287
```

---

## Quick Start

1. **Install Python dependencies & spaCy language models:**
   ```bash
   pip install torch spacy sentence-transformers tqdm
   bash get_spacy_corpora.sh
   ```
2. **Generate aligned chapters (Chapters 1–18):**
   ```bash
   python main.py
   ```
   Output files are written to `chapters/ch<N>plde.txt`.
3. **Run unit tests:**
   ```bash
   python -m pytest -v
   ```

---

## Project Layout

| Path | Role |
| :--- | :--- |
| [`main.py`](main.py) | Orchestrates chapter loading, CSLS scoring, alignment (`align_sentences`), and interleaved formatting |
| [`algorithms.py`](algorithms.py) | CSLS margin debiasing (`csls_similarity`), merged embeddings, `O(n log n)` LIS anchors (`perfect_match`), local gap alignment (`fill_in_gaps`), and Vecalign-style DP (`dp_align`) |
| [`nlp.py`](nlp.py) | Lazy-loaded spaCy sentence segmentation (`en`, `pl`, `de`) and `MiniLM-L12-v2` embeddings |
| [`get_chapter.py`](get_chapter.py) | Clean chapter extractors for all 18 Polish and German chapters |
| [`fast_reader.py`](fast_reader.py) | Bonus terminal RSVP speed reader with `--file` and `--wpm` flags |
| [`tests/test_alignment.py`](tests/test_alignment.py) | Unit tests covering CSLS, merged embeddings, LIS anchors, DP alignment, gap filling, and chapter boundaries |
| [`get_spacy_corpora.sh`](get_spacy_corpora.sh) | Downloads the required `en`, `pl`, and `de` spaCy pipelines |
| [`chapters/`](chapters/) | All 18 regenerated Polish↔German bilingual chapter files (plus earlier single-language & `de→pl` experiments) |

---

<div align="center">
<sub>Licensed under <a href="LICENSE">GNU GPL v3.0</a> · Built for learning languages through stories you actually want to read.</sub>
</div>
