<div align="center">

# ⚡ parallel_potter

**Turn two published book translations into one sentence-aligned bilingual edition — powered by multilingual embeddings & Bidirectional LIS.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](main.py)
[![spaCy](https://img.shields.io/badge/spaCy-NLP-09A3D5?style=flat-square&logo=spacy&logoColor=white)](nlp.py)
[![Sentence-Transformers](https://img.shields.io/badge/MiniLM--L12--v2-Embeddings-F6C453?style=flat-square)](nlp.py)
[![PyTorch](https://img.shields.io/badge/PyTorch-Cosine_Sim-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](main.py)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-34D399?style=flat-square)](LICENSE)

<br/>

<img src="assets/hero-showcase.png" alt="parallel_potter transforms two separate Polish and German Harry Potter books into a sentence-by-sentence interleaved bilingual edition" width="100%" />

</div>

---

## Why This Exists

Learning a new language by reading a book you already love is one of the most enjoyable ways to build vocabulary — **if** you don't have to stop every ten seconds to look up words. Machine translation ruins literary voice, humor, and idioms.

**`parallel_potter`** takes a different approach: grab **two real human translations** of the same novel (here, *Harry Potter and the Chamber of Secrets* in Polish and German) and automatically weave them together **sentence by sentence**.

That's trickier than zipping line-by-line:
- Translators constantly **split one sentence into two** or merge two into one (Chapter 13 has **444** Polish sentences vs. **433** German sentences).
- Literary idioms diverge wildly (*„krążyć mnóstwo pogłosek”* ↔ *„kochte die Gerüchteküche über”*).
- Even proper names get localized (**Zgredek** ↔ **Dobby**, **Hermiona** ↔ **Hermine**, **Privet Drive** ↔ **Ligusterweg**, **Komnata Tajemnic** ↔ **Kammer des Schreckens**).

By embedding every sentence into a shared multilingual vector space and intersecting forward & reverse **Longest Increasing Subsequences (LIS)**, `parallel_potter` locks onto high-confidence anchors across the entire chapter and groups mismatched spans cleanly — **with zero cumulative drift and zero dropped sentences**.

---

## What It Delivers (Real Verbatim Output)

Every example below is pulled directly from the generated files in [`chapters/`](chapters/):

| Alignment Showcase | Polish (`[pl]` · Known) | German (`[de]` · Learning) | Source |
| :--- | :--- | :--- | :--- |
| **1:1 Literary Idiom** | *Kiedy reszta szkoły powróciła z ferii bożonarodzeniowych, natychmiast zaczęło krążyć mnóstwo pogłosek na temat jej zniknięcia, bo oczywiście wszyscy pomyśleli, że padła ofiarą kolejnej napaści.* | *Als die andern aus den Weihnachtsferien zurückkamen, **kochte die Gerüchteküche über**, denn natürlich glaubten alle, sie wäre angegriffen worden.* | [`ch13plde.txt`](chapters/ch13plde.txt) |
| **Localized Names (*Zgredek ↔ Dobby*)** | *- Harry Potter uwolnił **Zgredka**!<br/>- To wszystko, co mogłem dla ciebie zrobić, **Zgredku** - powiedział Harry, uśmiechając się do niego.* | *»Harry Potter hat **Dobby** befreit!«<br/>»War das Mindeste, was ich tun konnte, **Dobby**«, sagte Harry grinsend.* | [`ch18plde.txt`](chapters/ch18plde.txt) |
| **1:2 Split → Instant Re-Lock** | `14-15` *Dla Panny Granger, (…) profesora Gilderoya Lockharta (…) **Ron spojrzał na Hermionę z niesmakiem.***<br/>`15-16` *- Spisz z tym pod poduszką?* | `14-16` *»An Miss Granger, (…) Professor Gilderoy Lockhart (…)«*<br/>`[de]` ***Ron sah angewidert zu Hermine auf.***<br/>`16-17` *»Mit der Karte unter dem Kissen schläfst du?«* | [`ch13plde.txt`](chapters/ch13plde.txt) |
| **Hogwarts Dialogue (1:1)** | *Ron wyglądał, jakby mu przed chwilą powiedziano, że od jutra ma zamieszkać w **Zakazanym Lesie**.* | *Ron sah aus, als ob man ihm gerade gesagt hätte, er müsse fort und im **Verbotenen Wald** leben.* | [`ch16plde.txt`](chapters/ch16plde.txt) |

<details>
<summary><strong>Peek at the raw interleaved file format</strong> (<code>--</code> exact anchors &amp; <code>~^</code> span blocks from <code>chapters/ch13plde.txt</code>)</summary>

```text
3[pl]:Harry i Ron odwiedzali ją co wieczór.
3[de]:Harry und Ron gingen sie jeden Abend besuchen.
--
4[pl]:Kiedy zaczął się nowy semestr, przynosili jej codziennie książki i tematy prac domowych.
4[de]:Und seit der Unterricht wieder begonnen hatte, brachten sie ihr Tag für Tag die Hausaufgaben mit.
--
...
14-15[pl]:Dla Panny Granger, z życzeniami szybkiego powrotu do zdrowia od jej zatroskanego nauczyciela, profesora Gilderoya Lockharta, kawalera Orderu Merlina Trzeciej Klasy, Honorowego Członka Ligi Obrony przed Czarnymi Mocami i pięciokrotnego laureata Nagrody Czarującego Uśmiechu tygodnika „Czarownica” Ron spojrzał na Hermionę z niesmakiem.
14-16[de]:»An Miss Granger, der ich eine rasche Genesung wünsche, von ihrem besorgten Lehrer, Professor Gilderoy Lockhart, Orden der Merlin dritter Klasse, Ehrenmitglied der Liga zur Verteidigung gegen die dunklen Kräfte und fünfmaliger Gewinner des Charmantestes-Lächeln-Preises der Hexenwoche.«
[de] Ron sah angewidert zu Hermine auf.
~^
15-16[pl]:- Spisz z tym pod poduszką?
16-17[de]:»Mit der Karte unter dem Kissen schläfst du?«
~^
```

- **`--`** marks consecutive 1:1 anchor matches at matching indices.
- **`~^`** marks a span-aligned section (single or multi-sentence) bounded by two Bidirectional LIS anchors, preserving every sentence in reading order.

</details>

---

## Real Alignment Analytics

Measured directly across the generated output files for **Chapters 2–18** (**13,384 sentences** paired across **4,084 blocks**):

<img src="assets/alignment-analytics.png" alt="Real sentence alignment trajectory for Chapter 13 and precision breakdown across Chapters 2 to 18" width="100%" />

<details>
<summary><strong>Browse all 18 generated bilingual chapters</strong> (click any file to read)</summary>

| # | Chapter | German Title | Sentences (PL / DE) | Blocks | Exact 1:1 | ≤ 3 Sentences | File |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :--- |
| 1 | The Worst Birthday | *Ein grässlicher Geburtstag* | 191 / 157\* | 78 | 51.3% | 84.6% | [`ch1plde.txt`](chapters/ch1plde.txt) |
| 2 | Dobby's Warning | *Dobbys Warnung* | 261 / 238 | 136 | 54.4% | 87.5% | [`ch2plde.txt`](chapters/ch2plde.txt) |
| 3 | The Burrow | *Der Fuchsbau* | 376 / 341 | 219 | 61.6% | 89.5% | [`ch3plde.txt`](chapters/ch3plde.txt) |
| 4 | At Flourish and Blotts | *Bei Flourish & Blotts* | 432 / 390 | 258 | 62.8% | 87.2% | [`ch4plde.txt`](chapters/ch4plde.txt) |
| 5 | The Whomping Willow | *Die Peitschende Weide* | 404 / 397 | 255 | 61.2% | 91.8% | [`ch5plde.txt`](chapters/ch5plde.txt) |
| 6 | Gilderoy Lockhart | *Gilderoy Lockhart* | 362 / 380 | 227 | 60.8% | 91.2% | [`ch6plde.txt`](chapters/ch6plde.txt) |
| 7 | Mudbloods and Murmurs | *Die unheimliche Stimme* | 418 / 394 | 250 | 59.2% | 91.6% | [`ch7plde.txt`](chapters/ch7plde.txt) |
| 8 | The Deathday Party | *Die Todestagsfeier* | 344 / 320 | 175 | 48.6% | 84.0% | [`ch8plde.txt`](chapters/ch8plde.txt) |
| 9 | The Writing on the Wall | *Die Schrift an der Wand* | 446 / 400 | 256 | 58.2% | 89.8% | [`ch9plde.txt`](chapters/ch9plde.txt) |
| 10 | The Rogue Bludger | *Der besessene Klatscher* | 430 / 388 | 234 | 53.8% | 90.2% | [`ch10plde.txt`](chapters/ch10plde.txt) |
| 11 | The Duelling Club | *Der Duellierclub* | 481 / 461 | 271 | 56.5% | 90.0% | [`ch11plde.txt`](chapters/ch11plde.txt) |
| 12 | The Polyjuice Potion | *Der Vielsaft-Trank* | 457 / 424 | 273 | 58.2% | 91.6% | [`ch12plde.txt`](chapters/ch12plde.txt) |
| 13 | The Very Secret Diary | *Der sehr geheime Taschenkalender* | 444 / 433 | 269 | 58.4% | 91.4% | [`ch13plde.txt`](chapters/ch13plde.txt) |
| 14 | Cornelius Fudge | *Cornelius Fudge* | 326 / 297 | 206 | 61.2% | **94.7%** | [`ch14plde.txt`](chapters/ch14plde.txt) |
| 15 | Aragog | *Aragog* | 358 / 349 | 230 | 63.5% | 92.2% | [`ch15plde.txt`](chapters/ch15plde.txt) |
| 16 | The Chamber of Secrets | *Die Kammer des Schreckens* | 520 / 499 | 330 | **67.6%** | 93.3% | [`ch16plde.txt`](chapters/ch16plde.txt) |
| 17 | The Heir of Slytherin | *Der Erbe Slytherins* | 500 / 478 | 291 | 66.0% | 90.4% | [`ch17plde.txt`](chapters/ch17plde.txt) |
| 18 | Dobby's Reward | *Dobbys Belohnung* | 334 / 302 | 204 | 57.8% | 93.6% | [`ch18plde.txt`](chapters/ch18plde.txt) |

<sup>\* In `ch1plde.txt`, the aligner skips past 9 sentences of German publisher/ISBN front-matter and cleanly aligns blocks 1–77 (sentences 0–135 PL ↔ 0–157 DE); the German chapter splitter's regex missed the Ch. 1 end boundary, so benchmark totals above are computed strictly over the 17 clean chapters (Ch. 2–18).</sup>

</details>

---

## How It Works

```mermaid
flowchart LR
    A["Raw Books (PL + DE)"] --> B["Chapter Split (get_chapter.py)"]
    B --> C["Sentence Split (spaCy)"]
    C --> D["Multilingual Embeddings (MiniLM-L12-v2)"]
    D --> E["Cosine Similarity Matrix"]
    E --> F["Forward argmax + LIS (DE → PL)"]
    E --> G["Reverse argmax + LIS (PL → DE)"]
    F --> H["Intersection (1:1 Anchors)"]
    G --> H
    H --> I["Interleaved Reader (chapters/chNplde.txt)"]
```

1. **Sentence Embeddings (`nlp.py`)**: Both chapters are segmented with language-specific spaCy models (`pl_core_news_sm`, `de_core_news_sm`, `en_core_web_sm`) and embedded into a shared semantic space with `paraphrase-multilingual-MiniLM-L12-v2`.
2. **Bidirectional LIS Anchors (`algorithms.py`)**: Because a book's narrative moves monotonically forward, taking the `O(n log n)` **Longest Increasing Subsequence** of the best cosine-similarity matches in *both* directions (`PL → DE` and `DE → PL`) and intersecting them filters out false positives and locks reliable 1:1 anchor pairs.
3. **Lossless Gap Grouping (`main.py`)**: Any sentences sitting between two anchors (such as a 1:2 sentence split or rapid-fire dialogue) are emitted together as a bounded span block — preventing the cascading alignment drift that earlier greedy sliding-window approaches suffered from.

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

---

## Project Layout

| Path | Role |
| :--- | :--- |
| [`main.py`](main.py) | Orchestrates chapter loading, similarity matching, and interleaved output formatting |
| [`algorithms.py`](algorithms.py) | CSLS margin debiasing, `O(n log n)` bidirectional LIS anchors (`perfect_match`), local submatrix gap filling (`fill_in_gaps`), and Vecalign-style DP (`dp_align`) |
| [`nlp.py`](nlp.py) | spaCy sentence segmentation (`en`, `pl`, `de`) and `MiniLM-L12-v2` cosine similarity |
| [`get_chapter.py`](get_chapter.py) | Regex chapter extractors for the Polish and German full-book `.txt` files |
| [`fast_reader.py`](fast_reader.py) | Bonus terminal RSVP speed reader with `--file` and `--wpm` flags |
| [`get_spacy_corpora.sh`](get_spacy_corpora.sh) | Downloads the required `en`, `pl`, and `de` spaCy pipelines |
| [`chapters/`](chapters/) | All 18 pre-generated Polish↔German bilingual chapter files (plus earlier single-language & `de→pl` experiments) |

---

<div align="center">
<sub>Licensed under <a href="LICENSE">GNU GPL v3.0</a> · Built for learning languages through stories you actually want to read.</sub>
</div>
