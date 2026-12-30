import re

GERMAN_CHAPTER_TITLES = [
    "Ein grässlicher Geburtstag",
    "Dobbys Warnung",
    "Der Fuchsbau",
    "Bei Flourish & Blotts",
    "Die Peitschende Weide",
    "Gilderoy Lockhart",
    "Die unheimliche Stimme",
    "Die Todestagsfeier",
    "Die Schrift an der Wand",
    "Der besessene Klatscher",
    "Der Duellierclub",
    "Der Vielsaft-Trank",
    "Der sehr geheime Taschenkalender",
    "Cornelius Fudge",
    "Aragog",
    "Die Kammer des Schreckens",
    "Der Erbe Slytherins",
    "Dobbys Belohnung",
]


def get_polish_chapter(n: int) -> str:
    with open("harry-potter-2-pl.txt", "r", encoding="utf-8") as fh:
        pl_book = fh.read()
    chapters = [
        chapter.strip()
        for chapter in re.split(r"(?:^|\d*\n\n)(?=ROZDZIAŁ\s)", pl_book)
        if chapter.strip()
    ]
    if not 1 <= n <= len(chapters):
        raise ValueError(f"Polish chapter {n} out of range (1..{len(chapters)})")
    return chapters[n - 1]


def get_german_chapter(n: int) -> str:
    if not 1 <= n <= len(GERMAN_CHAPTER_TITLES):
        raise ValueError(
            f"German chapter {n} out of range (1..{len(GERMAN_CHAPTER_TITLES)})"
        )

    with open("harry-potter-2-de.txt", "r", encoding="utf-8") as fh:
        de_book = fh.read()

    # Unnumbered front-matter pages lack digits before "\n\n\f", so make digits optional.
    pages = [page for page in re.split(r"(?:\d+)?\n\n\f", de_book) if page.strip()]

    target_title = GERMAN_CHAPTER_TITLES[n - 1]
    next_title = GERMAN_CHAPTER_TITLES[n] if n < len(GERMAN_CHAPTER_TITLES) else None

    first_page, last_page = None, None
    for i, page in enumerate(pages):
        if first_page is None and page.startswith(target_title):
            first_page = i
            if next_title is None:
                last_page = len(pages)
                break
        elif first_page is not None and next_title is not None and page.startswith(next_title):
            last_page = i
            break

    if first_page is None or last_page is None:
        raise ValueError(f"Could not locate boundaries for German chapter {n} ({target_title!r})")

    print(n, target_title, first_page, last_page)
    return "\n".join(pages[first_page:last_page])


if __name__ == "__main__":
    print(get_polish_chapter(7))
