from typing import Dict, List, Optional

import spacy
from sentence_transformers import SentenceTransformer, util

_SPACY_MODELS = {
    "en": "en_core_web_sm",
    "pl": "pl_core_news_sm",
    "de": "de_core_news_sm",
}
_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

_nlp_cache: Dict[str, object] = {}
_sentence_transformer: Optional[SentenceTransformer] = None


def _get_spacy(lang: str):
    if lang not in _nlp_cache:
        if lang not in _SPACY_MODELS:
            raise ValueError(f"Unsupported language {lang!r}; expected one of {list(_SPACY_MODELS)}")
        _nlp_cache[lang] = spacy.load(_SPACY_MODELS[lang])
    return _nlp_cache[lang]


def _get_sentence_transformer() -> SentenceTransformer:
    global _sentence_transformer
    if _sentence_transformer is None:
        _sentence_transformer = SentenceTransformer(_MODEL_NAME)
    return _sentence_transformer


def split_to_sentences(text: str, lang: str) -> List[str]:
    doc = _get_spacy(lang)(text)
    return list(map(str, doc.sents))


def compare_embeddings(emb1, emb2):
    """Return cosine similarity matrix of shape [len(emb1), len(emb2)]."""
    return util.cos_sim(emb1, emb2)


def get_embeddings(texts: List[str]):
    return _get_sentence_transformer().encode(texts, convert_to_tensor=True)
