import re
from functools import lru_cache

import nltk
import pymorphy3

morph = pymorphy3.MorphAnalyzer()
nltk.download("stopwords", quiet=True)
russian_stopwords = set(nltk.corpus.stopwords.words("russian"))

NEG_PARTS    = {"не", "ни"}
INTENSIFIERS = {"очень", "крайне", "слишком", "весьма"}


def preprocess(text: str) -> str:
    """Нижний регистр, удаление не-кириллических символов, нормализация пробелов."""
    text = text.lower()
    text = re.sub(r"[^а-яё\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@lru_cache(maxsize=100_000)
def get_pos(word: str) -> str:
    return morph.parse(word)[0].tag.POS


def extract_pos_bigrams(text: str, max_bigrams: int = 50) -> str:
    """
    Извлекает POS-биграммы: отрицание + прилагательное/глагол
    и интенсификатор + прилагательное.
    """
    tokens = text.split()
    feats = []
    for w1, w2 in zip(tokens, tokens[1:]):
        p2 = get_pos(w2)
        if w1 in NEG_PARTS and p2 in {"ADJF", "VERB"}:
            feats.append(f"PART_{p2}")
        elif w1 in INTENSIFIERS and p2 == "ADJF":
            feats.append("ADV_ADJ")
        if len(feats) >= max_bigrams:
            break
    return " ".join(feats)


# ---------- Детектор структурного спама ----------
_RE_ONLY_DIGITS = re.compile(r"^\d[\d\s]*$")
_RE_ONLY_LATIN  = re.compile(r"^[a-zA-Z\s\d\W]+$")
_RE_REPEAT_CHAR = re.compile(r"(.)\1{5,}")         # 6+ одинаковых подряд
_RE_REPEAT_WORD = re.compile(r"\b(\w+)\b(?:\s+\1){3,}")  # слово 4+ раза подряд
_RE_ONLY_PUNCT  = re.compile(r"^[\W\s]+$")


def is_spam(raw_text: str) -> bool:
    """
    True если текст — структурный мусор (нет смысловой нагрузки).
    Работает с оригинальным текстом ДО preprocess.
    Рекламные/оскорбительные тексты сюда не относятся — их правят вручную.
    """
    t = raw_text.strip()
    if not t or len(t) < 2:
        return True
    if _RE_ONLY_DIGITS.match(t):       # только цифры
        return True
    if len(t) > 3 and _RE_ONLY_LATIN.match(t):  # только латиница без русских слов
        return True
    if _RE_ONLY_PUNCT.match(t):        # только знаки препинания
        return True
    if _RE_REPEAT_CHAR.search(t.lower()):        # аааааа, !!!!!
        return True
    if _RE_REPEAT_WORD.search(t.lower()):        # слово слово слово слово
        return True
    return False
