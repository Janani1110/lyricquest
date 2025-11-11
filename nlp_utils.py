import re
import random
import string
from typing import List, Tuple
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0

import nltk
from nltk.corpus import stopwords

# Auto-download NLTK data if needed
try:
    _ = stopwords.words("english")
except:
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)

EN_STOP = set(stopwords.words("english"))

def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def simple_tokenize(s: str) -> List[str]:
    # lightweight tokenizer: split on whitespace and keep punctuation separate roughly
    s = s.replace("\n", " ")
    tokens = re.findall(r"[A-Za-z0-9']+|[^\w\s]", s, flags=re.UNICODE)
    return tokens

def split_lyrics_lines(lyrics: str) -> List[str]:
    return lyrics.splitlines()

def scramble_words(tokens: List[str], limit: int = 8) -> List[str]:
    # Shuffle up to N non-punctuation tokens; keep punctuation in place where possible
    words_idx = [i for i,t in enumerate(tokens) if re.match(r"[A-Za-z0-9']+$", t)]
    to_scramble = words_idx[:min(limit, len(words_idx))] if limit < len(words_idx) else words_idx
    chosen = set(random.sample(words_idx, k=min(len(words_idx), limit))) if limit < len(words_idx) else set(words_idx)
    out = tokens[:]
    chosen_tokens = [tokens[i] for i in chosen]
    random.shuffle(chosen_tokens)
    for i, idx in enumerate(chosen):
        out[idx] = chosen_tokens[i]
    return out

def scramble_lines(lyrics: str) -> str:
    lines = [l for l in lyrics.splitlines()]
    random.shuffle(lines)
    return "\n".join(lines)

def detect_language_name(text: str) -> str:
    try:
        code = detect(text)
    except:
        code = "unknown"
    # coarse mapping
    mapping = {
        "en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "ml": "Malayalam",
        "bn": "Bengali", "mr": "Marathi", "ur": "Urdu", "gu": "Gujarati", "pa": "Punjabi",
        "kn": "Kannada", "si": "Sinhala", "ne": "Nepali",
    }
    return mapping.get(code, code)

def _tfidf_ranks(text: str, top_k: int = 20) -> List[int]:
    # rank tokens by tf-idf within the document (fallback single-doc trick: char-ngrams)
    # We’ll do token-level tf-idf by faking a corpus of repeated lines
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        lines = [text]
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", stop_words="english")
    X = vectorizer.fit_transform(lines)
    # sum tfidf across lines
    scores = np.asarray(X.sum(axis=0)).ravel()
    terms = np.array(vectorizer.get_feature_names_out())
    # map original tokens back to terms
    toks = simple_tokenize(text)
    tok_terms = [t.lower() for t in toks if re.match(r"\w+", t)]
    # pick top_k unique terms
    top_terms = [t for t,_ in sorted(zip(terms, scores), key=lambda z: z[1], reverse=True)][:top_k]
    # choose positions of tokens whose lower in top_terms
    positions = [i for i,t in enumerate(toks) if t.lower() in top_terms]
    return positions

def pick_cloze_tokens_tfidf(text: str, top_k: int = 20, n_mask: int = 4) -> List[int]:
    positions = _tfidf_ranks(text, top_k=top_k)
    if not positions:
        return []
    # choose n unique positions
    positions = sorted(random.sample(positions, k=min(n_mask, len(positions))))
    return positions

def make_cloze_mask(text: str, mask_positions: List[int]) -> str:
    toks = simple_tokenize(text)
    for i in mask_positions:
        if i < len(toks) and re.match(r"\w+", toks[i]):
            toks[i] = "[____]"
    return " ".join(toks)
