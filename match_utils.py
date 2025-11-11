from typing import Tuple, Dict
from rapidfuzz import fuzz

# Try optional semantic similarity (multilingual)
_EMB = None
_TOKENIZER = None

def _ensure_embeddings():
    global _EMB
    if _EMB is None:
        try:
            from sentence_transformers import SentenceTransformer, util
            _EMB = (SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"), util)
        except Exception:
            _EMB = False
    return _EMB

def _semantic_sim(a: str, b: str) -> float:
    emb = _ensure_embeddings()
    if not emb:
        return 0.0
    model, util = emb
    v1 = model.encode(a, convert_to_tensor=True)
    v2 = model.encode(b, convert_to_tensor=True)
    sim = float(util.cos_sim(v1, v2).cpu().item())
    return sim

def score_guess(guess: str, target: str, mode: str) -> Tuple[bool, Dict]:
    g = (guess or "").strip().lower()
    t = (target or "").strip().lower()

    # quick exact pass
    if g == t:
        return True, {"reason": "exact", "semantic_bonus": False}

    # sanitize numbers/variants (e.g., "1" vs "one" handled by fuzz pretty well)
    ratio = fuzz.token_set_ratio(g, t)
    if ratio >= 85:
        return True, {"reason": f"fuzzy~{ratio}", "semantic_bonus": False}

    # semantic (for titles and lines)
    if mode in {"scramble", "cloze", "jumbled", "complete_next"}:
        sim = _semantic_sim(guess, target)
        if sim >= 0.65:
            return True, {"reason": f"semantic~{sim:.2f}", "semantic_bonus": True}

    # language mode: be forgiving (e.g., “english ” vs “eng”)
    if mode == "guess_lang":
        if t.startswith(g) or g.startswith(t):
            return True, {"reason": "prefix", "semantic_bonus": False}
        if fuzz.partial_ratio(g, t) >= 90:
            return True, {"reason": "partial", "semantic_bonus": False}

    return False, {"reason": "no-match", "semantic_bonus": False}
