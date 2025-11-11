import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # hide INFO & WARNING logs

import sys
import csv
import random
import textwrap
from pathlib import Path
from typing import List, Dict, Tuple

import pandas as pd
from tqdm import tqdm

from nlp_utils import (
    normalize_text, simple_tokenize, scramble_words, scramble_lines,
    make_cloze_mask, detect_language_name, pick_cloze_tokens_tfidf,
    split_lyrics_lines
)
from match_utils import score_guess

SCORES_CSV = "scores.csv"
DATA_CSV = "data/lyrics.csv"

# -----------------------------
# Configurable gameplay options
# -----------------------------
ROUNDS = 5
DEFAULT_LANGUAGE_FILTER = "English"   # Change/remove to allow all languages
DIFFICULTY_LEVELS = ["easy", "medium", "hard", "extreme"]

# Scoring weights
BASE_POINTS = {
    "scramble": 20,
    "cloze": 25,
    "jumbled": 25,
    "guess_lang": 15,
    "complete_next": 35
}
HINT_PENALTY = 5   # per hint used
EXTRA_BONUS = 10   # bonus for optional title guess
EMBEDDING_BONUS = 2  # small bonus if semantic match passes


def load_dataset(path: str, language_filter: str = None) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"[ERROR] Could not find dataset at {path}. Please place your CSV there.")
        sys.exit(1)
    df = pd.read_csv(path)
    required = {"title", "artist", "language", "lyrics"}
    missing = required - set(df.columns)
    if missing:
        print(f"[ERROR] Missing required columns in dataset: {missing}")
        sys.exit(1)
    df["lyrics"] = df["lyrics"].astype(str)
    if language_filter:
        df = df[df["language"].str.lower() == language_filter.lower()]
    df = df.dropna(subset=["lyrics"]).reset_index(drop=True)
    if df.empty:
        print("[ERROR] Dataset is empty after filtering. Check language filter or CSV contents.")
        sys.exit(1)
    return df


def choose_round_items(df: pd.DataFrame, rounds: int) -> List[Dict]:
    idxs = random.sample(range(len(df)), k=min(rounds, len(df)))
    rows = df.iloc[idxs]
    return rows.to_dict(orient="records")


def get_difficulty(round_num: int) -> str:
    step = min(round_num, len(DIFFICULTY_LEVELS)) - 1
    return DIFFICULTY_LEVELS[step]


def print_header():
    print("="*68)
    print("🎵  Song Lyrics NLP Game".center(68))
    print("="*68)
    print("Modes: [1] Scramble  [2] Cloze (Mask)  [3] Jumbled Lines  [4] Guess Language  [5] Complete Next Line")
    print("Type number to pick mode each round, or press ENTER for random.\n")


def show_menu_get_mode() -> str:
    modes = ["scramble", "cloze", "jumbled", "guess_lang", "complete_next"]
    choice = input("Pick a mode [1-5] or ENTER for random: ").strip()
    if choice in {"1","2","3","4","5"}:
        return modes[int(choice)-1]
    return random.choice(modes)


def hint_menu() -> str:
    print("\nNeed a hint?")
    print("[1] Language")
    print("[2] Artist")
    print("[3] Masked Title")
    print("[4] Rhyme (last-word hint)")
    print("[ENTER] No hint")
    return input("Choose a hint: ").strip()


def rhyme_hint(lyrics: str) -> str:
    lines = [l.strip() for l in lyrics.splitlines() if l.strip()]
    if not lines:
        return ""
    last = lines[-1].split()[-1]
    return last.lower().strip(".,!?;:'\"()[]")


def play_round(item: Dict, round_num: int) -> Tuple[int, int, bool]:
    """
    Returns: earned_points, max_points, correct?
    """
    title = item["title"]
    artist = item["artist"]
    language = item["language"]
    lyrics = item["lyrics"]

    difficulty = get_difficulty(round_num)
    mode = show_menu_get_mode()

    if difficulty == "easy":
        n_words_mask = 2
        scramble_n = 4
        mask_top_k = 5
    elif difficulty == "medium":
        n_words_mask = 4
        scramble_n = 8
        mask_top_k = 10
    elif difficulty == "hard":
        n_words_mask = 6
        scramble_n = 12
        mask_top_k = 15
    else:
        n_words_mask = 8
        scramble_n = 999
        mask_top_k = 20

    print("\n" + "-"*68)
    print(f"Round {round_num} — Difficulty: {difficulty.upper()}  — Mode: {mode.replace('_',' ').title()}")
    print("-"*68)

    hint_used = 0
    base = BASE_POINTS[mode]
    max_points = base

    # ---------------- SCRAMBLE MODE ----------------
    if mode == "scramble":
        tokens = simple_tokenize(lyrics)
        scrambled = scramble_words(tokens, limit=scramble_n)
        shown = " ".join(scrambled)
        print("\nUnscramble the lyrics:\n")
        print(textwrap.fill(shown, width=90))

        user_lyrics = input("\nType the unscrambled lyrics (or press ENTER to skip): ").strip()
        ok, detail = score_guess(user_lyrics, lyrics, "scramble")
        earned = max(base - hint_used * HINT_PENALTY, 0)
        if ok:
            print("✅ Correct unscramble!")
        else:
            print("❌ Not exact unscramble. Carrying on...")

        # Extra: Guess the title
        guess_title = input("\n(Optional) Guess the song TITLE for bonus points: ").strip()
        if guess_title:
            ok_title, _ = score_guess(guess_title, title, "scramble")
            if ok_title:
                print("✅ Title correct! Bonus awarded.")
                earned += EXTRA_BONUS
            else:
                print(f"❌ Wrong title. Correct was → {title}")

        return earned, base + EXTRA_BONUS, ok

    # ---------------- CLOZE MODE ----------------
    elif mode == "cloze":
        tokens = simple_tokenize(lyrics)
        mask_positions = pick_cloze_tokens_tfidf(lyrics, top_k=mask_top_k, n_mask=n_words_mask)

        # Get the target blanks properly
        target_blanks = [tokens[i] for i in mask_positions if i < len(tokens)]
        masked_tokens = [
            "[____]" if i in mask_positions else tok
            for i, tok in enumerate(tokens)
        ]
        masked = " ".join(masked_tokens)

        print("\nFill in the blanks:\n")
        print(textwrap.fill(masked, width=90))

        user_fill = input("\nYour guess for missing words (space-separated): ").strip().split()
        correct_answer = " ".join(target_blanks)
        guess_str = " ".join(user_fill)

        ok, detail = score_guess(guess_str, correct_answer, "cloze")
        earned = max(base - hint_used * HINT_PENALTY, 0)

        if ok:
            print("✅ Blanks filled correctly!")
        else:
            print(f"❌ Wrong. Correct blanks were: {correct_answer}")

        # Extra: Guess title
        guess_title = input("\n(Optional) Guess the TITLE for bonus points: ").strip()
        if guess_title:
            ok_title, _ = score_guess(guess_title, title, "cloze")
            if ok_title:
                print("✅ Title correct! Bonus awarded.")
                earned += EXTRA_BONUS
            else:
                print(f"❌ Wrong title. Correct was → {title}")

        return earned, base + EXTRA_BONUS, ok

    # ---------------- JUMBLED MODE ----------------
    elif mode == "jumbled":
        lines = [l.strip() for l in lyrics.splitlines() if l.strip()]
        jumbled = random.sample(lines, len(lines))

        print("\nReorder the lyric lines by entering sequence of numbers:\n")
        for idx, line in enumerate(jumbled, 1):
            print(f"{idx}. {line}")

        seq_input = input("\nEnter correct sequence (e.g., 2 1 3 4): ").strip().split()
        try:
            seq = [int(x) for x in seq_input]
            ordered_guess = [jumbled[i-1] for i in seq]
        except Exception:
            ordered_guess = []

        if ordered_guess == lines:
            print("✅ Correct order!")
            return base, base, True
        else:
            print("❌ Wrong order.")
            print("\nCorrect order was:\n")
            for line in lines:
                print(line)
            return 0, base, False

    # ---------------- GUESS LANGUAGE ----------------
    elif mode == "guess_lang":
        snippet = "\n".join(split_lyrics_lines(lyrics)[:3])
        print("\nGuess the LANGUAGE from this snippet (e.g., English, Hindi, Tamil):\n")
        print(textwrap.fill(snippet, width=90))
        target_answer = language

    # ---------------- COMPLETE NEXT ----------------
    else:
        lines = [l for l in split_lyrics_lines(lyrics) if l.strip()]
        if len(lines) < 2:
            tokens = simple_tokenize(lyrics)
            scrambled = scramble_words(tokens, limit=scramble_n)
            shown = " ".join(scrambled)
            print("\n[Fallback to Scramble due to short lyric]")
            print(textwrap.fill(shown, width=90))
            target_answer = title
            mode = "scramble"
        else:
            i = random.randint(0, len(lines)-2)
            print("\nComplete the NEXT line:\n")
            print(f"Prev line: {lines[i]}")
            target_answer = lines[i+1]

    # Hints
    while True:
        h = hint_menu()
        if h == "1":
            print(f"Hint: Language is {language}.")
            hint_used += 1
        elif h == "2":
            print(f"Hint: Artist is {artist}.")
            hint_used += 1
        elif h == "3":
            masked_title = title
            if len(title.split()) > 1:
                parts = title.split()
                hide_i = random.randint(0, len(parts)-1)
                parts[hide_i] = "[____]"
                masked_title = " ".join(parts)
            print(f"Hint: Title like → {masked_title}")
            hint_used += 1
        elif h == "4":
            print(f"Hint: Rhyme (last word): {rhyme_hint(lyrics)}")
            hint_used += 1
        else:
            break

    guess = input("\nYour guess: ").strip()
    ok, detail = score_guess(guess, target_answer, mode)
    earned = max(base - hint_used * HINT_PENALTY, 0)
    if ok and detail.get("semantic_bonus", False):
        earned += EMBEDDING_BONUS

    if ok:
        print("✅ Correct!", f"(match: {detail['reason']})")
    else:
        print("❌ Not quite.")
        print(f"Correct answer was → {target_answer}")

    return earned, base, ok


def update_scores(username: str, session_points: int):
    if not os.path.exists(SCORES_CSV):
        with open(SCORES_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["username","score"])
    df = pd.read_csv(SCORES_CSV)
    if username in set(df["username"]):
        df.loc[df["username"] == username, "score"] += session_points
    else:
        df.loc[len(df)] = [username, session_points]
    df = df.sort_values("score", ascending=False)
    df.to_csv(SCORES_CSV, index=False)
    print(f"\n🏆 Session points added: {session_points}. Leaderboard saved to {SCORES_CSV}.")


def main():
    print_header()
    username = input("Enter a username for the leaderboard: ").strip() or "player"
    df = load_dataset(DATA_CSV, language_filter=DEFAULT_LANGUAGE_FILTER)
    selected = choose_round_items(df, ROUNDS)

    total_earned, total_max, corrects = 0, 0, 0
    for r, item in enumerate(selected, start=1):
        earned, base, ok = play_round(item, r)
        total_earned += earned
        total_max += base
        corrects += int(ok)

    acc = (corrects / len(selected)) * 100
    print("\n" + "="*68)
    print(f"🎉 Finished!  Score: {total_earned}/{total_max}   Accuracy: {acc:.1f}%")
    print("="*68)

    update_scores(username, total_earned)


if __name__ == "__main__":
    random.seed()
    main()
