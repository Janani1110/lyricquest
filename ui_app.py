# ui_app.py
import os
import random
import pandas as pd
import streamlit as st

from nlp_utils import (
    simple_tokenize, scramble_words,
    pick_cloze_tokens_tfidf, split_lyrics_lines
)
from match_utils import score_guess

# ------------------------------------------------
st.set_page_config(page_title="🎵 Lyrics NLP Game", layout="centered")
# ------------------------------------------------

SCORES_CSV = "scores.csv"
DATA_CSV = "data/lyrics.csv"

DEFAULT_LANGUAGE_FILTER = "English"

BASE_POINTS = {
    "scramble": 20,
    "cloze": 25,
    "jumbled": 25,
    "guess_lang": 15,
    "complete_next": 35
}
HINT_PENALTY = 5
EXTRA_BONUS = 10

# ---------------- Dataset ----------------
@st.cache_data
def load_dataset(path, language_filter=None):
    df = pd.read_csv(path)
    df["lyrics"] = df["lyrics"].astype(str)
    if language_filter:
        df = df[df["language"].str.lower() == language_filter.lower()]
    return df.dropna(subset=["lyrics"]).reset_index(drop=True)

df = load_dataset(DATA_CSV, language_filter=DEFAULT_LANGUAGE_FILTER)

# ---------------- Leaderboard ----------------
def load_leaderboard():
    if os.path.exists(SCORES_CSV):
        return pd.read_csv(SCORES_CSV)
    return pd.DataFrame(columns=["username", "score"])

def save_leaderboard(df):
    df.to_csv(SCORES_CSV, index=False)

def update_scores(username, session_points):
    lb = load_leaderboard()
    if username in set(lb["username"]):
        lb.loc[lb["username"] == username, "score"] += session_points
    else:
        lb.loc[len(lb)] = [username, session_points]
    lb = lb.sort_values("score", ascending=False)
    save_leaderboard(lb)
    return lb

# ---------------- Helpers ----------------
def rhyme_hint(lyrics):
    lines = [l.strip() for l in lyrics.splitlines() if l.strip()]
    if not lines:
        return ""
    return lines[-1].split()[-1].strip(".,!?;:'\"()[]").lower()

def new_song_reset():
    st.session_state.current_song = df.sample(1).iloc[0].to_dict()
    st.session_state.hint_used = 0
    st.session_state.scramble_cache = None
    st.session_state.cloze_masked = None
    st.session_state.cloze_blanks = None
    st.session_state.jumbled_cache = None
    st.session_state.nextline_index = None
    st.session_state.last_earned = 0
    st.session_state.form_inputs = {}

# ---------------- Session State init ----------------
if "state" not in st.session_state:
    st.session_state.state = "welcome"
if "username" not in st.session_state:
    st.session_state.username = ""
if "score" not in st.session_state:
    st.session_state.score = 0
if "current_song" not in st.session_state:
    new_song_reset()
if "mode" not in st.session_state:
    st.session_state.mode = None
if "hint_used" not in st.session_state:
    st.session_state.hint_used = 0
if "last_earned" not in st.session_state:
    st.session_state.last_earned = 0
if "form_inputs" not in st.session_state:
    st.session_state.form_inputs = {}

# ---------------- Sidebar ----------------
st.sidebar.header("📊 Score & Leaderboard")
st.sidebar.write(f"**Score:** {st.session_state.score}")

st.sidebar.header("🏆 Leaderboard")
lb = load_leaderboard()
if not lb.empty:
    st.sidebar.table(lb.head(10))
else:
    st.sidebar.write("No scores yet. Play to add your score!")

# ---------------- Main App Flow ----------------

# WELCOME
if st.session_state.state == "welcome":
    st.title("🎶 Welcome to the Lyrics NLP Game!")
    st.markdown(
        """
        Test your lyric knowledge with fun NLP-powered challenges! 🎤  

        **Scoring (base points):**
        - Scramble words: **20 pts**  
        - Cloze (fill blanks): **25 pts**  
        - Jumbled lines: **25 pts**  
        - Guess language: **15 pts**  
        - Complete next line: **35 pts**

        **Hints (each costs -5 pts):**
        - **Language** → Tells you the language of the song  
        - **Artist** → Reveals the artist  
        - **Masked Title** → Shows part of the title with blanks  
        - **Rhyme** → Reveals a rhyming word from the end  

        **Bonus:** +10 pts if you correctly guess the song title 🎶  

        👉 The question will **not change** until you press **Check Answer**.
        """
    )

    st.subheader("Enter your name to begin:")
    st.session_state.username = st.text_input("Your name:", value=st.session_state.username)

    if not st.session_state.username:
        st.warning("Please enter your name to start.")
    else:
        if st.button("▶️ Play"):
            st.session_state.state = "mode_select"
            st.rerun()

# MODE SELECTION
elif st.session_state.state == "mode_select":
    st.title(f"🎮 Hi {st.session_state.username}, choose your game mode")
    st.write("Pick one of the modes below and press **Start Game**.")
    choice = st.radio("Game mode:", options=list(BASE_POINTS.keys()), index=0, key="mode_choice")
    if st.button("Start Game"):
        st.session_state.mode = choice
        new_song_reset()
        st.session_state.state = "playing"
        st.rerun()

# PLAYING
elif st.session_state.state == "playing":
    item = st.session_state.current_song
    title, artist, language, lyrics = item["title"], item["artist"], item["language"], item["lyrics"]
    mode = st.session_state.mode
    base = BASE_POINTS[mode]
    earned = 0

    st.subheader(f"🎵 Mode: {mode.capitalize()}")

    # ---- Hints
    st.markdown("### 💡 Need a hint?")
    col1, col2, col3, col4 = st.columns(4)
    if col1.button("Language"):
        st.info(f"Hint: Language is {language}")
        st.session_state.hint_used += 1
    if col2.button("Artist"):
        st.info(f"Hint: Artist is {artist}")
        st.session_state.hint_used += 1
    if col3.button("Masked Title"):
        parts = title.split()
        if len(parts) > 1:
            hide_i = random.randint(0, len(parts) - 1)
            parts[hide_i] = "[____]"
            st.info("Hint: " + " ".join(parts))
        else:
            st.info("Hint: " + title[0] + "...")
        st.session_state.hint_used += 1
    if col4.button("Rhyme"):
        st.info(f"Hint: Rhyme word → {rhyme_hint(lyrics)}")
        st.session_state.hint_used += 1

    # ---- Modes
    if mode == "scramble":
        if st.session_state.scramble_cache is None:
            st.session_state.scramble_cache = scramble_words(simple_tokenize(lyrics), limit=10)
        st.info(" ".join(st.session_state.scramble_cache))
        user_lyrics = st.text_input("Unscramble the lyrics:", key="scramble_lyrics")
        guess_title = st.text_input("Bonus: Guess the TITLE?", key="scramble_title")
        if st.button("Check Answer"):
            ok, _ = score_guess(user_lyrics, lyrics, "scramble")
            earned = base if ok else 0
            if guess_title:
                ok_t, _ = score_guess(guess_title, title, "scramble")
                if ok_t: earned += EXTRA_BONUS
            earned = max(earned - st.session_state.hint_used * HINT_PENALTY, 0)
            st.session_state.score += earned
            st.session_state.last_earned = earned
            st.session_state.state = "result"
            st.rerun()

    elif mode == "cloze":
        if st.session_state.cloze_masked is None:
            tokens = simple_tokenize(lyrics)
            mask_positions = pick_cloze_tokens_tfidf(lyrics, top_k=10, n_mask=3)
            blanks = [tokens[i] for i in mask_positions if i < len(tokens)]
            masked = " ".join(
                ["[____]" if i in mask_positions else tok for i, tok in enumerate(tokens)]
            )
            st.session_state.cloze_masked = masked
            st.session_state.cloze_blanks = blanks
        st.info(st.session_state.cloze_masked)
        user_fill = st.text_input("Fill the blanks (space separated):", key="cloze_input")
        guess_title = st.text_input("Bonus: Guess the TITLE?", key="cloze_title")
        if st.button("Check Answer"):
            ok, _ = score_guess(user_fill, " ".join(st.session_state.cloze_blanks), "cloze")
            earned = base if ok else 0
            if guess_title:
                ok_t, _ = score_guess(guess_title, title, "cloze")
                if ok_t: earned += EXTRA_BONUS
            earned = max(earned - st.session_state.hint_used * HINT_PENALTY, 0)
            st.session_state.score += earned
            st.session_state.last_earned = earned
            st.session_state.state = "result"
            st.rerun()

    elif mode == "jumbled":
        if st.session_state.jumbled_cache is None:
            lines = split_lyrics_lines(lyrics)
            st.session_state.jumbled_cache = random.sample(lines, len(lines))
        for i, l in enumerate(st.session_state.jumbled_cache, 1):
            st.write(f"{i}. {l}")
        seq_guess = st.text_input("Enter correct order (e.g., 2 1 3 ...):", key="jumbled_input")
        if st.button("Check Answer"):
            try:
                seq = [int(x) for x in seq_guess.split()]
                ordered = [st.session_state.jumbled_cache[i - 1] for i in seq]
            except:
                ordered = []
            if ordered == split_lyrics_lines(lyrics):
                earned = base
                st.success("✅ Correct order!")
            else:
                st.error("❌ Wrong order.")
            earned = max(earned - st.session_state.hint_used * HINT_PENALTY, 0)
            st.session_state.score += earned
            st.session_state.last_earned = earned
            st.session_state.state = "result"
            st.rerun()

    elif mode == "guess_lang":
        snippet = "\n".join(split_lyrics_lines(lyrics)[:3])
        st.code(snippet)
        guess_lang = st.text_input("Your guess for language:", key="lang_input")
        if st.button("Check Answer"):
            if guess_lang.lower() == language.lower():
                earned = base
                st.success("✅ Correct!")
            else:
                st.error(f"❌ Wrong. Correct: {language}")
            earned = max(earned - st.session_state.hint_used * HINT_PENALTY, 0)
            st.session_state.score += earned
            st.session_state.last_earned = earned
            st.session_state.state = "result"
            st.rerun()

    elif mode == "complete_next":
        lines = split_lyrics_lines(lyrics)
        if len(lines) >= 2:
            if st.session_state.nextline_index is None:
                st.session_state.nextline_index = random.randint(0, len(lines) - 2)
            i = st.session_state.nextline_index
            st.info(f"Prev line: {lines[i]}")
            guess_line = st.text_input("Next line?", key="nextline_input")
            if st.button("Check Answer"):
                if guess_line.strip().lower() == lines[i + 1].strip().lower():
                    earned = base
                    st.success("✅ Correct!")
                else:
                    st.error(f"❌ Correct line: {lines[i + 1]}")
                earned = max(earned - st.session_state.hint_used * HINT_PENALTY, 0)
                st.session_state.score += earned
                st.session_state.last_earned = earned
                st.session_state.state = "result"
                st.rerun()
        else:
            st.warning("Too few lines. Skipped.")

# RESULT
elif st.session_state.state == "result":
    st.success(f"✅ You earned {st.session_state.last_earned} points this round!")
    st.write(f"Total Score: {st.session_state.score}")

    col1, col2, col3 = st.columns(3)
    if col1.button("▶️ Continue Same Mode"):
        new_song_reset()
        st.session_state.state = "playing"
        st.rerun()
    if col2.button("🔄 Change Mode"):
        st.session_state.state = "mode_select"
        st.rerun()
    if col3.button("🛑 End Game"):
        st.session_state.state = "end"
        st.rerun()

# END GAME
elif st.session_state.state == "end":
    st.title("🎉 Game Over!")
    st.success(f"Final Score: {st.session_state.score}")
    update_scores(st.session_state.username, st.session_state.score)
    if st.button("Start Again"):
        st.session_state.score = 0
        st.session_state.state = "welcome"
        st.rerun()
