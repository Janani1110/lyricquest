# Song Lyrics NLP Game (Python)

Play multiple NLP-powered modes:
- Scramble (word-level)
- Cloze (mask TF-IDF-important words)
- Jumbled Lines (reorder in your head)
- Guess the Language
- Complete the Next Line

Fuzzy + semantic matching, hints, scoring & leaderboard, and a Streamlit dashboard.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
cp data/demo_lyrics.csv data/lyrics.csv
python app.py
