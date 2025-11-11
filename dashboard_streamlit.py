import os
import pandas as pd
import numpy as np
import re
from collections import Counter
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from textblob import TextBlob

DATA_CSV = "data/lyrics.csv"

def basic_stats(df):
    df["length_tokens"] = df["lyrics"].apply(lambda s: len(re.findall(r"\w+", str(s))))
    by_lang = df.groupby("language")["length_tokens"].agg(["count","mean"]).reset_index()
    return by_lang

def sentiment_label(text):
    try:
        p = TextBlob(text).sentiment.polarity
        if p > 0.1: return "positive"
        if p < -0.1: return "negative"
        return "neutral"
    except:
        return "neutral"

def main():
    import streamlit as st
    st.set_page_config(page_title="Lyrics NLP Dashboard", layout="wide")
    st.title("🎛️ Lyrics NLP Statistics")

    if not os.path.exists(DATA_CSV):
        st.error(f"Dataset not found at {DATA_CSV}")
        return
    df = pd.read_csv(DATA_CSV)

    lang_filter = st.selectbox("Language", ["(All)"] + sorted(df["language"].dropna().unique().tolist()))
    sub = df if lang_filter == "(All)" else df[df["language"] == lang_filter]

    st.subheader("Dataset overview")
    st.dataframe(sub[["title","artist","language"]].head(200))

    st.subheader("Most frequent words")
    n = st.slider("Top N", 20, 200, 100)
    text = " ".join(sub["lyrics"].astype(str).tolist())
    words = re.findall(r"[A-Za-z']+", text)
    words = [w.lower() for w in words if len(w) > 2]
    counts = Counter(words).most_common(n)
    freq_df = pd.DataFrame(counts, columns=["word","count"])
    st.bar_chart(freq_df.set_index("word"))

    st.subheader("Word Cloud")
    wc = WordCloud(width=800, height=400).generate(" ".join(words))
    fig = plt.figure(figsize=(10,5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    st.pyplot(fig)

    st.subheader("Average lyric length per language")
    st.dataframe(basic_stats(df))

    st.subheader("Simple sentiment (TextBlob)")
    if st.button("Compute sentiment distribution"):
        sub["sentiment"] = sub["lyrics"].astype(str).apply(sentiment_label)
        st.write(sub["sentiment"].value_counts())
        st.bar_chart(sub["sentiment"].value_counts())

if __name__ == "__main__":
    main()


# streamlit run dashboard_streamlit.py