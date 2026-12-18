"""
Sentiment scoring for news headlines/descriptions.

Simple starting point: a lexicon or pretrained sentiment classifier
(e.g. distilbert finetuned on financial text like FinBERT) scores
each headline, then scores are aggregated per ticker per day.

This is a stub — wire in a real model before relying on it.
"""
import pandas as pd


def score_headlines_stub(news_df: pd.DataFrame) -> pd.DataFrame:
    """
    Placeholder scorer: returns neutral (0.0) sentiment for every
    headline. Replace with a real model, e.g.:

        from transformers import pipeline
        classifier = pipeline("sentiment-analysis",
                               model="ProsusAI/finbert")
        out["sentiment"] = out["title"].apply(
            lambda t: classifier(t)[0]
        )

    then map label -> signed score (positive=+1, negative=-1, neutral=0)
    scaled by the model's confidence.
    """
    out = news_df.copy()
    out["sentiment_score"] = 0.0
    return out


def aggregate_daily_sentiment(scored_news_df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapses per-article scores into one sentiment score per day,
    so it can be joined onto the price feature table by date.
    Expects columns: publishedAt, sentiment_score.
    """
    df = scored_news_df.copy()
    df["date"] = pd.to_datetime(df["publishedAt"]).dt.date
    daily = (
        df.groupby("date")["sentiment_score"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "sentiment_mean", "count": "sentiment_volume"})
        .reset_index()
    )
    daily["date"] = pd.to_datetime(daily["date"])
    return daily
