import sqlite3
import pandas as pd
import numpy as np
from sklearn.mixture import BayesianGaussianMixture


DB_PATH = "data/market_data.db"


def load_market_data():
    """
    Load AAPL market data from the SQLite database.
    """
    conn = sqlite3.connect(DB_PATH)

    # Try the most likely table name first.
    # If your table has a different name, we can adjust this.
    query = "SELECT * FROM aapl_data"

    df = pd.read_sql_query(query, conn)
    conn.close()

    return df


def prepare_regime_features(df):
    """
    Prepare features for Bayesian regime detection.

    We use:
    - Return: daily percentage movement
    - Volatility_5: short-term uncertainty
    - RSI14: momentum / overbought / oversold signal
    - Relative_Strength: AAPL compared to SPY
    """

    df = df.copy()

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])

    feature_cols = [
        "Return",
        "Volatility_5",
        "RSI14",
        "Relative_Strength"
    ]

    model_df = df[["Date"] + feature_cols].dropna()

    X = model_df[feature_cols]

    return model_df, X


def fit_bayesian_regime_model(X, n_regimes=3):
    """
    Fit a Bayesian Gaussian Mixture Model.

    This model tries to find hidden market regimes based on the data.

    Possible regimes:
    - bullish / stable
    - bearish / weak
    - high-volatility / uncertain
    """

    model = BayesianGaussianMixture(
        n_components=n_regimes,
        covariance_type="full",
        random_state=42
    )

    model.fit(X)

    return model


def label_regimes(model_df):
    """
    Give simple names to the regimes based on average return and volatility.
    """

    regime_summary = model_df.groupby("Regime").agg({
        "Return": "mean",
        "Volatility_5": "mean",
        "RSI14": "mean",
        "Relative_Strength": "mean"
    })

    regime_names = {}

    highest_return_regime = regime_summary["Return"].idxmax()
    highest_vol_regime = regime_summary["Volatility_5"].idxmax()
    lowest_return_regime = regime_summary["Return"].idxmin()

    for regime in regime_summary.index:
        if regime == highest_vol_regime:
            regime_names[regime] = "High-Volatility / Uncertain"
        elif regime == highest_return_regime:
            regime_names[regime] = "Bullish / Strong"
        elif regime == lowest_return_regime:
            regime_names[regime] = "Bearish / Weak"
        else:
            regime_names[regime] = "Neutral / Mixed"

    model_df["Regime_Label"] = model_df["Regime"].map(regime_names)

    return model_df, regime_summary, regime_names


def run_bayesian_regime_pipeline():
    """
    Full pipeline:
    1. Load market data
    2. Prepare features
    3. Fit Bayesian regime model
    4. Predict hidden regimes
    5. Save results back to SQLite
    """

    df = load_market_data()
    model_df, X = prepare_regime_features(df)

    model = fit_bayesian_regime_model(X)

    model_df["Regime"] = model.predict(X)

    probabilities = model.predict_proba(X)

    for i in range(probabilities.shape[1]):
        model_df[f"Regime_{i}_Probability"] = probabilities[:, i]

    model_df, regime_summary, regime_names = label_regimes(model_df)

    conn = sqlite3.connect(DB_PATH)

    model_df.to_sql(
        "bayesian_regimes",
        conn,
        if_exists="replace",
        index=False
    )

    conn.close()

    print("Bayesian regime analysis complete.")
    print()
    print("Regime Summary:")
    print(regime_summary)
    print()
    print("Regime Names:")
    print(regime_names)
    print()
    print("Latest Market Regime:")
    latest = model_df.sort_values("Date").tail(1)
    print(latest[["Date", "Regime", "Regime_Label"]])


if __name__ == "__main__":
    run_bayesian_regime_pipeline()