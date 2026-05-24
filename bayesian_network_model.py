import sqlite3
import pandas as pd
import numpy as np

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.inference import VariableElimination


DB_PATH = "data/market_data.db"


# =========================
# LOAD DATA
# =========================

def load_data():
    conn = sqlite3.connect(DB_PATH)

    market_df = pd.read_sql("SELECT * FROM aapl_data", conn)

    try:
        filings_df = pd.read_sql("SELECT * FROM sec_filings", conn)
    except Exception:
        filings_df = pd.DataFrame()

    conn.close()

    market_df["Date"] = pd.to_datetime(market_df["Date"])

    if not filings_df.empty:
        filings_df["filing_date"] = pd.to_datetime(filings_df["filing_date"])

    return market_df, filings_df


# =========================
# ADD SEC FILING EVENT
# =========================

def add_sec_filing_event(market_df, filings_df):
    """
    Adds a Yes/No variable for whether a trading day is close to an SEC filing date.

    We use a 3-day window because filings may happen after market close,
    on weekends, or near non-trading days.
    """

    market_df = market_df.copy()
    market_df["SEC_Filing_Event"] = "No"

    if filings_df.empty:
        return market_df

    filing_dates = list(filings_df["filing_date"].dt.date)

    def is_near_filing(date):
        date = date.date()

        for filing_date in filing_dates:
            diff = abs((date - filing_date).days)

            if diff <= 3:
                return "Yes"

        return "No"

    market_df["SEC_Filing_Event"] = market_df["Date"].apply(is_near_filing)

    return market_df


# =========================
# DISCRETIZE FEATURES
# =========================

def discretize_features(df):
    """
    Bayesian Networks work better with categories instead of raw continuous numbers.

    We convert:
    RSI14 -> Oversold / Neutral / Overbought
    Volatility_5 -> Low / Medium / High
    Relative_Strength -> Weak / Neutral / Strong
    Target -> Down / Up
    """

    df = df.copy()

    needed_cols = [
        "RSI14",
        "Volatility_5",
        "Relative_Strength",
        "Target",
        "SEC_Filing_Event"
    ]

    df = df.dropna(subset=needed_cols)

    # RSI categories
    def rsi_state(x):
        if x < 30:
            return "Oversold"
        elif x > 70:
            return "Overbought"
        else:
            return "Neutral"

    # Volatility categories using quantiles
    vol_low = df["Volatility_5"].quantile(0.33)
    vol_high = df["Volatility_5"].quantile(0.66)

    def volatility_state(x):
        if x <= vol_low:
            return "Low"
        elif x <= vol_high:
            return "Medium"
        else:
            return "High"

    # Relative strength categories using quantiles
    rs_low = df["Relative_Strength"].quantile(0.33)
    rs_high = df["Relative_Strength"].quantile(0.66)

    def relative_strength_state(x):
        if x <= rs_low:
            return "Weak"
        elif x <= rs_high:
            return "Neutral"
        else:
            return "Strong"

    df["RSI_State"] = df["RSI14"].apply(rsi_state)
    df["Volatility_State"] = df["Volatility_5"].apply(volatility_state)
    df["Relative_Strength_State"] = df["Relative_Strength"].apply(relative_strength_state)

    df["Target_State"] = df["Target"].apply(
        lambda x: "Up" if int(x) == 1 else "Down"
    )

    bn_df = df[
        [
            "RSI_State",
            "Volatility_State",
            "Relative_Strength_State",
            "SEC_Filing_Event",
            "Target_State"
        ]
    ].copy()

    return df, bn_df


# =========================
# BUILD BAYESIAN NETWORK
# =========================

def build_bayesian_network():
    """
    This structure says:

    RSI_State affects Target_State.
    Volatility_State affects Target_State.
    Relative_Strength_State affects Target_State.
    SEC_Filing_Event affects Volatility_State.

    In simple words:

    SEC filings may increase uncertainty.
    RSI, volatility, and relative strength help explain next-day AAPL direction.
    """

    model = DiscreteBayesianNetwork(
        [
            ("RSI_State", "Target_State"),
            ("Volatility_State", "Target_State"),
            ("Relative_Strength_State", "Target_State"),
            ("SEC_Filing_Event", "Volatility_State"),
        ]
    )

    return model


# =========================
# TRAIN BAYESIAN NETWORK
# =========================

def train_bayesian_network(model, bn_df):
    """
    Fit the Bayesian Network.

    Important:
    We use model.fit(bn_df) without manually passing MaximumLikelihoodEstimator.
    This avoids the pgmpy estimator error you got.
    """

    model.fit(bn_df)

    return model


# =========================
# RUN INFERENCE
# =========================

def run_inference(model, bn_df):
    """
    Ask scenario questions like:

    Given high volatility and weak relative strength,
    what is the probability AAPL goes Up or Down?
    """

    inference = VariableElimination(model)

    scenarios = [
        {
            "name": "High Volatility + Weak Relative Strength",
            "evidence": {
                "Volatility_State": "High",
                "Relative_Strength_State": "Weak"
            }
        },
        {
            "name": "Overbought RSI + Strong Relative Strength",
            "evidence": {
                "RSI_State": "Overbought",
                "Relative_Strength_State": "Strong"
            }
        },
        {
            "name": "Neutral RSI + Medium Volatility",
            "evidence": {
                "RSI_State": "Neutral",
                "Volatility_State": "Medium"
            }
        },
        {
            "name": "SEC Filing Event + High Volatility",
            "evidence": {
                "SEC_Filing_Event": "Yes",
                "Volatility_State": "High"
            }
        }
    ]

    results = []

    for scenario in scenarios:
        try:
            query_result = inference.query(
                variables=["Target_State"],
                evidence=scenario["evidence"]
            )

            states = query_result.state_names["Target_State"]
            probabilities = query_result.values

            result = {
                "Scenario": scenario["name"]
            }

            for state, probability in zip(states, probabilities):
                result[f"Probability_{state}"] = float(probability)

            results.append(result)

        except Exception as e:
            result = {
                "Scenario": scenario["name"],
                "Probability_Down": np.nan,
                "Probability_Up": np.nan,
                "Error": str(e)
            }

            results.append(result)

    results_df = pd.DataFrame(results)

    return results_df


# =========================
# SAVE RESULTS
# =========================

def save_results(results_df, bn_df):
    conn = sqlite3.connect(DB_PATH)

    results_df.to_sql(
        "bayesian_network_results",
        conn,
        if_exists="replace",
        index=False
    )

    bn_df.to_sql(
        "bayesian_network_training_data",
        conn,
        if_exists="replace",
        index=False
    )

    conn.close()


# =========================
# MAIN PIPELINE
# =========================

def main():
    market_df, filings_df = load_data()

    market_df = add_sec_filing_event(market_df, filings_df)

    full_df, bn_df = discretize_features(market_df)

    model = build_bayesian_network()

    model = train_bayesian_network(model, bn_df)

    results_df = run_inference(model, bn_df)

    save_results(results_df, bn_df)

    print("Bayesian Network model complete.")
    print()
    print("Training data shape:")
    print(bn_df.shape)
    print()
    print("Training data preview:")
    print(bn_df.head())
    print()
    print("Bayesian Network Inference Results:")
    print(results_df)
    print()
    print("Model edges:")
    print(model.edges())


if __name__ == "__main__":
    main()