import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from numpy.polynomial.legendre import leggauss


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Bayesian Hidden Market Data Pipeline",
    page_icon="📈",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

html, body, [class*="css"] {
    background-color: #0E1117;
    color: white;
    font-family: 'Arial';
}

h1, h2, h3 {
    color: #4FC3F7;
}

.stMetric {
    background-color: #161B22;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #30363D;
    text-align: center;
}

div[data-testid="metric-container"] {
    background-color: #161B22;
    border: 1px solid #30363D;
    padding: 15px;
    border-radius: 15px;
}

[data-testid="stSidebar"] {
    background-color: #161B22;
}

[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# NUMERICAL ANALYSIS FUNCTIONS
# =========================================================

def gauss_legendre_integrate(func, a, b, n=64):
    nodes, weights = leggauss(n)

    transformed_nodes = 0.5 * (b - a) * nodes + 0.5 * (a + b)
    transformed_weights = 0.5 * (b - a) * weights

    return np.sum(transformed_weights * func(transformed_nodes))


def normal_pdf(x, mu, sigma):
    return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(
        -0.5 * ((x - mu) / sigma) ** 2
    )


def expected_value_gaussian_quadrature(payoff_func, mu, sigma, n=64, width=5):

    a = mu - width * sigma
    b = mu + width * sigma

    integrand = lambda r: payoff_func(r) * normal_pdf(r, mu, sigma)

    return gauss_legendre_integrate(integrand, a, b, n=n)


def compute_quadrature_risk_metrics(df, return_col="Return", n=64):

    returns = df[return_col].dropna()

    mu = returns.mean()
    sigma = returns.std()

    expected_return = expected_value_gaussian_quadrature(
        payoff_func=lambda r: r,
        mu=mu,
        sigma=sigma,
        n=n
    )

    expected_absolute_return = expected_value_gaussian_quadrature(
        payoff_func=lambda r: np.abs(r),
        mu=mu,
        sigma=sigma,
        n=n
    )

    downside_risk = expected_value_gaussian_quadrature(
        payoff_func=lambda r: np.maximum(-r, 0),
        mu=mu,
        sigma=sigma,
        n=n
    )

    expected_squared_return = expected_value_gaussian_quadrature(
        payoff_func=lambda r: r ** 2,
        mu=mu,
        sigma=sigma,
        n=n
    )

    return {
        "mean_return_sample": mu,
        "volatility_sample": sigma,
        "expected_return_quadrature": expected_return,
        "expected_absolute_return_quadrature": expected_absolute_return,
        "downside_risk_quadrature": downside_risk,
        "expected_squared_return_quadrature": expected_squared_return,
        "quadrature_points": n
    }


# =========================================================
# HERO HEADER
# =========================================================

st.markdown("""
# 📈 Bayesian Hidden Market Data Pipeline

### AI + Bayesian Statistics + Financial Intelligence

Built using:
- Python
- SQL
- Streamlit
- Machine Learning
- Bayesian Networks
- Numerical Analysis
""")

st.markdown("---")


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("Dashboard Navigation")

section = st.sidebar.radio(
    "Go To",
    [
        "Market Snapshot",
        "AI Models",
        "Bayesian Regimes",
        "SEC Filings",
        "Bayesian Networks",
        "Numerical Analysis",
        "Project Summary"
    ]
)


# =========================================================
# LOAD MARKET DATA
# =========================================================

try:
    conn = sqlite3.connect("data/market_data.db")
    df = pd.read_sql("SELECT * FROM aapl_data", conn)
    conn.close()

    df["Date"] = pd.to_datetime(df["Date"])

    latest = df.iloc[-1]

except Exception as e:
    st.error("Market data could not be loaded.")
    st.write(e)
    st.stop()


# =========================================================
# MARKET SNAPSHOT
# =========================================================

if section == "Market Snapshot":

    st.header("📊 Latest Market Snapshot")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Latest AAPL Close",
        f"${latest['Close']:.2f}"
    )

    col2.metric(
        "Latest RSI(14)",
        f"{latest['RSI14']:.2f}"
    )

    col3.metric(
        "Latest SPY Return",
        f"{latest['SPY_Return']:.4f}"
    )

    col4.metric(
        "Relative Strength",
        f"{latest['Relative_Strength']:.4f}"
    )

    st.markdown("---")

    # RSI Gauge

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=latest['RSI14'],
        title={'text': "RSI(14)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "cyan"},
            'steps': [
                {'range': [0, 30], 'color': "green"},
                {'range': [30, 70], 'color': "gray"},
                {'range': [70, 100], 'color': "red"}
            ]
        }
    ))

    fig.update_layout(
        paper_bgcolor="#0E1117",
        font={'color': "white"}
    )

    st.plotly_chart(fig, use_container_width=True)

    # Interpretation

    if latest['RSI14'] > 70:
        st.error("⚠️ RSI indicates overbought conditions.")
    elif latest['RSI14'] < 30:
        st.success("✅ RSI indicates oversold conditions.")
    else:
        st.info("ℹ️ RSI is in a neutral zone.")

    st.markdown("---")

    st.subheader("Recent Market Data")

    st.dataframe(
        df[
            [
                "Date",
                "Close",
                "RSI14",
                "SPY_Return",
                "Relative_Strength"
            ]
        ].tail(10),
        use_container_width=True
    )

    # AAPL Chart

    fig_close = px.line(
        df,
        x="Date",
        y="Close",
        title="AAPL Close Price"
    )

    fig_close.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117"
    )

    st.plotly_chart(fig_close, use_container_width=True)

    # Relative Strength Chart

    fig_relative = px.line(
        df,
        x="Date",
        y="Relative_Strength",
        title="Relative Strength vs SPY"
    )

    fig_relative.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117"
    )

    st.plotly_chart(fig_relative, use_container_width=True)


# =========================================================
# AI MODEL SECTION
# =========================================================

elif section == "AI Models":

    st.header("🤖 AI Prediction Models")

    feature_cols = [
        "Return",
        "MA10",
        "MA20",
        "Volatility_5",
        "Volume",
        "RSI14",
        "SPY_Return",
        "Relative_Strength"
    ]

    model_df = df.dropna(subset=feature_cols + ["Target"]).copy()

    X = model_df[feature_cols]
    y = model_df["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        shuffle=False
    )

    # Logistic Regression

    log_model = LogisticRegression(max_iter=1000)

    log_model.fit(X_train, y_train)

    log_pred = log_model.predict(X_test)

    log_accuracy = accuracy_score(y_test, log_pred)

    # Random Forest

    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42
    )

    rf_model.fit(X_train, y_train)

    rf_pred = rf_model.predict(X_test)

    rf_accuracy = accuracy_score(y_test, rf_pred)

    latest_features = pd.DataFrame(
        [latest[feature_cols]],
        columns=feature_cols
    )

    log_prediction = log_model.predict(latest_features)[0]
    rf_prediction = rf_model.predict(latest_features)[0]

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Logistic Regression")

        st.metric(
            "Model Accuracy",
            f"{log_accuracy:.2%}"
        )

        if log_prediction == 1:
            st.success("📈 Prediction: AAPL Up Tomorrow")
        else:
            st.error("📉 Prediction: AAPL Down Tomorrow")

    with col2:

        st.subheader("Random Forest")

        st.metric(
            "Model Accuracy",
            f"{rf_accuracy:.2%}"
        )

        if rf_prediction == 1:
            st.success("📈 Prediction: AAPL Up Tomorrow")
        else:
            st.error("📉 Prediction: AAPL Down Tomorrow")


# =========================================================
# BAYESIAN REGIME SECTION
# =========================================================

elif section == "Bayesian Regimes":

    st.header("🧠 Bayesian Hidden Market Regimes")

    conn = sqlite3.connect("data/market_data.db")

    regimes_df = pd.read_sql(
        "SELECT * FROM bayesian_regimes",
        conn
    )

    conn.close()

    regimes_df["Date"] = pd.to_datetime(regimes_df["Date"])

    latest_regime = regimes_df.sort_values("Date").tail(1).iloc[0]

    def regime_label(regime):

        if regime == 0:
            return "🟢 Bullish"

        elif regime == 1:
            return "🟡 Neutral"

        else:
            return "🔴 High Volatility"

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Current Regime",
        regime_label(latest_regime["Regime"])
    )

    col2.metric(
        "Regime Number",
        int(latest_regime["Regime"])
    )

    col3.metric(
        "Regime Date",
        str(latest_regime["Date"].date())
    )

    fig_regime = px.line(
        regimes_df,
        x="Date",
        y="Regime",
        title="Market Regime History"
    )

    fig_regime.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117"
    )

    st.plotly_chart(fig_regime, use_container_width=True)


# =========================================================
# SEC FILINGS SECTION
# =========================================================

elif section == "SEC Filings":

    st.header("📑 Apple SEC Filing Intelligence")

    conn = sqlite3.connect("data/market_data.db")

    filings_df = pd.read_sql(
        "SELECT * FROM sec_filings",
        conn
    )

    conn.close()

    filings_df["filing_date"] = pd.to_datetime(
        filings_df["filing_date"]
    )

    st.subheader("Recent SEC Filings")

    st.dataframe(
        filings_df.sort_values(
            "filing_date",
            ascending=False
        ).head(10),
        use_container_width=True
    )

    filing_counts = filings_df["form_type"].value_counts()

    fig_filing = px.bar(
        x=filing_counts.index,
        y=filing_counts.values,
        title="SEC Filing Type Counts"
    )

    fig_filing.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117"
    )

    st.plotly_chart(fig_filing, use_container_width=True)


# =========================================================
# BAYESIAN NETWORKS
# =========================================================

elif section == "Bayesian Networks":

    st.header("🔗 Bayesian Network Scenario Analysis")

    conn = sqlite3.connect("data/market_data.db")

    bn_results_df = pd.read_sql(
        "SELECT * FROM bayesian_network_results",
        conn
    )

    conn.close()

    st.dataframe(
        bn_results_df,
        use_container_width=True
    )

    st.info("""
    Bayesian Networks estimate the probability of future market outcomes
    under different market conditions using probabilistic dependency structures.
    """)


# =========================================================
# NUMERICAL ANALYSIS SECTION
# =========================================================

elif section == "Numerical Analysis":

    st.header("📐 Gaussian Quadrature Risk Metrics")

    risk_metrics = compute_quadrature_risk_metrics(
        df,
        return_col="Return"
    )

    st.write("""
    Gaussian quadrature approximates expected financial quantities
    under a probabilistic return distribution.
    """)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Expected Return",
        f"{risk_metrics['expected_return_quadrature']:.4%}"
    )

    col2.metric(
        "Expected Absolute Return",
        f"{risk_metrics['expected_absolute_return_quadrature']:.4%}"
    )

    col3.metric(
        "Downside Risk",
        f"{risk_metrics['downside_risk_quadrature']:.4%}"
    )

    col4.metric(
        "Expected Squared Return",
        f"{risk_metrics['expected_squared_return_quadrature']:.6f}"
    )

    st.markdown("---")

    st.success("""
    This section connects numerical analysis, Bayesian statistics,
    and quantitative finance.
    """)


# =========================================================
# PROJECT SUMMARY
# =========================================================

elif section == "Project Summary":

    st.header("📘 Project Summary")

    st.write("""
    My name is Maahir Shaheed, and this project is a Bayesian Hidden Market Data Pipeline.

    This dashboard combines:
    - Market data
    - SQL databases
    - Machine learning
    - Bayesian hidden market regime analysis
    - Bayesian Networks
    - SEC filing intelligence
    - Numerical analysis using Gaussian quadrature

    The goal is to move beyond simple stock prediction and better understand
    uncertainty and hidden market behavior.
    """)

    st.markdown("---")

    st.markdown("""
    ### 👨‍💻 Built By

    **Maahir Shaheed**  
    UCSB Statistics & Financial Mathematics  
    PSTAT 199 Independent Research  
    Supervised by Dr. Dawn Holmes
    """)
