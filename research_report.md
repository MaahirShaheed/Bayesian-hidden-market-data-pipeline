# Bayesian Hidden Market Data Pipeline

## Project Overview

This project builds a SQL-backed financial intelligence pipeline for Apple Inc. (AAPL). The system combines historical market data, technical indicators, machine learning models, and SEC EDGAR filings to study hidden market behavior.

The goal is not only to predict whether AAPL moves up or down, but also to understand uncertainty, volatility, and hidden information around major financial disclosures.

## Data Sources

This project uses two main data sources:

1. Market data for AAPL and SPY
2. SEC EDGAR filings for Apple Inc.

The market data is used to calculate technical indicators such as returns, moving averages, RSI, volatility, and relative strength against SPY.

The SEC filing data includes Apple 10-K, 10-Q, and 8-K filings. These filings provide official company disclosures that can be connected to market reactions, volatility, and investor uncertainty.

## Current SEC Filing Pipeline

The `sec_filings_pipeline.py` script pulls recent Apple filing metadata from the SEC EDGAR API and stores it in a SQLite database table called `sec_filings`.

The table includes:

- Ticker
- CIK
- Form type
- Filing date
- Report date
- Accession number
- Primary document

## Why This Matters

Financial markets do not only move based on price history. They also react to information, uncertainty, earnings reports, risk disclosures, and major company events.

By combining market data with SEC filing data, this project moves toward modeling hidden market data — information that may not be directly visible from price alone.

## Next Upgrade

The next step is to add Bayesian regime analysis to estimate whether AAPL is in a bullish, bearish, or high-volatility market state.