import requests
import sqlite3
import pandas as pd


CIK = "0000320193"
TICKER = "AAPL"
DB_PATH = "data/market_data.db"


def get_apple_filings():
    url = f"https://data.sec.gov/submissions/CIK{CIK}.json"

    headers = {
        "User-Agent": "Maahir Shaheed contact@example.com"
    }

    response = requests.get(url, headers=headers)
    response.raise_for_status()

    data = response.json()
    recent = data["filings"]["recent"]

    filings_df = pd.DataFrame({
        "ticker": TICKER,
        "cik": CIK,
        "form_type": recent["form"],
        "filing_date": recent["filingDate"],
        "report_date": recent["reportDate"],
        "accession_number": recent["accessionNumber"],
        "primary_document": recent["primaryDocument"]
    })

    filings_df = filings_df[
        filings_df["form_type"].isin(["10-K", "10-Q", "8-K"])
    ]

    return filings_df


def save_filings_to_sqlite(filings_df):
    conn = sqlite3.connect(DB_PATH)

    filings_df.to_sql(
        "sec_filings",
        conn,
        if_exists="replace",
        index=False
    )

    conn.close()


if __name__ == "__main__":
    filings = get_apple_filings()
    save_filings_to_sqlite(filings)

    print("Apple SEC filings saved to SQLite.")
    print(filings.head())