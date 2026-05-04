import os
import pandas as pd
import numpy as np
import nasdaqdatalink as ndl
import arcticdb as adb
import time


# CONFIG
ndl.ApiConfig.api_key = "Your-API-Key"

START = "2000-01-01"
END   = "2026-02-15"

ARCTIC_URI = "lmdb://./database/arctic"

STOCK_LIBRARY = "fingan_stocks"
ETF_LIBRARY   = "fingan_etfs"

CHUNK_SIZE           = 50
RETRY_ATTEMPTS       = 3
DELAY_BETWEEN_CHUNKS = 0.5


SECTOR_ETFS = [ "XLY", "XLP", "XLE", "XLF", "XLV", "XLI", "XLK", "XLB", "XLU"]



# INIT ARCTIC
def init_arctic():
    db_path = ARCTIC_URI.replace("lmdb://", "")
    if not os.path.exists(db_path):
        print(f"Creating ArcticDB at: {db_path}")
        os.makedirs(db_path, exist_ok=True)
    return adb.Arctic(ARCTIC_URI)


ac = init_arctic()

if STOCK_LIBRARY not in ac.list_libraries():
    ac.create_library(STOCK_LIBRARY)

if ETF_LIBRARY not in ac.list_libraries():
    ac.create_library(ETF_LIBRARY)

stock_lib = ac[STOCK_LIBRARY]
etf_lib   = ac[ETF_LIBRARY]



# FETCH FROM NASDAQ DATA LINK
def fetch_chunked(tickers, table):
    chunks = [tickers[i:i + CHUNK_SIZE] for i in range(0, len(tickers), CHUNK_SIZE)]
    all_data = []

    print(f"Fetching {len(tickers)} tickers from {table}")

    for i, chunk in enumerate(chunks):
        for attempt in range(RETRY_ATTEMPTS):
            try:
                df = ndl.get_table(
                    table,
                    ticker=chunk,
                    date={"gte": START, "lte": END},
                    paginate=True
                )

                if not df.empty:
                    all_data.append(df)

                time.sleep(DELAY_BETWEEN_CHUNKS)
                break

            except Exception as e:
                if attempt < RETRY_ATTEMPTS - 1:
                    time.sleep(2 ** attempt)
                else:
                    print(f"Chunk failed: {e}")

    if not all_data:
        return None

    df = pd.concat(all_data, ignore_index=True)

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).drop_duplicates()

    return df



# PRICE ADJUSTMENT
def compute_adjusted_prices(df):
    close = df["close"].replace(0, np.nan)
    div_factor = df["closeadj"] / close

    return pd.DataFrame({
        "date": df["date"].values,
        "AdjOpen": df["open"] * div_factor,
        "AdjClose": df["closeadj"]
    })



# SAFE READ STOCK
def read_stock(ticker):
    try:
        if ticker in stock_lib.list_symbols():
            return stock_lib.read(ticker).data

        print(f"Downloading {ticker} from Nasdaq Data Link...")

        df = fetch_chunked([ticker], "SHARADAR/SEP")
        if df is None or df.empty:
            raise ValueError(f"No data for {ticker}")

        df = df[df["ticker"] == ticker].copy()

        df = compute_adjusted_prices(df)
        df = df.set_index("date")

        stock_lib.write(ticker, df)

        return df

    except Exception as e:
        raise RuntimeError(f"Failed to load stock {ticker}: {e}")



# SAFE READ ETF
def read_etf(ticker):
    try:
        if ticker in etf_lib.list_symbols():
            return etf_lib.read(ticker).data

        print(f" Downloading ETF {ticker} from Nasdaq Data Link...")

        df = fetch_chunked([ticker], "SHARADAR/SFP")
        if df is None or df.empty:
            raise ValueError(f"No ETF data for {ticker}")

        df = df[df["ticker"] == ticker].copy()

        df = compute_adjusted_prices(df)
        df = df.set_index("date")

        etf_lib.write(ticker, df)

        return df

    except Exception as e:
        raise RuntimeError(f"Failed to load ETF {ticker}: {e}")



# WRITERS
def write_stock(ticker, df):
    stock_lib.write(ticker, df)


def write_etf(ticker, df):
    etf_lib.write(ticker, df)