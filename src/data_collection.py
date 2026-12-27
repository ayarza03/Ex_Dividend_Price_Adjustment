#=================================================================================================================
#                                                  data_collection.py
#=================================================================================================================
# Functions used in data_acquisition.ipynb to download, check and save the raw datasets of Yahoo Finance.
#=================================================================================================================

# Import libraries
import time
from datetime import date
import pandas as pd
import yfinance as yf

# ------------------------------------------------------------------------------------------------------------------
#                           Sets the variables of the raw datasets and configuration for download
# ------------------------------------------------------------------------------------------------------------------

# Price variables downloaded for each trading day
price_columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits",]

# Sets the final column order, identical for all the raw datasets
dataset_columns = ["ticker", "Date"] + price_columns + ["later_split_factor", "kind", "madrid_ticker", "currency", "sector", "industry","shares_outstanding",]

# If some tickers fail --> try again after a pause
max_attempts = 3
seconds_between_tickers = 1
seconds_between_attempts = 30

# ------------------------------------------------------------------------------------------------------------------
#                                        Section for downloading one ticker
# ------------------------------------------------------------------------------------------------------------------

def download_prices(stock, start_date, end_date): # Downloads daily prices, dividends and stock splits of one ticker (end date not included)

    prices = stock.history(start = start_date, auto_adjust = False)  # auto_adjust=False keeps Close unadjusted for dividends

    if prices.empty:
        raise ValueError("[DEBUGGER]: no price data returned")

    # Remove the time zone but keep the local trading day
    prices.index = prices.index.tz_localize(None).normalize()
    prices.index.name = "Date"

    # Since Yahoo adjusts past prices and dividends for all later splits, including splits after the end date.
    # Their product is kept in later_split_factor, so that the price actually traded each day can be recovered.
    later_splits = prices.loc[prices.index >= end_date, "Stock Splits"]
    factor = later_splits[later_splits > 0].prod()

    # Keep only the requested period
    prices = prices.loc[prices.index < end_date, price_columns].reset_index()
    prices["later_split_factor"] = factor

    if prices.empty:
        raise ValueError("[DEBUGGER]: no price data in the requested period")

    return prices


def get_company_info(stock): # Gets the sector, industry and shares outstanding of a company

    # values on the download date, not historical values!!
    info = stock.info

    if not info.get("sector") and not info.get("sharesOutstanding"):
        raise ValueError("no company information returned")

    return {"sector": info.get("sector"), "industry": info.get("industry"), "shares_outstanding": info.get("sharesOutstanding"),}


def download_ticker(ticker, kind, start_date, end_date, madrid_ticker = None): # Downloads one ticker with the common structure of the raw datasets

    # kind is "stock", "adr" or "market". madrid_ticker is only used for the ADRs
    stock = yf.Ticker(ticker)
    data = download_prices(stock, start_date, end_date)

    data["ticker"] = ticker
    data["kind"] = kind
    data["madrid_ticker"] = madrid_ticker
    data["currency"] = stock.history_metadata["currency"]

    # Check if indices and exchange rates have no company information
    if kind == "market":
        info = {"sector": None, "industry": None, "shares_outstanding": None}
    else:
        info = get_company_info(stock)

    for column, value in info.items():
        data[column] = value

    return data[dataset_columns]


# ------------------------------------------------------------------------------------------------------------------
#                                    Section for downloading a group of tickers
# ------------------------------------------------------------------------------------------------------------------

def download_group(tickers, kind, start_date, end_date, madrid_tickers = None): # Downloads several tickers and joins them in one dataset, sorted by ticker and date

    if madrid_tickers is None:  # madrid_tickers is a dictionary with the Madrid ticker of each ADR
        madrid_tickers = {}

    downloaded = []
    pending = list(tickers)

    for attempt in range(1, max_attempts + 1):
        failed = []

        for ticker in pending:
            try:
                data = download_ticker(
                    ticker, kind, start_date, end_date, madrid_tickers.get(ticker)
                )
                downloaded.append(data)

            except Exception as error:
                failed.append(ticker)
                print(f"[DEBUGGER]:{ticker}: attempt {attempt} failed ({error})")

            # Short pause to avoid sending too many requests to Yahoo Finance (suggested by AI tool)
            time.sleep(seconds_between_tickers)

        # Try again only the tickers that failed
        pending = failed
        if not pending:
            break
        if attempt < max_attempts:
            time.sleep(seconds_between_attempts)

    # Stop if the dataset is incomplete, so a missing company cannot go unnoticed
    if pending:
        raise RuntimeError(f"[DEBUGGER]:Download incomplete, nothing was saved. Failed tickers: {pending}")

    data = pd.concat(downloaded, ignore_index = True)

    return data.sort_values(["ticker", "Date"]).reset_index(drop = True)


def keep_dividend_payers(data, first_date): # Keeps only the companies that paid at least one dividend since a given date

    helper = (data["Dividends"] > 0) & (data["Date"] >= first_date)
    payers = data.loc[helper, "ticker"].unique()

    return data[data["ticker"].isin(payers)].reset_index(drop = True)


# ------------------------------------------------------------------------------------------------------------------
#                                   Section for saving and reading datasets
# ------------------------------------------------------------------------------------------------------------------

def save_provenance(file_path, data, start_date, end_date): # Saves a small text file with a small history of the obtained dataset

    lines = [ # Text suggested so that the provenance of the dataset is clear and reproducible
        f"File: {file_path.name}",
        "Source: Yahoo Finance, downloaded with yfinance",
        f"yfinance version: {yf.__version__}",
        f"Download date: {date.today()}",
        f"Requested period: {start_date} to {end_date} (end date not included)",
        "Parameters: daily data, auto_adjust=False",
        f"Rows: {len(data)}",
        f"Tickers ({data['ticker'].nunique()}): {', '.join(data['ticker'].unique())}",
    ]
    provenance = file_path.with_name(f"{file_path.stem}_provenance.txt")
    provenance.write_text("\n".join(lines) + "\n", encoding = "utf-8")


def get_dataset(file_path, tickers, kind, start_date, end_date, madrid_tickers = None, dividends_since = None): # Reads a raw dataset if it is already saved. Otherwise, downloads and saves it

    # If dividends_since is given, keep only companies that paid a dividend since that date.
    if file_path.exists():
        print(f"{file_path.name}: reading the saved file")
        data = pd.read_csv(file_path, parse_dates = ["Date"])

        # Avoid using a file created with an older version of this module
        if list(data.columns) != dataset_columns:
            raise ValueError(f"[DEBUGGER]:{file_path.name} has an old structure. Tip: Delete it and run again.")
        return data

    print(f"{file_path.name}: downloading {len(tickers)} tickers...") # Professional
    data = download_group(tickers, kind, start_date, end_date, madrid_tickers)

    if dividends_since is not None:
        data = keep_dividend_payers(data, dividends_since)

    data.to_csv(file_path, index = False)
    save_provenance(file_path, data, start_date, end_date)
    print(f"{file_path.name}: saved with {data['ticker'].nunique()} tickers")

    return data


# ------------------------------------------------------------------------------------------------------------------
#                                     Section for the summary of the companies
# ------------------------------------------------------------------------------------------------------------------

def summarise_companies(data, first_date): # Summarises a raw dataset with one row per company, counting the dividends since first_date

    summary = data.groupby("ticker").agg(
        first_date = ("Date", "min"),
        last_date = ("Date", "max"),
        rows = ("Date", "size"),
        currency = ("currency", "first"),
        sector = ("sector", "first"),
    )

    helper = (data["Dividends"] > 0) & (data["Date"] >= first_date)
    summary["dividends"] = helper.groupby(data["ticker"]).sum()

    return summary
