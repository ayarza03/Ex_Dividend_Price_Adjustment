#=================================================================================================================
#                                                  data_cleaning.py
#=================================================================================================================
# Functions used mainly used in data_preparation.ipynb to download, check and clean the raw datasets
#=================================================================================================================

# Import libraries
import pandas as pd

# ------------------------------------------------------------------------------------------------------------------
#                                       Mainly problems faced during data acquisition
#                                  (The reason of these issues were clarified using AI tools)
# ------------------------------------------------------------------------------------------------------------------

# Alphabet has two share classes in the S&P 100 that pay the same dividend.
# Only Class A (GOOGL) is kept, so the company is not counted twice.
DUPLICATED_SHARE_CLASSES = ["GOOG"]

# Yahoo Finance adjusted the Bankinter prices twice for its bonus issue of
# 4 April 2013 (the price appears to rise 45% that day). The prices before
# that date are on a wrong scale and are not used.
FIRST_VALID_DATE = {"BKT.MC": "2013-04-04"}

# Errors found in the dividends of Yahoo Finance: (ticker, date): correct amount
DIVIDEND_CORRECTIONS = {
    ("PM", "2012-12-20"): 0,     # this dividend does not exist
    ("PM", "2012-12-24"): 0.85,  # recorded as 0.085, the company announced 0.85
    ("GE", "2012-06-15"): 0,     # the dividend of that quarter is the one of 21 June
    ("DHR", "2016-07-05"): 0,    # Fortive spin-off, already included as a split
    ("SAN", "2012-07-11"): 0,    # same dividend as 10 July, recorded twice
    ("MTS.MC", "2011-11-18"): 0.2832,  # multiplied by 0.9342 by mistake
    ("MTS.MC", "2012-02-17"): 0.2940,  # multiplied by 0.9342 by mistake
}

# ArcelorMittal announces its dividends in dollars. On these dates, Yahoo Finance
# converted them into euros with a fixed rate (0.9342) instead of the rate of the day.
ARCELORMITTAL_TICKER = "MTS.MC"
ARCELORMITTAL_WRONG_RATE = 0.9342
ARCELORMITTAL_DATES = [
    "2010-02-19", "2010-05-21", "2010-08-20", "2010-11-19", "2011-02-18",
    "2013-05-10", "2014-05-12", "2015-05-08", "2019-05-16", "2022-05-13",
    "2023-05-22", "2023-11-13", "2024-05-16", "2024-11-11", "2025-05-15",
    "2025-11-12",
]

# ------------------------------------------------------------------------------------------------------------------
#                                        Section for loading and checking
# ------------------------------------------------------------------------------------------------------------------

def load_raw_dataset(path): # Load raw dataset with ensured correct data types

    if not path.exists():
        raise FileNotFoundError(f"[DEBUGGER]:{path.name} was not found. Tip: Run data_acquisition.ipynb first.")

    data = pd.read_csv(path, parse_dates = ["Date"])

    return data.sort_values(["ticker", "Date"]).reset_index(drop = True)


def is_valid_open(data): # Check if opening price is between daily limits

    # The small tolerance allows for the decimals of Yahoo Finance
    lower_limit = data["Low"] * 0.9999
    upper_limit = data["High"] * 1.0001

    return (data["Open"] > 0) & data["Open"].between(lower_limit, upper_limit)


def check_dataset(data): # Check problems that could interfere further development of the project

    prices = data[["Open", "High", "Low", "Close", "Adj Close"]]
    has_wrong_open = is_valid_open(data) == False

    # Return a dictionnary with the number of rows affected by each defined problem
    return {
        "rows": len(data),
        "tickers": data["ticker"].nunique(),
        "duplicated_rows": data.duplicated(["ticker", "Date"]).sum(),
        "missing_prices": prices.isna().any(axis = 1).sum(),
        "prices_not_positive": (prices <= 0).any(axis = 1).sum(),
        "open_outside_day_range": has_wrong_open.sum(),
        "days_without_volume": (data["Volume"] == 0).sum(),
        "missing_dividends": data["Dividends"].isna().sum(),
    }

# ------------------------------------------------------------------------------------------------------------------
#                                      Section for cleaning and corrector functions
# ------------------------------------------------------------------------------------------------------------------

def correct_dividends(data): # Takes into account the errors listed in DIVIDEND_CORRECTIONS, corrects them and puts them in a dataset

    data = data.copy()

    for (ticker, day), amount in DIVIDEND_CORRECTIONS.items():
        is_error = (data["ticker"] == ticker) & (data["Date"] == day)
        data.loc[is_error, "Dividends"] = amount

    return data


def correct_arcelormittal(data, eurusd): # Applies exchange rate to ArcelorMittal dividends on the dates listed in ARCELORMITTAL_DATES

    data = data.copy()

    for day in ARCELORMITTAL_DATES:
        is_error = (data["ticker"] == ARCELORMITTAL_TICKER) & (data["Date"] == day)
        dividend_in_dollars = data.loc[is_error, "Dividends"] / ARCELORMITTAL_WRONG_RATE
        data.loc[is_error, "Dividends"] = dividend_in_dollars / eurusd.asof(pd.Timestamp(day))

    return data


def clean_stock_data(data, eurusd): # Cleans the daily data of the companies or the ADRs by removing invalid trading days and correcting dividends

    data = correct_dividends(data)
    data = correct_arcelormittal(data, eurusd)

    # Remove duplicated share class
    data = data[data["ticker"].isin(DUPLICATED_SHARE_CLASSES) == False]

    # Remove days without trading (Yahoo Finance only repeated the previous price)
    data = data[data["Volume"] > 0]

    # Remove the prices on a wrong scale
    for ticker, first_date in FIRST_VALID_DATE.items():
        is_wrong = (data["ticker"] == ticker) & (data["Date"] < first_date)
        data = data[is_wrong == False]

    return data.reset_index(drop = True) # DataFrame with only valid trading days and corrected dividends.


def get_market_series(market_data, ticker): # When called, get the closing values of an index or exchange rate.

    series = market_data[market_data["ticker"] == ticker]

    return series.set_index("Date")["Close"]
