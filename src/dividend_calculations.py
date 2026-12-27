#=================================================================================================================
#                                            dividend_calculations.py
#=================================================================================================================
# Functions used in data_preparation.ipynb to identify the dividend events and measure the price adjustment.
#=================================================================================================================

# Import libraries
import pandas as pd
from src.data_cleaning import is_valid_open

# ------------------------------------------------------------------------------------------------------------------
#                                    Distributions excluded from the analysis
# ------------------------------------------------------------------------------------------------------------------

# Distributions to exclude. The company announced them, but their value or the price of that day is not comparable.
not_cash_dividends = {
    ("AIG", "2011-01-20"): "distribution of warrants",
    ("MDLZ", "2012-10-02"): "spin-off of Kraft Foods Group",
    ("TMUS", "2013-05-01"): "merger of MetroPCS and T-Mobile",
    ("SAN", "2012-07-10"): "contradictory amount in Yahoo Finance",
}

# ------------------------------------------------------------------------------------------------------------------
#                                    Section for the prices before the dividend
# ------------------------------------------------------------------------------------------------------------------

def add_previous_day(data): # Adds the date and closing price of the previous trading day

    data = data.copy()
    by_ticker = data.groupby("ticker")
    data["previous_date"] = by_ticker["Date"].shift(1)
    data["previous_close"] = by_ticker["Close"].shift(1)

    return data

# ------------------------------------------------------------------------------------------------------------------
#                                         Section for the dividend events
# ------------------------------------------------------------------------------------------------------------------

def get_dividend_events(data, first_date): # Selects the dividends of the researched period, with one row per dividend

    checker = (data["Dividends"] > 0) & (data["Date"] >= first_date)     # Reminder: Yahoo Finance records each dividend on its ex-dividend date

    return data[checker].reset_index(drop = True)


def add_price_adjustment(events, index_close): # Calculates the price adjustment ratios on the ex-dividend date: the main one and two for robustness

    # The price and the dividend of each event have the same currency, and Yahoo
    # Finance adjusts both for the later splits, so the ratio has no units.
    events = events.copy()

    # Main variable: price drop from the previous close to the opening price
    events["price_drop"] = events["previous_close"] - events["Open"]
    events["price_adjustment_ratio"] = events["price_drop"] / events["Dividends"]

    # First Calculus for Robustness: price drop from the previous close to the close
    events["price_drop_close"] = events["previous_close"] - events["Close"]
    events["price_adjustment_ratio_close"] = events["price_drop_close"] / events["Dividends"]
    index_on_ex_date = index_close.asof(events["Date"]).to_numpy()   # Return of the index between the same two closing prices. If the index has no value on a day, its last known value is used.
    index_before = index_close.asof(events["previous_date"]).to_numpy()
    events["market_return"] = index_on_ex_date / index_before - 1

    # Second Calculus for Robustness: the drop at the close is measured from the price expected if the share had only moved with the market
    expected_price = events["previous_close"] * (1 + events["market_return"])
    market_adjusted_drop = expected_price - events["Close"]
    events["market_adjusted_ratio_close"] = market_adjusted_drop / events["Dividends"]

    return events


# ------------------------------------------------------------------------------------------------------------------
#                                Section for the prices around the ex-dividend date
# ------------------------------------------------------------------------------------------------------------------

def get_event_study_prices(data, events, days): # Gets the prices around each ex-dividend date (previous close = 100), with one row per event

    # Events without all the days, or with another dividend in the same days, are not included.
    by_ticker = data.groupby("ticker") # Here, days is the number of trading days before and after the date.
    window = data[["ticker", "Date"]].copy()
    window["open_0"] = data["Open"]
    window["dividends_in_window"] = 0

    # Collects close and dividends of each day of the window
    for day in range(-days, days + 1):
        window[f"close_{day}"] = by_ticker["Close"].shift(-day)

        # Count the dividends paid in the window
        day_dividends = by_ticker["Dividends"].shift(-day)
        window.loc[day_dividends > 0, "dividends_in_window"] += 1

    # Keep only the ex-dividend dates with a complete window
    columns = ["market", "ticker", "Date", "previous_close", "dividend_yield"]
    prices = events[columns].merge(window, on = ["ticker", "Date"])
    prices = prices[prices["dividends_in_window"] == 1].dropna()

    # Prices in the order in which they are observed, with previous close = 100
    before = [f"close_{day}" for day in range(-days, 0)]
    after = [f"close_{day}" for day in range(0, days + 1)]
    price_columns = before + ["open_0"] + after
    prices[price_columns] = prices[price_columns].div(prices["previous_close"], axis = 0) * 100

    return prices[["market", "ticker", "Date", "dividend_yield"] + price_columns]


# ------------------------------------------------------------------------------------------------------------------
#                                    Section for the events that cannot be used
# ------------------------------------------------------------------------------------------------------------------

def add_exclusion_reason(events, min_dividend_yield): # Marks the events that cannot be used and explains why ("" if the event is used)

    events = events.copy()
    events["exclusion_reason"] = ""

    # The dividend is too small compared with the normal daily price changes
    checker = events["dividend_yield"] < min_dividend_yield
    events.loc[checker, "exclusion_reason"] = "very small dividend"

    # The opening price is needed for the main ratio
    wrong_open = is_valid_open(events) == False
    events.loc[wrong_open, "exclusion_reason"] = "opening price not valid"

    # There are not enough previous days to calculate the variables
    events.loc[events["volatility"].isna(), "exclusion_reason"] = "not enough price history"
    events.loc[events["liquidity"].isna(), "exclusion_reason"] = "not enough price history"

    # A split on the same day also changes the price
    has_split = events["Stock Splits"] > 0
    events.loc[has_split, "exclusion_reason"] = "stock split on the same day"

    # Distributions that are not a normal cash dividend
    for ticker, day in not_cash_dividends:
        checker_2 = (events["ticker"] == ticker) & (events["Date"] == day)
        events.loc[checker_2, "exclusion_reason"] = "not a normal cash dividend"

    return events


# ------------------------------------------------------------------------------------------------------------------
#                               Section for the validation with the adjusted prices
# Explanation: On an ex-dividend date, Yahoo Finance reduces all the previous adjusted prices by the factor 1 - dividend / previous close. 
# ------------------------------------------------------------------------------------------------------------------

def check_with_adjusted_prices(data, events): # Compares each dividend with the one implied by Adj Close
    adjustment = data["Adj Close"] / data["Close"]
    previous_adjustment = adjustment.groupby(data["ticker"]).shift(1)

    factors = data[["ticker", "Date"]].copy() # The factor is recovered from Close and Adj Close and compared with the dividend of the event.
    factors["implied_yield"] = 1 - previous_adjustment / adjustment

    merged = events.merge(factors, on = ["ticker", "Date"], how = "left")
    implied_dividend = merged["implied_yield"] * merged["previous_close"]

    # Difference between both dividends, as a proportion of the dividend of the event
    return implied_dividend / merged["Dividends"] - 1
