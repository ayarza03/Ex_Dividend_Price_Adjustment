#=================================================================================================================
#                                                  features.py
#=================================================================================================================
# Functions used in data_preparation.ipynb to calculate the explanatory variables.
#=================================================================================================================

# Import libraries
import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------------------------------------------
#                                            Tick sizes of each market
# ------------------------------------------------------------------------------------------------------------------

# In the United States, shares above 1 dollar have a tick of 0.01 dollars
usa_tick = 0.01

# Tick sizes used in Spain. The European rules changed on 3 January 2018!!!
spain_rule_change = pd.Timestamp("2018-01-03")
spain_ticks_before_2018 = [0.05, 0.01, 0.005, 0.001]
spain_ticks_from_2018 = [1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001]

# Tick by price, only for the shares whose tick cannot be observed. Each pair is (price lower than, tick).

# Before 2018: price ranges seen in the shares whose tick can be observed.
spain_table_before_2018 = [(10, 0.001), (50, 0.005), (100, 0.01), (np.inf, 0.05)]

# From 2018: Delegated Regulation (EU) 2017/588, 2,000 to 9,000 trades per day.
spain_table_from_2018 = [
    (0.5, 0.0001), (1, 0.0002), (2, 0.0005), (5, 0.001), (10, 0.002), (20, 0.005),
    (50, 0.01), (100, 0.02), (200, 0.05), (500, 0.1), (np.inf, 0.2),
]

# Number of previous trading days used to observe the tick
tick_days = 10

# ------------------------------------------------------------------------------------------------------------------
#                                      Section for the price actually traded
# ------------------------------------------------------------------------------------------------------------------

def add_split_factor(data): # Adds the factor that recovers the price actually traded each day

    # Yahoo Finance divides past prices by all the later splits. The factor is the product of those splits: traded price = Close * split_factor.
    data = data.copy()

    # Days without a split have the value 0, which is replaced by 1
    splits = data["Stock Splits"].replace(0, 1)

    # Product of the splits after each day: all the splits of the ticker divided by the splits until that day
    by_ticker = splits.groupby(data["ticker"])
    later_splits = by_ticker.transform("prod") / by_ticker.cumprod()

    data["split_factor"] = later_splits * data["later_split_factor"] # later_split_factor contains the splits after the end of the dataset

    return data


# ------------------------------------------------------------------------------------------------------------------
#                                       Section for volatility and liquidity
# ------------------------------------------------------------------------------------------------------------------

def add_volatility(data, window): # Adds the standard deviation of the daily returns of the previous days, without the current day

    data = data.copy()

    # The dividend is added, so its price drop does not count as volatility
    daily_return = (data["Close"] + data["Dividends"]) / data["previous_close"] - 1

    past_returns = daily_return.groupby(data["ticker"]).shift(1)
    data["volatility"] = past_returns.groupby(data["ticker"]).transform(lambda returns: returns.rolling(window).std())

    return data


def add_liquidity(data, window, eurusd = None): # Adds the average traded value (euros per day) of the previous days and its logarithm, without the current day

    data = data.copy()
    traded_value = data["Close"] * data["Volume"]

    # Only for prices in dollars: convert them into euros with the rate of each day (dollars per euro)
    if eurusd is not None:
        traded_value = traded_value / eurusd.asof(data["Date"]).to_numpy()

    past_value = traded_value.groupby(data["ticker"]).shift(1)
    data["average_traded_value"] = past_value.groupby(data["ticker"]).transform(lambda values: values.rolling(window).mean())
    data["liquidity"] = np.log(data["average_traded_value"])

    return data


# ------------------------------------------------------------------------------------------------------------------
#                                        Section for the relative tick size
# ------------------------------------------------------------------------------------------------------------------

def observe_tick(prices, possible_ticks): # Finds the largest tick that fits a group of traded prices (missing value if no tick fits them all)

    for tick in possible_ticks: # Sorted from large to small
        number_of_ticks = prices / tick
        distance = np.abs(number_of_ticks - np.round(number_of_ticks))

        # A small tolerance is needed because of the decimals of Yahoo Finance
        if (distance < 0.02).all():
            return tick

    return np.nan


def tick_from_table(price, table): # Gets the tick that corresponds to a price, from a table with pairs (price lower than, tick)

    for upper_price, tick in table:
        if price < upper_price:
            return tick


def add_spanish_tick(events, data): # Adds the tick size of the Spanish shares and its source (observed or table)

    # The tick is observed in the open, high, low and close prices of the previous days.
    # If Yahoo Finance adjusted those prices for a rights issue, no tick fits them and the tick table is used.
    events = events.copy()
    price_columns = ["Open", "High", "Low", "Close"]

    ticks = []
    sources = []

    for event in events.itertuples():
        # Traded prices of the days before the ex-dividend date
        helper = (data["ticker"] == event.ticker) & (data["Date"] < event.Date)
        previous_days = data[helper].tail(tick_days)
        prices = previous_days[price_columns].mul(previous_days["split_factor"], axis = 0)

        # Rules in force on that date
        if event.Date < spain_rule_change:
            possible_ticks = spain_ticks_before_2018
            table = spain_table_before_2018
        else:
            possible_ticks = spain_ticks_from_2018
            table = spain_table_from_2018

        tick = observe_tick(prices.to_numpy(), possible_ticks)
        source = "observed"

        # If no tick fits the prices --> use the table
        if np.isnan(tick):
            tick = tick_from_table(event.traded_price, table)
            source = "table"

        ticks.append(tick)
        sources.append(source)

    events["tick_size"] = ticks
    events["tick_source"] = sources

    return events


def add_usa_tick(events): # Adds the tick size of the shares and ADRs traded in the United States

    events = events.copy()
    events["tick_size"] = usa_tick
    events["tick_source"] = "fixed"

    return events
