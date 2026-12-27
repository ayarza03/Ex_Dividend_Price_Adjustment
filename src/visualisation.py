#=================================================================================================================
#                                                  visualisation.py
#=================================================================================================================
# Functions used in figures.ipynb and models.ipynb to create the figures and descriptive tables of the paper.
# This section was developed with the help of AI tools, always supervised and later modified by the author in order
# to ensure the correctness of the code, extract the wanted information and its adaptation to the project.
#=================================================================================================================

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.modelling import draw_companies, resample_companies

# ------------------------------------------------------------------------------------------------------------------
#                                    Colours, names and settings of the figures
# ------------------------------------------------------------------------------------------------------------------

# Each market has the same colour in all the figures
MARKET_COLOURS = {"Spain": "#257de0", "USA": "#f47230", "ADR": "#00b894"}

# Each model has the same colour and marker in all the figures of models.ipynb
MODEL_COLOURS = {"Linear Regression": "#7a4fd0", "Random Forest": "#b8860b",
                 "Gaussian Process": "#c2378f"}
MODEL_MARKERS = {"Linear Regression": "o", "Random Forest": "s", "Gaussian Process": "^"}

# Neutral colours
TEXT_COLOUR = "#191919"
LINE_COLOUR = "#666666"
GRID_COLOUR = "#e5e5e5"

# Price adjustment ratio if the price falls exactly by the dividend
THEORETICAL_RATIO = 1

# A bootstrap by company needs several companies. With fewer than this, no
# interval is calculated (for example, there are only two ADRs).
MIN_COMPANIES = 5

# Explanatory variables and their names in figures and tables
VARIABLE_NAMES = {
    "dividend_yield": "Dividend yield",
    "liquidity": "Liquidity",
    "volatility": "Volatility",
    "relative_tick_size": "Relative tick size",
}

# ------------------------------------------------------------------------------------------------------------------
#                                         Section for the style and saving
# ------------------------------------------------------------------------------------------------------------------

def set_figure_style(): # Sets the same simple style for all the figures

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "text.color": TEXT_COLOUR,
        "axes.labelcolor": TEXT_COLOUR,
        "axes.edgecolor": LINE_COLOUR,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID_COLOUR,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "figure.constrained_layout.use": True,
    })


def save_figure(figure, folder, name): # Saves a figure as a PNG file (name without extension)

    figure.savefig(folder / f"{name}.png", dpi = 300)
    print(f"Saved: {name}.png")


def save_table(table, folder, name): # Saves a table as a CSV file (name without extension)

    table.to_csv(folder / f"{name}.csv")
    print(f"Saved: {name}.csv")


# ------------------------------------------------------------------------------------------------------------------
#                                           Section for the calculations
# ------------------------------------------------------------------------------------------------------------------

def median_interval(values, companies): # Calculates the 95% confidence interval of a median (bootstrap by company)

    # Complete companies are drawn 2,000 times and the median is calculated each time.
    # The method is the same as in models.ipynb.
    by_company = [group.to_numpy() for _, group in values.groupby(companies)]
    if len(by_company) < MIN_COMPANIES:
        return np.nan, np.nan

    medians = []
    for drawn in draw_companies(len(by_company)):
        sample = np.concatenate([by_company[position] for position in drawn])
        medians.append(np.median(sample))

    # Lower limit and upper limit
    return np.quantile(medians, [0.025, 0.975])


def average_interval(values, companies): # Calculates the 95% confidence intervals of several averages (bootstrap by company)

    totals = resample_companies(values.assign(dividends = 1), companies)
    averages = totals[values.columns].div(totals["dividends"], axis = 0)

    # Lower limits and upper limits, with one value per column
    return averages.quantile(0.025), averages.quantile(0.975)


def add_quintiles(events, variable): # Divides the events of each market into five groups of equal size (1 = lowest, 5 = highest)

    return events.groupby("market")[variable].transform(
        lambda values: pd.qcut(values, 5, labels = False) + 1
    )


def match_adr_with_madrid(events): # Matches each ADR dividend with the same dividend of the Madrid share

    # The two ex-dividend dates can differ by some days, so the nearest Madrid date is
    # used, with a maximum distance of 10 days. The dividend yields are kept to check
    # that both are the same dividend.
    columns = ["madrid_ticker", "ex_date", "dividend_yield",
               "price_adjustment_ratio", "price_adjustment_ratio_close"]
    adr = events[events["market"] == "ADR"][columns].sort_values("ex_date")

    madrid = events[events["market"] == "Spain"]
    madrid = madrid.assign(madrid_ticker = madrid["ticker"], madrid_date = madrid["ex_date"])
    madrid = madrid[columns + ["madrid_date"]].sort_values("ex_date")

    pairs = pd.merge_asof(
        adr, madrid, on = "ex_date", by = "madrid_ticker", direction = "nearest",
        tolerance = pd.Timedelta(days = 10), suffixes = ("_adr", "_madrid"),
    )
    pairs = pairs.dropna(subset = ["madrid_date"]).reset_index(drop = True)
    pairs["days_between_dates"] = (pairs["madrid_date"] - pairs["ex_date"]).dt.days

    return pairs


# ------------------------------------------------------------------------------------------------------------------
#                                        Section for the descriptive tables
# ------------------------------------------------------------------------------------------------------------------

def table_sample(events): # Describes the sample of each market

    return events.groupby("market", sort = False).agg(
        companies = ("ticker", "nunique"),
        dividends = ("ticker", "size"),
        first_ex_date = ("ex_date", lambda dates: dates.min().date()),
        last_ex_date = ("ex_date", lambda dates: dates.max().date()),
        median_dividend_yield = ("dividend_yield", "median"),
    )


def describe_ratio(events, group, ratio): # Describes a price adjustment ratio by group

    # The interval of the median is missing if the group has fewer than MIN_COMPANIES companies
    rows = {}
    for name, data in events.groupby(group, sort = False):
        values = data[ratio]
        lower, upper = median_interval(values, data["ticker"])
        rows[name] = {
            "companies": data["ticker"].nunique(),
            "dividends": len(values),
            "median": values.median(),
            "median_ci_low": lower,
            "median_ci_high": upper,
            "mean": values.mean(),
            "std": values.std(),
            "quartile_1": values.quantile(0.25),
            "quartile_3": values.quantile(0.75),
            "share_below_1": (values < THEORETICAL_RATIO).mean(),
            "share_below_0": (values < 0).mean(),
        }

    return pd.DataFrame(rows).T


def table_quintiles(events): # Describes the five groups of each explanatory variable

    tables = {}
    for variable, name in VARIABLE_NAMES.items():
        data = events.assign(quintile = add_quintiles(events, variable))
        for market in ["Spain", "USA"]:
            groups = data[data["market"] == market].groupby("quintile")
            tables[(name, market)] = pd.DataFrame({
                "companies": groups["ticker"].nunique(),
                "dividends": groups.size(),
                "lowest_value": groups[variable].min(),
                "highest_value": groups[variable].max(),
                "median_ratio": groups["price_adjustment_ratio"].median(),
            })

    return pd.concat(tables, names = ["variable", "market"])


def table_correlations(events): # Calculates the Spearman correlations between the ratio and the variables

    # Spearman uses the order of the values, so extreme ratios do not dominate
    names = {"price_adjustment_ratio": "Price adjustment ratio", **VARIABLE_NAMES}
    tables = {}
    for market in ["Spain", "USA"]:
        data = events.loc[events["market"] == market, list(names)].rename(columns = names)
        tables[market] = data.corr(method = "spearman")

    return pd.concat(tables)


# ------------------------------------------------------------------------------------------------------------------
#                                 Section for the figures of samples and dividends
# ------------------------------------------------------------------------------------------------------------------

def plot_sectors(events): # Plots the percentage of dividends paid by each sector, with one panel per country

    data = events[events["market"].isin(["Spain", "USA"])]
    share = pd.crosstab(data["sector"], data["market"], normalize = "columns") * 100
    share = share.sort_values("USA")

    figure, axes = plt.subplots(1, 2, figsize = (8, 4), sharex = True, sharey = True)
    for axis, market in zip(axes, ["Spain", "USA"]):
        bars = axis.barh(share.index, share[market], height = 0.6,
                         color = MARKET_COLOURS[market])
        axis.bar_label(bars, fmt = "%.0f%%", padding = 3, fontsize = 9)
        axis.set_title(f"{market} ({(data['market'] == market).sum():,} dividends)")
        axis.set_xlabel("Dividends of the market (%)")
        axis.grid(False, axis = "y")

    axes[0].set_xlim(0, share.to_numpy().max() + 4)

    return figure


def plot_histograms(events, variable, bins, label, reference = None): # Plots the distribution of a variable in Spain and the United States

    # bins are the limits of the bars and reference is the theoretical value (optional)
    figure, axes = plt.subplots(1, 2, figsize = (8, 3.4), sharex = True, sharey = True)

    for axis, market in zip(axes, ["Spain", "USA"]):
        values = events.loc[events["market"] == market, variable]

        # Each dividend has the same weight and the total of the market is 100%
        weights = np.full(len(values), 100 / len(values))
        axis.hist(values, bins = bins, weights = weights, color = MARKET_COLOURS[market],
                  edgecolor = "white", linewidth = 0.5)

        # Median of the sample and theoretical value
        median = values.median()
        axis.axvline(median, color = TEXT_COLOUR, linewidth = 1.5,
                     label = f"Median = {median:.2f}")
        if reference is not None:
            axis.axvline(reference, color = TEXT_COLOUR, linewidth = 1.2, linestyle = "--",
                         label = f"Theory = {reference}")

        # Values that are not visible in the figure
        outside = ((values < bins[0]) | (values > bins[-1])).mean() * 100
        axis.plot([], [], " ", label = f"Not shown: {outside:.1f}%")

        axis.set_title(f"{market} ({len(values):,} dividends)")
        axis.set_xlabel(label)
        axis.legend(fontsize = 9)

    axes[0].set_ylabel("Dividends of the market (%)")

    return figure


# ------------------------------------------------------------------------------------------------------------------
#                                 Section for the figures of the price adjustment
# ------------------------------------------------------------------------------------------------------------------

def plot_event_study(prices): # Plots the average price around the ex-dividend date (previous close = 100)

    # The shaded band is the 95% confidence interval of the average (bootstrap by company)

    # Prices in the order in which they are observed
    columns = [name for name in prices.columns if name.startswith(("close_", "open_"))]
    labels = [name.replace("close_", "").replace("open_0", "Open") for name in columns]
    labels[columns.index("close_0")] = "\nClose"  # one line lower, to be readable
    positions = np.arange(len(columns))
    previous_close = columns.index("close_-1")
    opening = columns.index("open_0")

    figure, axes = plt.subplots(1, 2, figsize = (8, 4), sharey = True)
    for axis, market in zip(axes, ["Spain", "USA"]):
        data = prices[prices["market"] == market]
        average = data[columns].mean()
        lower, upper = average_interval(data[columns], data["ticker"])

        # Ex-dividend date: from the opening to the close
        axis.axvspan(opening - 0.4, opening + 1.4, color = GRID_COLOUR, alpha = 0.7,
                     linewidth = 0, label = "Ex-dividend date")

        # Average price and confidence interval
        axis.fill_between(positions, lower, upper, linewidth = 0,
                          color = MARKET_COLOURS[market], alpha = 0.25,
                          label = "95% interval by company")
        axis.plot(positions, average, marker = "o", markersize = 4,
                  color = MARKET_COLOURS[market], label = "Average price")

        # Initial price adjustment: from the previous close to the opening
        axis.plot([previous_close, opening], [100, average["open_0"]], linewidth = 3,
                  color = TEXT_COLOUR, label = "Initial adjustment")
        axis.annotate(f"{average['open_0'] - 100:.2f}%", (opening, average["open_0"]),
                      xytext = (-8, -4), textcoords = "offset points", ha = "right", va = "top")

        # Price after subtracting the average dividend
        axis.hlines(100 - data["dividend_yield"].mean() * 100, opening, positions[-1],
                    color = TEXT_COLOUR, linewidth = 1.2, linestyle = "--",
                    label = "Theory: 100 - dividend")

        axis.set_title(f"{market} ({len(data):,} dividends)")
        axis.set_xticks(positions, labels)
        axis.set_xlabel("Trading days from the ex-dividend date")
        axis.grid(False, axis = "x")

    axes[0].set_ylabel("Average price (previous close = 100)")
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc = "outside upper center", ncols = 3, fontsize = 9)

    return figure


def plot_drop_and_dividend(events, limit = 10): # Plots the initial price drop against the dividend, both as % of the previous close

    # limit is the limit of the axes (%)
    figure, axes = plt.subplots(1, 2, figsize = (8, 4), sharex = True, sharey = True)

    for axis, market in zip(axes, ["Spain", "USA"]):
        data = events[events["market"] == market]
        dividend = data["dividend_yield"] * 100
        drop = data["price_drop"] / data["previous_close"] * 100
        axis.scatter(dividend, drop, s = 10, alpha = 0.35, linewidth = 0,
                     color = MARKET_COLOURS[market])

        # Line on which the price falls exactly by the dividend
        axis.plot([0, limit], [0, limit], color = TEXT_COLOUR, linewidth = 1.2,
                  linestyle = "--", label = "Theory: drop = dividend")

        outside = ((dividend > limit) | (drop.abs() > limit)).sum()
        axis.set_title(f"{market} ({len(data):,} dividends, {outside} not shown)")
        axis.set_xlabel("Dividend (% of previous close)")

    axes[0].set_xlim(0, limit)
    axes[0].set_ylim(-limit, limit)
    axes[0].set_ylabel("Price drop at the opening (% of previous close)")
    axes[0].legend(loc = "lower right", fontsize = 9)

    return figure


def draw_medians(axis, events, group, offset): # Draws the median ratio of each group, with its 95% confidence interval (bootstrap by company)

    # offset is the horizontal distance between the two countries
    for market, position in [("Spain", -offset), ("USA", offset)]:
        data = events[events["market"] == market]
        table = describe_ratio(data.sort_values(group), group, "price_adjustment_ratio")

        below = table["median"] - table["median_ci_low"]
        above = table["median_ci_high"] - table["median"]
        axis.errorbar(table.index + position, table["median"], yerr = [below, above],
                      fmt = "o", markersize = 5, linewidth = 1.3,
                      color = MARKET_COLOURS[market], label = market)

    axis.axhline(THEORETICAL_RATIO, color = TEXT_COLOUR, linewidth = 1.2, linestyle = "--",
                 label = "Theory")


def plot_ratio_by_year(events): # Plots the median price adjustment ratio of each year

    data = events.assign(year = events["ex_date"].dt.year)

    figure, axis = plt.subplots(figsize = (8, 3.6))
    draw_medians(axis, data, "year", offset = 0.12)

    # The number of dividends of each country is written below the year
    counts = pd.crosstab(data["year"], data["market"])
    axis.set_xticks(counts.index, [f"{year}\n{row['Spain']}\n{row['USA']}"
                                   for year, row in counts.iterrows()])
    axis.set_xlabel("Year, and number of dividends in Spain (above) and the USA (below)")
    axis.set_ylabel("Median ratio (95% interval by company)")
    axis.grid(False, axis = "x")
    figure.legend(*axis.get_legend_handles_labels(), loc = "outside upper center", ncols = 3)

    return figure


def plot_ratio_by_variable(events): # Plots the median ratio of five groups sorted by each explanatory variable

    figure, axes = plt.subplots(2, 2, figsize = (8, 6), sharex = True, sharey = True)

    for axis, (variable, name) in zip(axes.flat, VARIABLE_NAMES.items()):
        data = events.assign(quintile = add_quintiles(events, variable))
        draw_medians(axis, data, "quintile", offset = 0.08)
        axis.set_title(name)
        axis.set_xticks([1, 2, 3, 4, 5], ["1\nlowest", "2", "3", "4", "5\nhighest"])
        axis.grid(False, axis = "x")

    # All the groups of a country have almost the same number of dividends
    sizes = events.groupby("market").size() / 5
    figure.supxlabel("Group of dividends, sorted by the variable within each country\n"
                     f"(about {sizes['Spain']:.0f} dividends per group in Spain "
                     f"and {sizes['USA']:.0f} in the USA)", fontsize = 10)
    figure.supylabel("Median price adjustment ratio (95% interval by company)", fontsize = 10)
    figure.legend(*axes[0, 0].get_legend_handles_labels(),
                  loc = "outside upper center", ncols = 3)

    return figure


def draw_boxes(axis, groups, colours): # Draws one box per group: median, quartiles and percentiles 5 and 95

    boxes = axis.boxplot(groups, whis = (5, 95), showfliers = False, widths = 0.5,
                         patch_artist = True, medianprops = {"color": TEXT_COLOUR},
                         whiskerprops = {"color": LINE_COLOUR},
                         capprops = {"color": LINE_COLOUR})
    for box, colour in zip(boxes["boxes"], colours):
        box.set(facecolor = colour, alpha = 0.7, edgecolor = LINE_COLOUR)

    axis.axhline(THEORETICAL_RATIO, color = TEXT_COLOUR, linewidth = 1.2, linestyle = "--")
    axis.grid(False, axis = "x")


def plot_dispersion_by_yield(events): # Plots the dispersion of the ratio in five groups sorted by dividend yield

    data = events.assign(quintile = add_quintiles(events, "dividend_yield"))

    figure, axes = plt.subplots(1, 2, figsize = (8, 4), sharey = True)
    for axis, market in zip(axes, ["Spain", "USA"]):
        by_quintile = data[data["market"] == market].groupby("quintile")
        ratios = [values for _, values in by_quintile["price_adjustment_ratio"]]
        draw_boxes(axis, ratios, [MARKET_COLOURS[market]] * 5)

        # The median dividend yield of each group is shown below its box
        yields = by_quintile["dividend_yield"].median() * 100
        axis.set_xticklabels([f"{value:.1f}%" for value in yields])
        axis.set_title(f"{market} (about {by_quintile.size().mean():.0f} dividends per group)")
        axis.set_xlabel("Median dividend yield of the group")

    axes[0].set_ylabel("Price adjustment ratio")

    return figure


# ------------------------------------------------------------------------------------------------------------------
#                                Section for the figures of Madrid shares and ADRs
# ------------------------------------------------------------------------------------------------------------------

def plot_madrid_and_adr(events, pairs): # Compares the ratios of Santander and BBVA in Madrid and in New York

    # pairs contains the matched dividends (match_adr_with_madrid)
    figure, (left, right) = plt.subplots(1, 2, figsize = (8, 4))

    # Left: distribution of the ratio of each share
    tickers = ["SAN.MC", "SAN", "BBVA.MC", "BBVA"]
    ratios = [events.loc[events["ticker"] == ticker, "price_adjustment_ratio"]
              for ticker in tickers]
    spain, adr = MARKET_COLOURS["Spain"], MARKET_COLOURS["ADR"]
    draw_boxes(left, ratios, [spain, adr, spain, adr])
    names = ["Santander\nMadrid", "Santander\nADR", "BBVA\nMadrid", "BBVA\nADR"]
    left.set_xticklabels([f"{name}\n({len(values)})" for name, values in zip(names, ratios)])
    left.set_title("Distribution by share")
    left.set_ylabel("Price adjustment ratio")

    # Right: the same dividend in both markets
    same_date = pairs["days_between_dates"] == 0
    for is_shown, marker, name in [(same_date, "o", "Same ex-dividend date"),
                                   (same_date == False, "^", "Different date")]:
        right.scatter(pairs.loc[is_shown, "price_adjustment_ratio_madrid"],
                      pairs.loc[is_shown, "price_adjustment_ratio_adr"],
                      marker = marker, s = 28, alpha = 0.8, linewidth = 0, label = name,
                      color = TEXT_COLOUR if marker == "o" else adr)

    limits = [-6, 5]
    right.plot(limits, limits, color = LINE_COLOUR, linewidth = 1, label = "Equal ratios")
    right.set(xlim = limits, ylim = limits, xlabel = "Ratio in Madrid", ylabel = "Ratio of the ADR")
    right.set_title(f"Same dividend in both markets ({len(pairs)})")
    right.legend(fontsize = 9, loc = "lower right")

    return figure


# ------------------------------------------------------------------------------------------------------------------
#                            Section for the figures of the predictions (models.ipynb)
# ------------------------------------------------------------------------------------------------------------------

def plot_error_reduction(reductions, error = "RMSE"): # Plots how much each model reduces the error of the two benchmarks

    # Levels of the table: benchmark, market, error, model
    figure, axes = plt.subplots(2, 2, figsize = (8, 4.2), sharex = True, sharey = True)
    models = list(MODEL_COLOURS)
    reductions = reductions.sort_index()

    for row, benchmark in enumerate(["Theoretical", "Historical mean"]):
        for column, market in enumerate(["Spain", "USA"]):
            axis = axes[row, column]
            table = reductions.loc[(benchmark, market, error)]
            for position, model in enumerate(models):
                value, low, high = table.loc[model, ["reduction", "ci_low", "ci_high"]]
                axis.errorbar(value, position, xerr = [[value - low], [high - value]],
                              fmt = MODEL_MARKERS[model], markersize = 6, linewidth = 1.5,
                              color = MODEL_COLOURS[model])
                axis.annotate(f"{value:.1f}%", (value, position), xytext = (0, 7),
                              textcoords = "offset points", ha = "center", fontsize = 9,
                              bbox = {"facecolor": "white", "edgecolor": "none", "pad": 0.5})

            axis.axvline(0, color = TEXT_COLOUR, linewidth = 1.2, linestyle = "--")
            axis.set_title(f"{market}: against {benchmark.lower()} benchmark", fontsize = 10)
            axis.set_yticks(range(len(models)), models)
            axis.grid(False, axis = "y")

    axes[0, 0].set_ylim(len(models) - 0.5, -0.7)
    figure.supxlabel(f"Reduction of the {error} (%), with 95% interval by company. "
                     "Positive: the model is better", fontsize = 10)

    return figure


def plot_error_by_year(by_year, error = "RMSE"): # Plots the error of each model minus the error of the theoretical benchmark

    # Levels of the table: market, year, model
    figure, axes = plt.subplots(1, 2, figsize = (8, 3.6), sharex = True, sharey = True)

    for axis, market in zip(axes, ["Spain", "USA"]):
        errors = by_year.loc[market, error].unstack("model")
        for model, colour in MODEL_COLOURS.items():
            axis.plot(errors.index, errors[model] - errors["Theoretical"], linewidth = 1.5,
                      marker = MODEL_MARKERS[model], markersize = 5, color = colour, label = model)

        axis.axhline(0, color = TEXT_COLOUR, linewidth = 1.2, linestyle = "--",
                     label = "Theoretical benchmark")
        axis.set_title(market)
        axis.set_xticks(errors.index[::3])
        axis.set_xlabel("Test year")

    axes[0].set_ylabel(f"{error} of the model - {error} of theory")
    figure.legend(*axes[0].get_legend_handles_labels(), loc = "outside upper center",
                  ncols = 4, fontsize = 9)

    return figure


def plot_predicted_and_actual(groups): # Compares the predicted ratios with the real ones in five groups

    # If the predictions are good, the points are on the diagonal.
    # Levels of the table: market, model, group.
    groups = groups.sort_index()
    figure, axes = plt.subplots(2, 3, figsize = (8, 5.2), sharex = True, sharey = True)

    for row, market in enumerate(["Spain", "USA"]):
        for axis, (model, colour) in zip(axes[row], MODEL_COLOURS.items()):
            table = groups.loc[(market, model)]
            below = table["actual"] - table["ci_low"]
            above = table["ci_high"] - table["actual"]

            axis.errorbar(table["predicted"], table["actual"], yerr = [below, above],
                          fmt = MODEL_MARKERS[model], markersize = 5, linewidth = 1.3, color = colour)
            axis.axline((0, 0), slope = 1, color = TEXT_COLOUR, linewidth = 1.2, linestyle = "--")
            axis.set_title(f"{market}: {model}", fontsize = 10)

    figure.supxlabel("Average predicted ratio of the group", fontsize = 10)
    figure.supylabel("Average real ratio (95% interval by company)", fontsize = 10)

    return figure


def plot_importance(importance): # Plots the importance of each explanatory variable in the predictions

    # Levels of the table: market, model, variable
    names = {**VARIABLE_NAMES, "liquidity_and_tick_size": "Liquidity and\ntick size together"}
    importance = importance.sort_index()
    figure, axes = plt.subplots(1, 2, figsize = (8, 4.2), sharey = True)
    positions = np.arange(len(names))

    for axis, market in zip(axes, ["Spain", "USA"]):
        for number, (model, colour) in enumerate(MODEL_COLOURS.items()):
            table = importance.loc[(market, model)].loc[list(names)]
            below = table["importance"] - table["ci_low"]
            above = table["ci_high"] - table["importance"]
            axis.errorbar(table["importance"], positions + (number - 1) * 0.22,
                          xerr = [below, above], fmt = MODEL_MARKERS[model], markersize = 5,
                          linewidth = 1.3, color = colour, label = model)

        axis.axvline(0, color = TEXT_COLOUR, linewidth = 1.2, linestyle = "--")
        axis.set_title(market)
        axis.set_yticks(positions, names.values())
        axis.grid(False, axis = "y")

    axes[0].invert_yaxis()
    figure.supxlabel("Increase of the RMSE when the variable is mixed "
                     "(95% interval by company)", fontsize = 10)
    figure.legend(*axes[0].get_legend_handles_labels(), loc = "outside upper center",
                  ncols = 3, fontsize = 9)

    return figure
