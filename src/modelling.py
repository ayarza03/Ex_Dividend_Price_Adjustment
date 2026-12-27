#=================================================================================================================
#                                                  modelling.py
#=================================================================================================================
# Functions used in models.ipynb to predict the price adjustment ratio and evaluate the predictions.
#=================================================================================================================

# Import libraries
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------------------------------------------------------
#                                          Variables, models and settings
# ------------------------------------------------------------------------------------------------------------------

# Explanatory variables of the proposal
explanatory_variables = ["dividend_yield", "liquidity", "volatility", "relative_tick_size"]

# Positive variables with a few very large values, used in logarithms. Liquidity is already a logarithm (see data_preparation.ipynb).
log_variables = ["dividend_yield", "volatility", "relative_tick_size"]

# Models and benchmarks, in the order of the tables
models = ["Linear Regression", "Random Forest", "Gaussian Process"]
benchmarks = ["Theoretical", "Historical mean", "Historical median"]

# Variables mixed together to measure their importance.
# Liquidity and tick size are related in Spain, so their joint importance is also measured.
importance_groups = {"dividend_yield": ["dividend_yield"],"liquidity": ["liquidity"],"volatility": ["volatility"],"relative_tick_size": ["relative_tick_size"],"liquidity_and_tick_size": ["liquidity", "relative_tick_size"],}

# Price adjustment ratio if the price falls exactly by the dividend
theoretical_ratio = 1

# The same random numbers are used in every run, so the results do not change
random_state = 42

# ------------------------------------------------------------------------------------------------------------------
#                                        Section for the data of the models
# ------------------------------------------------------------------------------------------------------------------

def prepare_variables(events, use_logs = True): # Prepares the explanatory variables of the models, with the skewed ones in logarithms if use_logs is True

    variables = events[explanatory_variables].copy()
    if use_logs:
        variables[log_variables] = np.log(variables[log_variables])

    return variables


def split_by_year(events, first_test_year): # Creates the time-ordered splits: each year is predicted with all the years before

    years = events["ex_date"].dt.year
    splits = []
    for year in range(first_test_year, years.max() + 1):
        splits.append((year, events[years < year], events[years == year]))

    return splits # List with (year, training events, test events)


def limit_extremes(ratios, share): # Limits the extreme ratios of the training data

    # Example: share = 0.01 means that percentiles 1 and 99 are the limits
    lower_limit = ratios.quantile(share)
    upper_limit = ratios.quantile(1 - share)

    return ratios.clip(lower_limit, upper_limit)


# ------------------------------------------------------------------------------------------------------------------
#                                              Section for the models
# ------------------------------------------------------------------------------------------------------------------

def create_linear_regression(): # Creates the linear regression, with standardised variables

    return make_pipeline(StandardScaler(), LinearRegression())


def create_random_forest(): # Creates the random forest and chooses the size of its leaves

    # The minimum number of dividends in each final group (leaf) controls the complexity.
    # It is chosen with a second time-ordered cross-validation, which only uses the training data.
    forest = RandomForestRegressor(n_estimators = 200, random_state = random_state)

    leaf_sizes = {"min_samples_leaf": [5, 20, 50]}

    return GridSearchCV(forest, leaf_sizes, cv = TimeSeriesSplit(n_splits = 3), scoring = "neg_mean_squared_error", n_jobs = -1)


def create_gaussian_process(): # Creates the Gaussian process, with standardised variables

    # The kernel has a smooth function of the variables (RBF) and noise (WhiteKernel). Their parameters are estimated with the training data.
    kernel = ConstantKernel() * RBF() + WhiteKernel()
    process = GaussianProcessRegressor(kernel, normalize_y = True, random_state = random_state)

    return make_pipeline(StandardScaler(), process)


def fit_models(variables, ratios, gp_max_events): # Estimates the three models with the training data, sorted by date

    linear_regression = create_linear_regression().fit(variables, ratios)
    random_forest = create_random_forest().fit(variables, ratios)

    # The time of a Gaussian process grows with the cube of the number of observations, so it only uses the most recent dividends.
    gaussian_process = create_gaussian_process().fit(variables.tail(gp_max_events), ratios.tail(gp_max_events))

    return {"Linear Regression": linear_regression, "Random Forest": random_forest, "Gaussian Process": gaussian_process}


# ------------------------------------------------------------------------------------------------------------------
#                                  Section for the time-ordered cross-validation
# This section was developed and corrected with the help of AI Tools since I wasn't familiar with this method and
# multiple errors occured during the process. Nevertheless, I considered this model useful for further conclusions and decided
# to keep it in the final version of the project.
# ------------------------------------------------------------------------------------------------------------------

def predict_by_year(events, first_test_year, limit_share, gp_max_events, ratio = "price_adjustment_ratio", use_logs = True): # Predicts each year with the models and benchmarks estimated with the years before

    # The events are from one market and sorted by date
    predictions = []
    models_by_year = {}

    for year, train, test in split_by_year(events, first_test_year):
        # The limits of the extreme ratios only use the training data. The ratios of the test year are never changed!!
        train_ratios = limit_extremes(train[ratio], limit_share)
        train_variables = prepare_variables(train, use_logs)
        test_variables = prepare_variables(test, use_logs)

        # Benchmarks: the same value for all the dividends of the year. The mean and the median use the training ratios without limits.
        result = test[["market", "ticker", "ex_date"]].copy()
        result["year"] = year
        result["actual"] = test[ratio]
        result["Theoretical"] = theoretical_ratio
        result["Historical mean"] = train[ratio].mean()
        result["Historical median"] = train[ratio].median()

        # Models
        models_by_year[year] = fit_models(train_variables, train_ratios, gp_max_events)
        for name, model in models_by_year[year].items():
            result[name] = model.predict(test_variables)

        predictions.append(result)

    # Predictions of all the years and dictionary with the models of each year
    return pd.concat(predictions, ignore_index = True), models_by_year


# ------------------------------------------------------------------------------------------------------------------
#                                  Section for the evaluation of the predictions
# ------------------------------------------------------------------------------------------------------------------

def table_performance(predictions): # Calculates the MAE, RMSE and R2 of each model and benchmark

    actual = predictions["actual"]
    rows = {}
    for name in benchmarks + models:
        rows[name] = {
            "MAE": mean_absolute_error(actual, predictions[name]),
            "RMSE": root_mean_squared_error(actual, predictions[name]),
            "R2": r2_score(actual, predictions[name]),
        }

    return pd.DataFrame(rows).T


def table_performance_by_year(predictions): # Calculates the errors of each test year, with one row per year and model

    tables = {}
    for year, data in predictions.groupby("year"):
        tables[year] = table_performance(data)

    return pd.concat(tables, names = ["year", "model"])


def count_better_years(by_year, benchmark): # Counts the years in which each model has a smaller error than a benchmark

    better = {}
    for error in ["MAE", "RMSE"]:
        errors = by_year[error].unstack("model")
        better[error] = errors[models].lt(errors[benchmark], axis = 0).sum()

    return pd.DataFrame(better)


def choose_settings_by_year(predictions_by_setting, first_test_year): # Chooses the settings of each model with the years before each test year

    # For each test year, the setting with the lowest RMSE in the previous years is used.
    # The test year is never used to choose, so the predictions of each setting must start before the first test year.
    first_setting = list(predictions_by_setting.values())[0]
    result = first_setting[first_setting["year"] >= first_test_year].copy()

    for year in result["year"].unique():
        for model in models:
            # Error of each setting in the years before the test year
            past_errors = {}
            for setting, predictions in predictions_by_setting.items():
                past = predictions[predictions["year"] < year]
                past_errors[setting] = root_mean_squared_error(past["actual"], past[model])

            # Predictions of the test year with the best setting
            best_setting = pd.Series(past_errors).idxmin()
            checker = result["year"] == year
            result.loc[checker, model] = predictions_by_setting[best_setting][model]

    return result


# ------------------------------------------------------------------------------------------------------------------
#                                 Section for the confidence intervals by company
# This section, as in the cross-timed model, was developed and corrected with the help of AI Tools since I wasn't familiar 
# with the bootstrap method and after a misleading error. 
# ------------------------------------------------------------------------------------------------------------------

def draw_companies(number_of_companies, repetitions = 2000): # Draws companies at random with replacement (bootstrap by company)

    # The dividends of one company are related, so all of them are drawn together. Also used for the intervals of figures.ipynb.
    random = np.random.default_rng(random_state)

    draws = []
    for repetition in range(repetitions):
        draws.append(random.integers(0, number_of_companies, number_of_companies))

    return draws


def resample_companies(values, companies, repetitions = 2000): # Adds up the values of the companies drawn in each repetition, with one row per repetition

    totals = values.groupby(companies).sum()

    samples = []
    for drawn in draw_companies(len(totals), repetitions):
        samples.append(totals.to_numpy()[drawn].sum(axis = 0))

    return pd.DataFrame(samples, columns = totals.columns)


def table_error_reduction(predictions, benchmark): # Calculates how much each model reduces the error of a benchmark, in %

    # A positive value means that the model is better than the benchmark. The 95% confidence interval is obtained with a bootstrap by company.
    errors = predictions[[benchmark] + models].sub(predictions["actual"], axis = 0)
    absolute = errors.abs()
    squared = errors ** 2

    # The same companies are drawn for both errors
    absolute_samples = resample_companies(absolute, predictions["ticker"])
    squared_samples = resample_companies(squared, predictions["ticker"])

    rows = {}
    for model in models:
        # The number of dividends is the same in both errors, so it cancels out
        mae = 1 - absolute[model].sum() / absolute[benchmark].sum()
        mae_samples = 1 - absolute_samples[model] / absolute_samples[benchmark]
        rows[("MAE", model)] = [mae, mae_samples.quantile(0.025), mae_samples.quantile(0.975)]

        rmse = 1 - np.sqrt(squared[model].sum() / squared[benchmark].sum())
        rmse_samples = 1 - np.sqrt(squared_samples[model] / squared_samples[benchmark])
        rows[("RMSE", model)] = [rmse, rmse_samples.quantile(0.025), rmse_samples.quantile(0.975)]

    table = pd.DataFrame(rows, index = ["reduction", "ci_low", "ci_high"]).T * 100
    table.index.names = ["error", "model"]

    return table.sort_index(level = "error", sort_remaining = False)


def table_prediction_groups(predictions): # Compares the predicted and real ratios in five groups sorted by the prediction

    # The 95% confidence interval is obtained with a bootstrap by company
    rows = {}
    for model in models:
        # Groups of equal size. The order is used, because predictions can be equal.
        group = pd.qcut(predictions[model].rank(method = "first"), 5, labels = False) + 1
        for number, data in predictions.groupby(group):
            values = pd.DataFrame({"actual": data["actual"], "dividends": 1})
            samples = resample_companies(values, data["ticker"])
            averages = samples["actual"] / samples["dividends"]
            rows[(model, number)] = {
                "predicted": data[model].mean(),
                "actual": data["actual"].mean(),
                "ci_low": averages.quantile(0.025),
                "ci_high": averages.quantile(0.975),
            }
    table = pd.DataFrame(rows).T
    table.index.names = ["model", "group"]

    return table


# ------------------------------------------------------------------------------------------------------------------
#                             Section for the importance of the explanatory variables
# ------------------------------------------------------------------------------------------------------------------

def squared_errors_mixed(events, models_by_year, model_name, variables, repetitions): # Calculates the squared error of each test dividend when some variables are mixed at random

    # The values are mixed among the dividends of the same test year. The random order is the same for all the variables and models.
    results = []
    for year, year_models in models_by_year.items():
        test = events[events["ex_date"].dt.year == year]
        original = prepare_variables(test)
        random = np.random.default_rng(year)

        # One copy of the test year for each repetition, with the values mixed
        order = np.concatenate([random.permutation(len(test)) for _ in range(repetitions)])
        mixed = pd.concat([original] * repetitions)
        mixed[variables] = original[variables].to_numpy()[order]

        # Average squared error of each dividend in all the repetitions
        predicted = year_models[model_name].predict(mixed).reshape(repetitions, len(test))
        errors = predicted - test["price_adjustment_ratio"].to_numpy()
        results.append(pd.Series((errors ** 2).mean(axis = 0), index = test.index))

    return pd.concat(results)


def table_importance(events, models_by_year, repetitions = 50): # Measures how much each model needs each explanatory variable

    # The values of one variable are mixed at random in the test years. If the model uses the variable to predict well, its error increases.
    # The importance is the increase of the RMSE of all the test years together, with its 95% confidence interval (bootstrap by company).
    rows = {}
    for model in models:
        # Error without mixing any variable
        squared = pd.DataFrame({"original": squared_errors_mixed(events, models_by_year, model, [], 1)})

        # Error when each variable is mixed
        for name, variables in importance_groups.items():
            squared[name] = squared_errors_mixed(events, models_by_year, model, variables, repetitions)
        squared["dividends"] = 1

        # RMSE of all the test dividends and of each bootstrap sample
        samples = resample_companies(squared, events.loc[squared.index, "ticker"])
        rmse = np.sqrt(squared.mean())
        rmse_samples = np.sqrt(samples.div(samples["dividends"], axis = 0))

        for name in importance_groups:
            increase = rmse_samples[name] - rmse_samples["original"]
            rows[(model, name)] = {
                "importance": rmse[name] - rmse["original"],
                "ci_low": increase.quantile(0.025),
                "ci_high": increase.quantile(0.975),
            }

    table = pd.DataFrame(rows).T
    table.index.names = ["model", "variable"]

    return table


# ------------------------------------------------------------------------------------------------------------------
#                              Section for the coefficients of the linear regression
# ------------------------------------------------------------------------------------------------------------------

def table_coefficients(events, limit_share): # Estimates the linear regression with all the years, to interpret its coefficients

    # The variables are standardised: each coefficient is the change of the ratio when the variable increases by one standard deviation.
    variables = prepare_variables(events)
    variables = (variables - variables.mean()) / variables.std()
    ratios = limit_extremes(events["price_adjustment_ratio"], limit_share)

    # The standard errors allow the dividends of the same company to be related (clustered errors)
    companies = events["ticker"].astype("category").cat.codes
    regression = sm.OLS(ratios, sm.add_constant(variables)).fit(cov_type = "cluster", cov_kwds = {"groups": companies})

    interval = regression.conf_int()

    return pd.DataFrame({"coefficient": regression.params,"ci_low": interval[0],"ci_high": interval[1],"p_value": regression.pvalues,"r2_in_sample": regression.rsquared,})
