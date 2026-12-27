# Ex-Dividend Price Adjustment

Analysis of ex-dividend price adjustments in Spanish and US equities.

Semester project for Advanced Data Analytics, HEC Lausanne.

## Research objective

In theory, a share price falls by the amount of the dividend on its ex-dividend date. But in practice, the observed fall is often different. This phenomenon drove my attention and designed this project to measures the difference and study whether it can be explained and predicted.

**Research questions**

1. What determines how far a share price falls on its ex-dividend date?
2. Can this adjustment be predicted better than with the theoretical rule that the price falls by the dividend amount?
3. Do companies like Santander and BBVA behave differently in Madrid and in New York, where they trade as ADRs?
4. By petition of the TA, are the results different in independent firms from the United States?

## Data and method

**Research period:** 2011-2025. The data starts in 2010 for sufficient content to analise.

| Sample | Companies | Use |
|---|---|---|
| Spain | Dividend-paying members of the IBEX 35 on 31 December 2025 | Descriptive analysis and models |
| United States | Dividend-paying members of the S&P 100 on 31 December 2025 | Descriptive analysis and models |
| ADRs | Santander and BBVA in New York | Descriptive comparison with the Madrid shares |

The ADRs have too few dividends to estimate separate models.

**Models used:** linear regression, random forest and Gaussian process. They are compared with two benchmarks: the theoretical value (ratio equal to 1) and the historical mean. Each year from 2016 to 2025 is predicted only with data from the years before it.

**Main limitation:** the company lists are fixed at the end of the period, so companies that left the indices earlier are not included (survivorship bias). The other limitations are explained in the notebooks.

## Steps for Installing:

Python 3.12 or later is required. The project was developed with Python 3.14.

**1. Download the repository**

```bash
git clone https://github.com/ayarza03/Ex_Dividend_Price_Adjustment.git
cd Ex_Dividend_Price_Adjustment
```

**2. Create and activate the virtual environment**

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**3. Install the packages**

```bash
python -m pip install -r requirements.txt
```
## Notebooks

Run the notebooks in this order, because each one uses the files created before it.

| Order | Notebook | What it does | What it creates |
|---|---|---|---|
| 1 | `data_acquisition.ipynb` | Gets daily prices, dividends and splits | --> Four CSV files in `data/raw/` |
| 2 | `data_preparation.ipynb` | Cleans data provided, identifies the dividends and calculates variables | --> `dividend_events.csv` and `event_study_prices.csv` in `data/processed/` |
| 3 | `figures.ipynb` | First analysis. Describes the samples and compares Spain, the United States and the ADRs | --> Figures 1-9 and tables 1-6 in `figures/` |
| 4 | `models.ipynb` | Estimates the models and compares them with the benchmarks | --> Figures 10-13 and tables 7-12 in `figures/` |

Remark: The datasets are not included in this repository. The first two notebooks create them.

## Data source

All the market data comes from Yahoo Finance and is downloaded with `yfinance`. A `_provenance.txt` file next to each raw dataset records the download date, the period and the parameters.

Remark: Yahoo Finance may correct its past data. With so, a new download can give slightly different results.

**The datasets are not on GitHub.** All the CSV files in `data/raw/` and `data/processed/` are excluded with `.gitignore`, because Yahoo Finance may not allow the redistribution of its data. After cloning the repository, these folders contain no datasets until the notebooks are run. The CSV tables in `figures/` only contain results, so they are not excluded.
