# Stock Price Prediction Using News Sentiment (AAPL)

A clean, end-to-end Machine Learning project that predicts Apple (`AAPL`) next-day stock closing prices by combining **historical Yahoo Finance market data** with **financial news sentiment analysis (VADER NLP)**.

---

## Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Features & Target](#features--target)
- [Model Results](#model-results)
- [Sample Predictions](#sample-predictions)
- [Repository Structure](#repository-structure)
- [How to Run](#how-to-run)
- [Tech Stack](#tech-stack)
- [Future Improvements](#future-improvements)

---

## Overview
Financial markets react to both **historical price trends** and **public news sentiment**. This project builds a leak-free regression pipeline that:
1. Cleans and aligns multi-article daily financial news with Yahoo Finance OHLCV market prices.
2. Scores headline sentiment using **VADER** (`vaderSentiment`).
3. Engineers rolling technical indicators (`SMA_5`, `SMA_20`, `Return_1d`, `Volatility_5d`).
4. Trains and compares **Lasso Regression**, **Linear Regression**, and **Ridge Regression** on a strict chronological split to predict next-day closing price (`Next_Day_Price`).

---

## Dataset
* **File:** `NEWS_YAHOO_stock_prediction.csv`
* **Raw Size:** `15,975` news & opinion articles × `13` columns (`0` missing values)
* **Date Coverage:** `2012-07-23` to `2020-01-27` (`AAPL`)
* **Columns Used:** `Date`, `ticker`, `category`, `title`, `Open`, `High`, `Low`, `Close`, `Adj Close`, `Volume`

---

## Project Workflow

1. **Date Bug Fix & Daily Aggregation:**
   * Raw date strings with `day <= 12` had month and day swapped (`YYYY-DD-MM`), which was corrected into `True_Date`.
   * Multiple articles published on the same trading date were grouped into **1 row per trading day** (`1,654` daily rows) before splitting so articles from the same day never leak across training and test sets.
2. **News Sentiment Analysis (VADER):**
   * Each article headline (`title`) is scored with VADER's `compound` polarity (`-1` bearish to `+1` bullish) and aggregated daily into mean sentiment (`Sent_Mean`) and article volume (`Article_Count`).
3. **Exploratory Data Analysis (EDA):**
   * Visualizes AAPL's historical `Adj Close` trajectory (`2012–2020`), daily return distribution, and feature correlation heatmap.
4. **Chronological Train-Test Split & Scaling:**
   * **Train Set:** `1,260` trading days (`2012-09-13` to `2018-06-29`)
   * **Test Set (Unseen):** `374` trading days (`2018-07-02` to `2020-01-24`)
   * `StandardScaler` is fit **only on the training set** and applied to the test set.
5. **Model Training & Evaluation:**
   * Evaluated using **R² Score**, **MAE ($)**, **RMSE ($)**, **MAPE (%)**, and **Price Accuracy (`100% - MAPE`)**.

---

## Features & Target

After dropping initial 20-day rolling-window warm-up rows and the final shifted row, the clean dataset has **`1,634` rows**.

| Category | Features (`12` Inputs) | Description |
| :--- | :--- | :--- |
| **Market OHLCV** | `Open`, `High`, `Low`, `Close`, `Adj_Close`, `Volume` | Daily Yahoo Finance price and trading volume |
| **Technical Indicators** | `Return_1d`, `SMA_5`, `SMA_20`, `Volatility_5d` | 1-day return, 5-day & 20-day moving averages, 5-day return volatility |
| **News Sentiment** | `Sent_Mean`, `Article_Count` | Daily average VADER headline polarity and daily news count |

* **Target (`y`):** `Next_Day_Price = Adj_Close.shift(-1)` — today's market and news features strictly predict **tomorrow's** Adjusted Close price (zero look-ahead leakage).

---

## Model Results

Evaluated on the unseen **374-day Test Set (`2018-07-02` to `2020-01-24`)**:

| Model | R² Score | MAE ($) | RMSE ($) | MAPE (%) | Price Accuracy (`100 - MAPE`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Lasso Regression** | **0.9892** | **0.65** | **0.92** | **1.31%** | **98.69%** |
| **Linear Regression** | 0.9889 | 0.65 | 0.93 | 1.32% | 98.68% |
| **Ridge Regression** | 0.9884 | 0.69 | 0.95 | 1.39% | 98.61% |

> **Why Linear / Regularized Models Work Well Here:** AAPL climbed from a training-period ceiling near `$48` up to `$78` in the test period. Linear and L1/L2 regularized models (`Lasso`, `LinearRegression`, `Ridge`) generalize and extrapolate cleanly across new price levels with an average error of just **`$0.65`** (`1.31%` MAPE).

---

## Sample Predictions

Examples directly from the unseen test set (`Lasso Regression`):

```text
Date           : 2019-08-23
Today Price    : $49.56 | Sentiment: -0.031
Predicted Next : $49.57 (UP)
Actual Next    : $50.51 (UP)

Date           : 2020-01-13
Today Price    : $77.76 | Sentiment: +0.158
Predicted Next : $77.71 (DOWN)
Actual Next    : $76.71 (DOWN)
```

---

## Repository Structure

```text
├── Stock_Price_Prediction_AAPL.ipynb   # Main end-to-end Jupyter notebook (with saved outputs & plots)
├── NEWS_YAHOO_stock_prediction.csv     # AAPL historical OHLCV & financial news dataset
├── requirements.txt                    # Required Python packages
├── README.md                           # Project documentation
└── .gitignore                          # Git ignore rules
```

---

## How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/nikhil6734/stock-price-prediction-news-sentiment.git
   cd stock-price-prediction-news-sentiment
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Open and run the notebook:**
   ```bash
   jupyter notebook Stock_Price_Prediction_AAPL.ipynb
   ```
   *(All cells are already executed with charts and tables saved inside the notebook; you can also run **Kernel → Restart & Run All** to reproduce every output.)*

---

## Tech Stack
* **Language:** Python 3
* **Data & Numerics:** `pandas`, `numpy`
* **NLP Sentiment:** `vaderSentiment`
* **Machine Learning:** `scikit-learn` (`StandardScaler`, `Lasso`, `LinearRegression`, `Ridge`)
* **Visualization:** `matplotlib`, `seaborn`
* **Environment:** Jupyter Notebook

---

## Future Improvements
* Replace lexicon-based VADER with a domain-specific financial language model such as **FinBERT**.
* Expand the pipeline across multiple stock tickers and major indices.
* Incorporate macroeconomic indicators (e.g., VIX volatility index, Treasury yields, and earnings release dates).
