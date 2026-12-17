<div align="center">

<img src="assets/hero.svg" alt="Animated gold coin and rising price line" width="100%"/>

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random_Forest-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-data-150458?logo=pandas&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-plots-4C72B0)
![Colab](https://img.shields.io/badge/Google_Colab-notebook-F9AB00?logo=googlecolab&logoColor=white)
![Test R2](https://img.shields.io/badge/Test_R%C2%B2-0.991-FF3D8B)

### 🪙 Can the stock market, oil, silver and the euro tell us the price of gold?

**A regression project that estimates the gold ETF price (GLD) from four other market prices, using a Random Forest.**

[📖 Overview](#-overview) • [📊 Dataset](#-dataset) • [🔬 Insights](#-exploratory-data-analysis) • [🧠 Model](#-model--results) • [🚧 Limitations](#-limitations) • [🔭 Future Scope](#-future-scope)

</div>

---

## 📖 Overview

Gold prices move with other markets: investors shift money between gold, silver, oil, stocks and currencies. This notebook tests how much of the gold price can be explained by the other four.

<p align="center">
  <img src="assets/pipeline.svg" alt="Project pipeline" width="100%"/>
</p>

## 📊 Dataset

`gld_price_data.csv`: daily prices from **2 Jan 2008 to 16 May 2018**, shared on Kaggle.

| Property | Value |
|---|---|
| 📐 Shape | 2,290 rows × 6 columns |
| 🕳️ Missing values | None |
| 🎯 Target | `GLD` (mean ≈ 122.7, minimum 70) |

| Column | Meaning |
|---|---|
| `Date` | Trading day (dropped before training) |
| `SPX` | S&P 500 stock index |
| `GLD` | Gold ETF price (**target**) |
| `USO` | United States Oil Fund price |
| `SLV` | Silver ETF price |
| `EUR/USD` | Euro to US dollar exchange rate |

## 🔬 Exploratory Data Analysis

<p align="center">
  <img src="assets/correlation.svg" alt="Correlation of each input with GLD" width="100%"/>
</p>

- 🟡 **Silver (+0.87)** is by far the strongest partner of gold.
- 🔴 **Oil (−0.19)** is weakly negative; **SPX (+0.05)** and **EUR/USD (−0.02)** are close to zero on their own.

<table>
  <tr>
    <td align="center"><b>Correlation heatmap</b><br/><img src="assets/correlation_heatmap.png" alt="Correlation heatmap" width="100%"/></td>
    <td align="center"><b>GLD price distribution</b><br/><img src="assets/gld_distribution.png" alt="Distribution of GLD price" width="100%"/></td>
  </tr>
</table>

## 🧠 Model & Results

```python
X = gold_dataset.drop(['Date', 'GLD'], axis=1)   # SPX, USO, SLV, EUR/USD
Y = gold_dataset['GLD']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=69)
regressor = RandomForestRegressor(n_estimators=1000)
regressor.fit(X_train, Y_train)
```

A Random Forest averages many decision trees, so it handles non-linear relationships without feature scaling.

<p align="center">
  <img src="assets/results.svg" alt="Test R2 of 0.991" width="100%"/>
</p>

| Metric | Score |
|---|:---:|
| 🧪 R² on test data (458 days) | **0.9911** |

The notebook plots actual against predicted prices for the test set:

<p align="center">
  <img src="assets/actual_vs_predicted.png" alt="Actual vs predicted GLD price" width="70%"/>
</p>

## 📁 Project Structure

```
.
├── Gold_Price_Prediction.ipynb   # full workflow
├── gld_price_data.csv            # dataset (download separately)
├── assets/                       # SVGs and plots used in this README
└── README.md
```

## 🔧 Getting Started

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook Gold_Price_Prediction.ipynb
```

Place `gld_price_data.csv` in the project folder and change the Colab path in the notebook:

```python
gold_dataset = pd.read_csv('gld_price_data.csv')   # was '/content/gld_price_data.csv'
```

## 🚧 Limitations

- **Not a forecast.** The model estimates GLD from the *same day's* other prices. It does not predict tomorrow's gold price.
- **Shuffled split on time-ordered data.** Neighbouring days land in both train and test sets, which makes 0.991 optimistic. A split by date (train on earlier days, test on later ones) is a stricter test.
- **One metric, test set only.** No training score, MAE or RMSE is reported.
- **Silver does most of the work** (correlation 0.87), and the data covers only 2008 to 2018.

## 🔭 Future Scope

- Split chronologically and report MAE / RMSE alongside R².
- Compare with Linear Regression and Gradient Boosting, and check feature importance.
- Predict *next-day* GLD from lagged prices for a real forecasting task.

## 📚 Acknowledgements

Daily price data shared on Kaggle (`gld_price_data.csv`). Built with scikit-learn, pandas, NumPy, Matplotlib and Seaborn.

<div align="center">

🪙 If you found this project useful, please give it a ⭐

</div>
