# 📱 Mobile Phone Price Range Prediction

Predicting whether a mobile phone falls into the **low, medium, high or very high** price tier from its hardware specifications, and finding out which specs actually drive price.

**Best model:** Logistic Regression, **98.5% accuracy** and 0.985 macro-F1 on a held-out test set (96.1% in 5-fold cross-validation).

---

## Business problem

Bob is launching a new mobile company and wants to compete with brands like Apple and Samsung, but has no principled way to price his phones. Using sales data from many manufacturers, this project:

1. Analyses the data and documents its quality and patterns.
2. Builds a model that predicts a phone's price range from its specs.
3. Explains which features matter most and how Bob can use the model to make pricing and product decisions.

The target `price_range` is `0` (low), `1` (medium), `2` (high) or `3` (very high). The task is to predict the *tier*, not the exact price.

## Dataset

- **File:** `datasets_11167_15520_train.csv`
- **Size:** 2,000 phones, 20 features, 1 target. No missing values, no duplicates.
- **Target:** perfectly balanced, 500 phones per class.
- **Features:** battery power, RAM, internal memory, screen size and resolution, camera megapixels, number of cores, clock speed, weight, depth, talk time, and binary flags (Bluetooth, dual SIM, 3G, 4G, touch screen, WiFi).

## Approach

| Step | What was done |
|---|---|
| Data quality | Found hidden missing values: `sc_w = 0` for 180 phones and `px_height = 0` for 2 phones (physically impossible). Imputed with the median of non-zero training values. |
| EDA | Univariate, outlier, correlation, multivariate and interaction analysis. |
| Feature engineering | Total pixels, screen area, pixel-density proxy, volume, battery per gram. |
| Leakage control | Cleaning, feature creation and scaling live in scikit-learn pipelines and are fitted only on training folds. |
| Model comparison | Logistic Regression, SVM, KNN, Decision Tree, Random Forest, Gradient Boosting, XGBoost with stratified 5-fold CV. |
| Tuning | `GridSearchCV` on the top candidates. |
| Evaluation | 80/20 stratified hold-out used once, plus confusion matrix and error diagnostics. |
| Explainability | Permutation importance, Random Forest importance and logistic regression coefficients. |

## Results

| Model | Test accuracy | Test macro-F1 |
|---|---|---|
| **Logistic Regression (tuned)** | **0.985** | **0.985** |
| SVM, linear kernel (tuned) | 0.978 | 0.978 |
| Gradient Boosting (tuned) | 0.930 | 0.930 |

Baseline cross-validation accuracy before tuning: Logistic Regression ~95%, XGBoost ~90%, Random Forest ~90%, Gradient Boosting ~90%, SVM (RBF) ~88%, Decision Tree ~82%, KNN ~58%.

Only 6 of 400 test phones were misclassified, and every error was to an **adjacent** price tier.

### Key findings

- **RAM is by far the strongest driver of price** (correlation of about 0.92 with the price range). RAM alone gives about 75% accuracy.
- **Battery power and screen resolution** (pixel width and height) refine the prediction at tier boundaries. RAM + battery + resolution alone reach about 96%.
- Bluetooth, WiFi, dual SIM, number of cores, clock speed and similar features have almost no influence on the tier.
- A **linear model beats tree ensembles** here because the relationship between specs and tier is close to linear and the dataset is small.

### Why Logistic Regression for production

Highest accuracy and macro-F1 with low variance, fast to train and predict, interpretable coefficients, and probability outputs that can be used to flag low-confidence predictions for review.

## Business recommendations

- Use the model to check which tier a planned spec sheet will land in **before launch**.
- Invest in RAM, battery and display resolution to move between tiers. Do not rely on connectivity flags to justify a higher price.
- Score competitor phones with the same model to find over- and under-priced devices.
- Save cost on low-impact specs such as weight, depth and camera megapixels beyond market norms.

## Limitations

- The model predicts a price **tier**, not an exact price.
- There is no brand, region, launch-date or competitor information in the data.
- The feature distributions look synthetic, so performance should be validated on real market data before it is used for launch decisions.
- Feature importance shows association, not causation.

## Repository structure

```
.
├── Cellphone_Price_Prediction.ipynb   # Full analysis, modelling and reports
├── datasets_11167_15520_train.csv     # Dataset
├── requirements.txt                   # Python dependencies
└── README.md
```

The notebook contains, in order: the data analysis report, modelling, the business report with feature importance, the model comparison report, and the report on challenges faced.

## How to run

```bash
git clone https://github.com/adawasthee-crypto/cellphone-price-prediction.git
cd cellphone-price-prediction
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Cellphone_Price_Prediction.ipynb
```

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn, Jupyter.

## Author

**Aaditya Deo Awasthee**
GitHub: [@adawasthee-crypto](https://github.com/adawasthee-crypto)
