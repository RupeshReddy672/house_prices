# House Price Prediction with Regularized Regression

Predicting the sale prices of homes in Ames, Iowa, from 79 descriptive features, using Kaggle's "House Prices - Advanced Regression Techniques" competition. The project covers careful handling of missing data, a log-transformed target, feature engineering, regularized linear models (Ridge and Lasso), tree ensembles, model blending, an error analysis in dollars, and a scored Kaggle submission.

| | |
|---|---|
| **Problem** | Regression: predict a house's sale price |
| **Data** | 1,460 labeled houses (`train.csv`), 1,459 unlabeled houses scored by Kaggle (`test.csv`); 79 features |
| **Metric** | RMSE on the logarithm of the price (Kaggle's metric; lower is better) |
| **Best cross-validated RMSE** | **0.1097** (Lasso + gradient boosting blend) |
| **Typical error** | **5.4%**, or **8,670 dollars**, for the median house |
| **Best Kaggle public score** | **0.12531** (Lasso alone) |
| **Baselines** | 0.3999 (always predict the median), 0.1755 (two-feature linear regression) |
| **Stack** | Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Jupyter |

---

## Table of contents

1. [Results at a glance](#results-at-a-glance)
2. [The data](#the-data)
3. [Missing values: when "missing" is not missing](#missing-values-when-missing-is-not-missing)
4. [The target: why predict the log of the price](#the-target-why-predict-the-log-of-the-price)
5. [What drives house prices](#what-drives-house-prices)
6. [Outliers](#outliers)
7. [Feature engineering](#feature-engineering)
8. [Method](#method)
9. [Model comparison](#model-comparison)
10. [Why plain linear regression failed](#why-plain-linear-regression-failed)
11. [Regularization: Ridge and Lasso](#regularization-ridge-and-lasso)
12. [What the model learned](#what-the-model-learned)
13. [Error analysis in dollars](#error-analysis-in-dollars)
14. [Kaggle submission](#kaggle-submission)
15. [Limitations](#limitations)
16. [Next steps](#next-steps)
17. [How to run](#how-to-run)
18. [Project structure](#project-structure)
19. [What I learned](#what-i-learned)

---

## Results at a glance

![Model comparison](images/model_comparison.png)

| Model | 5-fold CV RMSE (log price) | Kaggle public score |
|---|---|---|
| Always predict the median | 0.3999 | |
| Linear regression, `OverallQual` only | 0.2284 | |
| Linear regression, `OverallQual` + `TotalSF` | 0.1755 | |
| Linear regression, all 277 columns | 0.1549 (unstable: folds from 0.104 to 0.263) | |
| Random forest | 0.1354 | |
| Gradient boosting | 0.1188 | |
| Ridge (alpha = 10) | 0.1125 | |
| **Lasso (alpha = 0.0005)** | 0.1110 | **0.12531** |
| **Lasso + gradient boosting blend** | **0.1097** | 0.12610 |

**Headline findings:**
- A regularized linear model on a log target, with carefully prepared features, beats random forests and gradient boosting on this dataset.
- The blend had the best cross-validation score, but **Lasso alone scored slightly better on Kaggle** (0.12531 against 0.12610). The difference (0.0008) is far smaller than the fold-to-fold variation, so the two are effectively tied, and the simpler model is the sensible choice. This is the same lesson as my [Titanic project](https://github.com/RupeshReddy672/titanic-survival), where logistic regression edged out a tuned random forest.
- For a typical house, the estimate is within **5.4%** of the sale price; **77%** of estimates are within 10% and **94%** within 20%.

---

## The data

The Ames Housing dataset, compiled by Dean De Cock, describes residential sales in Ames, Iowa, from 2006 to 2010.

- **1,460 training houses** with `SalePrice`; **1,459 test houses** without it.
- **79 features**: 43 text columns and 36 numeric ones (excluding `Id` and the target).
- Sale prices range from 34,900 to 755,000 dollars (median 163,000; mean 180,921).

| Feature group | Examples |
|---|---|
| Size | `GrLivArea`, `TotalBsmtSF`, `1stFlrSF`, `2ndFlrSF`, `LotArea`, `GarageArea` |
| Quality and condition | `OverallQual` (1 to 10), `ExterQual`, `KitchenQual`, `BsmtQual` (Ex, Gd, TA, Fa, Po) |
| Age | `YearBuilt`, `YearRemodAdd`, `YrSold` |
| Location | `Neighborhood` (25 areas), `MSZoning` |
| Rooms | `FullBath`, `HalfBath`, `BedroomAbvGr`, `TotRmsAbvGrd` |
| Sale | `SaleType`, `SaleCondition` |

---

## Missing values: when "missing" is not missing

19 training columns have gaps, some in almost every row (`PoolQC` is blank for 1,453 of 1,460 houses). Reading the data dictionary shows that **most blanks are not missing data at all**: `NA` in `PoolQC` means "no pool", in `GarageType` "no garage", and so on.

I checked this against the data rather than assuming it:

| Check | Result |
|---|---|
| Houses with a blank `GarageType` | 81, and all 81 have `GarageArea` = 0 |
| Houses with a blank `BsmtQual` | 37, and all 37 have `TotalBsmtSF` = 0 |
| Blank `PoolQC` | 1,453, exactly the 1,453 houses with `PoolArea` = 0 |
| Blank `FireplaceQu` | 690, exactly the 690 houses with `Fireplaces` = 0 |

**A pandas trap:** `MasVnrType` (masonry veneer) appears to have 872 missing values. In the raw file, 864 of them are the word **"None"**, a real category meaning "no veneer", which pandas converts to missing by default. Only 8 are truly unknown.

Every column with gaps was assigned to one of three groups:

| Group | Meaning | Columns | Treatment |
|---|---|---|---|
| Absent feature, text | NA means the house doesn't have it | 15 columns (`PoolQC`, `Alley`, `Fence`, `FireplaceQu`, `MasVnrType`, garage and basement text columns...) | Filled with `"None"` |
| Absent feature, number | No basement or garage, so its size is 0 | 9 columns (`MasVnrArea`, basement areas and bathroom counts, `GarageCars`, `GarageArea`) | Filled with `0` |
| Genuinely unknown | The value exists but wasn't recorded | `LotFrontage`, `Electrical`, and scattered single gaps in test | Median or most frequent value, **learned inside the pipeline** |

The first two groups use only each house's own row, so they are safe to apply before splitting. The third uses statistics from many houses, so it lives inside the scikit-learn pipeline to avoid data leakage. `GarageYrBlt` (blank for houses without garages, and 0.83 correlated with `YearBuilt`) and `Utilities` (identical for 1,459 of 1,460 houses) were dropped.

---

## The target: why predict the log of the price

![Price distribution](images/price_distribution.png)

Sale prices have a long right tail (skew **1.88**). Their logarithm is nearly symmetric (skew **0.12**). All models predict `log(1 + price)`, and predictions are converted back to dollars with the inverse function at the end. Three reasons:

1. **It matches the metric.** Kaggle scores RMSE on log prices, so training on log prices optimizes exactly what is evaluated.
2. **Errors become percentages.** Missing a 100k house by 10k counts the same as missing a 500k house by 50k. On the raw scale, expensive houses would dominate the error.
3. **Linear models fit better.** Price effects are multiplicative (each step up in quality raises the median price by 20% to 45%); logs turn multiplication into addition.

---

## What drives house prices

**Top correlations with sale price:**

| Feature | Correlation |
|---|---|
| `OverallQual` | 0.791 |
| `GrLivArea` | 0.709 |
| `GarageCars` | 0.640 |
| `GarageArea` | 0.623 |
| `TotalBsmtSF` | 0.614 |
| `1stFlrSF` | 0.606 |

Quality and size dominate, and several features nearly duplicate each other (`GarageCars` and `GarageArea`; `GrLivArea` and `TotRmsAbvGrd`). That collinearity matters later.

**Quality:** median prices rise from 50,150 dollars at quality 1 to 432,390 at quality 10.

![Neighborhood prices](images/neighborhood_prices.png)

**Location:** median prices range from 88,000 (MeadowV) to 315,000 (NridgHt) across 25 neighborhoods, a factor of more than 3.

---

## Outliers

![Living area outliers](images/living_area_outliers.png)

Two houses stand far from the trend: **Ids 524 and 1299**, the two largest homes in the data (4,676 and 5,642 square feet), both top quality, sold for 184,750 and 160,000 dollars, below the median. Both are `Partial` sales (unfinished when assessed) in the Edwards neighborhood. The dataset's author recommends removing houses over 4,000 square feet for this reason.

I removed them from training and **measured the effect** instead of assuming it: Lasso, scored only on the 1,458 normal houses, had an RMSE of **0.1155** when trained with the outliers and **0.1121** without them. The two partial sales were teaching the model that very large, top-quality houses are cheap.

---

## Feature engineering

One `prepare()` function, applied identically to `train.csv` and `test.csv`:

| Change | Detail | Why |
|---|---|---|
| **Ordinal encoding** | 10 quality columns mapped to numbers: None 0, Po 1, Fa 2, TA 3, Gd 4, Ex 5 | Keeps the order (Excellent > Good > Typical) and uses 1 column instead of 6 |
| **`MSSubClass` as text** | Building-type codes (20, 60, 120...) treated as categories | They are labels, not quantities |
| **`TotalSF`** | Basement + first floor + second floor | Correlation with log price **0.825**, higher than any single size column and even `OverallQual` (0.821) |
| **`TotalBath`** | Full baths + half of half baths, above ground and in the basement | One number instead of four |
| **`HouseAge`** | Year sold - year built | Age at sale |
| **`RemodAge`** | Year sold - year remodeled | Time since the last renovation |
| **`TotalPorchSF`** | Sum of the 5 porch and deck areas | Five sparse columns combined |

After preparation: **82 columns** (49 numeric, 33 categorical).

---

## Method

```
prepare()  →  fill absent features, ordinal quality, new features, drop 3 columns
     ↓
ColumnTransformer
├── numeric (49)      → median imputation → PowerTransformer (Yeo-Johnson, standardized)
└── categorical (33)  → most-frequent imputation → one-hot encoding
     ↓
277 columns  →  model  →  log price
```

- **`PowerTransformer`** makes each skewed numeric feature (like `LotArea` or `TotalSF`) closer to bell-shaped and standardizes it, which helps linear models and makes regularization penalties fair across features.
- **Everything statistical is learned inside the pipeline**, from the training folds only, so cross-validation scores are leak-free.
- **5-fold cross-validation** (`KFold`, shuffled, `random_state=42`), with the same folds for every model.
- **Hyperparameters** (`alpha` for Ridge and Lasso) chosen by grid search with the same cross-validation.
- **Final models** refit on all 1,458 training houses before predicting the test set.

---

## Model comparison

| Model | Mean CV RMSE | Std | Fold scores |
|---|---|---|---|
| Linear regression | 0.1549 | 0.0556 | 0.2631, 0.1382, 0.1292, 0.1398, 0.1042 |
| Ridge (alpha 10) | 0.1125 | 0.0082 | 0.1143, 0.1119, 0.1198, 0.1192, 0.0971 |
| Lasso (alpha 0.0005) | 0.1110 | 0.0074 | 0.1094, 0.1125, 0.1203, 0.1148, 0.0982 |
| Random forest (300 trees) | 0.1354 | 0.0065 | 0.1439, 0.1267, 0.1399, 0.1372, 0.1293 |
| Gradient boosting (1,000 trees, depth 3, learning rate 0.05) | 0.1188 | 0.0060 | 0.1163, 0.1111, 0.1207, 0.1292, 0.1169 |
| **Lasso + gradient boosting (simple average)** | **0.1097** | **0.0059** | 0.1070, 0.1071, 0.1159, 0.1170, 0.1014 |

**Why the tree models trailed:** with a log target and power-transformed features, the main structure (price rising smoothly with size and quality) is close to linear, which a regularized linear model captures directly. Random forests cannot predict beyond the price range they have seen and blur strong linear trends by averaging. Gradient boosting came closer but fit the training data very tightly (training RMSE 0.029), a sign of some overfitting.

**Why the blend helped (slightly):** Lasso and gradient boosting make different mistakes, so their average makes fewer large ones. The gain over Lasso alone (0.0013) is within fold-to-fold noise.

---

## Why plain linear regression failed

| | Training RMSE | Validation RMSE |
|---|---|---|
| Linear regression, 5 folds | 0.085 to 0.091 | **0.104 to 0.263** |

On its training folds, plain linear regression looked excellent; on new houses it was poor and wildly unstable. With 277 columns for 1,458 houses, many of them near-duplicates or rare one-hot categories present in only a handful of houses, unregularized regression assigns large, offsetting weights that fit the training rows but fail on new ones.

**A version-dependent example:** with scikit-learn 1.6, one fold's validation RMSE was **401,561**. Only 7 houses have a pool, and the power transformation of the nearly-all-zero pool columns produced an extreme value for one validation house that had one; the unregularized model then multiplied it by a large weight. Ridge and Lasso were unaffected (Lasso: 0.1112 on that version), which illustrates exactly why regularization matters.

---

## Regularization: Ridge and Lasso

Both add a penalty on the size of the weights to the error being minimized; `alpha` sets its strength.

| Ridge alpha | CV RMSE | | Lasso alpha | CV RMSE |
|---|---|---|---|---|
| 0.1 | 0.1248 | | 0.0001 | 0.1162 |
| 1 | 0.1172 | | 0.0003 | 0.1119 |
| 3 | 0.1141 | | **0.0005** | **0.1110** |
| **10** | **0.1125** | | 0.001 | 0.1128 |
| 30 | 0.1128 | | 0.003 | 0.1206 |
| 100 | 0.1155 | | 0.01 | 0.1265 |
| 300 | 0.1209 | | | |

Both curves are U-shaped: too little penalty overfits, too much underfits. Regularization cut the error from 0.1549 to 0.1110 and made the fold scores stable.

- **Ridge (L2)** shrinks all weights; correlated features share credit instead of fighting.
- **Lasso (L1)** sets many weights to exactly zero: it kept **105 of 277** columns, acting as automatic feature selection.

---

## What the model learned

![Lasso coefficients](images/lasso_coefficients.png)

Because the target is log price, each coefficient is roughly a percentage effect (exactly `exp(coefficient) - 1`).

| Raises the price | Coefficient | Lowers the price | Coefficient |
|---|---|---|---|
| `TotalSF` | +0.107 | `MSZoning_C (all)` (commercial zoning) | -0.282 |
| Neighborhood: Crawford | +0.101 | `HouseAge` | -0.035 |
| Neighborhood: Stone Brook | +0.101 | `MSZoning_RM` (medium-density residential) | -0.034 |
| `Functional_Typ` (no defects) | +0.068 | `SaleCondition_Abnorml` | -0.034 |
| `OverallQual` | +0.065 | No central air | -0.033 |
| Brick-face exterior | +0.063 | Neighborhood: Edwards | -0.027 |
| Neighborhood: Northridge Heights | +0.061 | | |
| `GrLivArea` | +0.056 | | |

**Reading it:** a house in Crawford sells for about **10.6%** more than an otherwise identical house elsewhere; a house about one standard deviation larger in total square footage sells for about **11%** more.

**Cautions:**
- The commercial-zoning effect (about 25% lower) rests on only **10 training houses** (median price 74,700), so it is strong but thinly supported.
- Coefficients describe associations in correlated data, not proven causes.

---

## Error analysis in dollars

![Predicted vs actual](images/predicted_vs_actual.png)

Out-of-fold predictions from the blend (each house predicted by a model that never saw it):

| Measure | Value |
|---|---|
| Median absolute error | **8,670 dollars** |
| Mean absolute error | 13,077 dollars |
| Median percentage error | **5.4%** |
| Estimates within 10% of the true price | **76.7%** |
| Estimates within 20% | **94.1%** |

**All 8 worst misses were overestimates**, mostly of very cheap houses and unusual sales:

| Id | Actual | Predicted | Error | Sale condition |
|---|---|---|---|---|
| 633 | 82,500 | 181,354 | +120% | Family |
| 31 | 40,000 | 80,229 | +101% | Normal |
| 1325 | 147,000 | 291,062 | +98% | Partial |
| 463 | 62,383 | 121,200 | +94% | Normal |
| 496 | 34,900 | 63,913 | +83% | Abnorml |

**Accuracy depends strongly on the type of sale:**

| Sale condition | Median error | Houses |
|---|---|---|
| Normal | 5.0% | 1,198 |
| Partial (new, unfinished) | 5.9% | 123 |
| Abnorml (foreclosure, short sale, trade) | 10.0% | 101 |
| Alloca (allocation, linked properties) | 13.5% | 12 |
| Family (sale between relatives) | 15.0% | 20 |

The model estimates **market value** from the house's features. Foreclosures and family sales are often priced below market value for reasons no column records, so that is where the model and the recorded price disagree. House 633, a quality-7 home sold within a family for 82,500 dollars, is the clearest example.

---

## Kaggle submission

![Kaggle scores](images/kaggle_score.png)

| File | Model | CV RMSE | Kaggle public score |
|---|---|---|---|
| `submission_lasso.csv` | Lasso | 0.1110 | **0.12531** |
| `submission.csv` | Lasso + gradient boosting blend | 0.1097 | 0.12610 |

**Why the Kaggle scores are higher (worse) than cross-validation:**
- The test houses are a different sample, and hyperparameters were chosen on the same folds that produced the CV scores, which builds in slight optimism.
- **One test house is a likely large miss.** House 2550 (5,095 square feet, quality 10, Edwards, a `Partial` sale in 2007) matches the profile of the two outliers removed from training. Both models predict a very high price for it (820,920 dollars for the blend, 893,077 for Lasso), while its two look-alikes sold for 160,000 to 185,000. Because RMSE squares errors, a single miss like this noticeably raises the score. I chose not to hand-adjust it, keeping the model general, and I document it here instead.

**Why Lasso edged out the blend on Kaggle:** the difference is 0.0008, well within the noise of the CV scores (standard deviations around 0.006 to 0.007). The two are tied, and Lasso is simpler, faster and fully explainable, so it is the model I would deploy.

---

## Limitations

- **Small sample from one city and period.** 1,460 sales from Ames, 2006 to 2010; the model will not transfer to other markets without retraining.
- **Non-market sales** (foreclosures, family sales) are predicted much less accurately, because nothing in the features signals a below-market price.
- **Optimistic tuned scores.** Hyperparameters were chosen on the same folds used to report CV results; nested cross-validation would remove this bias.
- **Simple imputation.** `LotFrontage` is filled with one overall median; a per-neighborhood median would be more realistic.
- **Outlier policy.** Removing the two partial sales improved predictions for normal houses but left the model unable to price test house 2550 correctly.
- **Version sensitivity.** `PowerTransformer` behaves differently across scikit-learn versions on nearly constant columns (the pool features).

---

## Next steps

- Fill `LotFrontage` by neighborhood median inside the pipeline (a custom transformer).
- Try XGBoost or LightGBM, tuned under the same cross-validation.
- Weighted blends (for example 70% Lasso, 30% boosting), evaluated with nested cross-validation.
- Drop or bin near-constant columns (pool, 3-season porch) before the power transformation.
- Error analysis by neighborhood to find systematically over- or under-priced areas.
- A Streamlit price estimator where a user enters a neighborhood, size and quality.

---

## How to run

```bash
git clone https://github.com/RupeshReddy672/house-prices.git
cd house-prices

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook house_prices.ipynb
```

Choose **Kernel → Restart & Run All**. Every random step uses `random_state=42`. Results in this README were produced with scikit-learn 1.9; scikit-learn 1.6 gives the same results for Ridge, Lasso and the blend to about the third decimal (see [Why plain linear regression failed](#why-plain-linear-regression-failed) for the one difference).

---

## Project structure

```
house-prices/
├── data/
│   ├── train.csv                  # 1,460 labeled houses (Kaggle)
│   ├── test.csv                   # 1,459 unlabeled houses (Kaggle)
│   ├── data_description.txt       # meaning of every column and code
│   └── sample_submission.csv
├── images/
│   ├── price_distribution.png
│   ├── neighborhood_prices.png
│   ├── living_area_outliers.png
│   ├── model_comparison.png
│   ├── lasso_coefficients.png
│   ├── predicted_vs_actual.png
│   └── kaggle_score.png
├── house_prices.ipynb             # the full analysis
├── submission.csv                 # blend (Kaggle 0.12610)
├── submission_lasso.csv           # Lasso (Kaggle 0.12531)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## What I learned

- **Read the data dictionary before filling anything.** Most "missing" values here were facts ("no pool", "no garage"), and pandas silently turned 864 real "None" answers into blanks.
- **Transform skewed targets.** Predicting log price matched the metric, made errors proportional, and made the relationships close to linear.
- **Regularization is essential with many, correlated features.** Plain linear regression was unstable (and, on one library version, exploded); Ridge and Lasso fixed it with a single hyperparameter.
- **Lasso doubles as feature selection**, keeping 105 of 277 columns.
- **Simple models are hard to beat on well-prepared tabular data.** Lasso beat random forests and boosting in cross-validation and beat the blend on Kaggle.
- **Justify data removal with measurements**, and follow its consequences through to the test set (house 2550).
- **Translate metrics for people:** "a median error of 8,670 dollars, 77% within 10%" means more than "RMSE 0.1097".
- **Where a model fails is as informative as its score:** non-market sales are the main source of large errors.

---

## Data credit

Data from the Kaggle competition [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques), based on the Ames Housing dataset compiled by Dean De Cock (*Journal of Statistics Education*, 2011).

**Author:** Rupesh Reddy Loka · [LinkedIn](https://www.linkedin.com/in/rupesh-reddy-loka/) · [GitHub](https://github.com/RupeshReddy672)
