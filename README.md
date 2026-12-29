# Predicting Median House Values in California

**Course:** Introduction to Machine Learning Lab (1BECL307B / 1BECL406B)  
**Batch:** G10 | **Problem:** P10  
**Guide:** Prof. Anil B. Gavade, Dept. of ECE, KLS Gogte Institute of Technology, Belagavi

## Batch members
| USN | Name |
|---|---|
| 2GI25EC120 | Sanskar Suresh Gurav |
| 2GI25EC123 | Savni Pawar |
| 2GI25EC124 | Sejal Ghanasham Patil |
| 2GI25EC125 | Sharon Angela Gonsalves |

## Dataset
[scikit-learn California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html): 20,640 census districts, eight numerical inputs: MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude. Target: MedHouseVal in units of $100,000.

Official fetch returned HTTP 403 during local execution; we used [this pinned public CSV mirror](https://github.com/klaytoncastro/idp-machinelearning/blob/9adeac58a79d4f16e32bc68dc5ecd25b0a9d77f3/california/california_housing.csv) (Git blob SHA 086163baa3402c03f825e116a24d7a07f0946de3; 20,640 × 9). The raw dataset is not included. The official source could not be independently downloaded for byte-for-byte comparison.

## Methods (linear regression family only)
1. EDA and preprocessing, 80:20 random split, training-only scaling.
2. Simple linear regression: gradient descent from scratch, closed form and scikit-learn.
3. Multiple and polynomial regression (degree 1–3, 10-fold CV).
4. IQR, z-score, residual and target-cap removal, F-test and RFE.
5. Ridge and Lasso; 10-fold CV with fold-wise preprocessing, coefficient paths, Ridge polynomial models.

## Results (same 4,128-record test set)
| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Simple GD | 0.62991 | 0.84209 | 0.45886 |
| Multiple OLS | 0.53320 | 0.74558 | 0.57579 |
| Polynomial 2 | 0.46700 | 0.68140 | 0.64568 |
| Polynomial 3 | 0.53868 | 5.04055 | -18.38871 |
| Ridge | 0.53319 | 0.74556 | 0.57582 |
| Lasso | 0.53314 | 0.74464 | 0.57686 |
| Ridge polynomial 2 | 0.53106 | 0.72778 | 0.59580 |
| Ridge polynomial 3 | 0.50871 | 0.71584 | 0.60896 |
| Cap removed | 0.52511 | 0.74412 | 0.57745 |


**Best CV-selected polynomial degree:** 1 (OLS, mean CV R² 0.61119).  
**Lowest observed holdout RMSE:** degree 2 (0.68140, approximately $68,140), but its average cross-validation R² is negative, so it is not the reliable selection.  
Income alone explains 45.89% of holdout variance. Removing capped training labels slightly changes OLS test R² from 0.57579 to 0.57745. Removing extreme predictors by IQR makes generalization substantially worse. Lasso at alpha 0.001 retains all eight features.

## Files
- `notebook/` – executed .ipynb with all outputs
- `report/` – IEEE-style PDF
- `results/` – comparison CSV, coefficients, plots and feature ranking

## How to run
Open the notebook on Kaggle, enable internet to fetch California Housing, or add the linked CSV as a private Kaggle input named california_housing.csv. Click **Run All**, inspect outputs and download the notebook for submission. Local execution used NumPy, pandas, scikit-learn, SciPy, matplotlib and threadpoolctl. The raw dataset is deliberately excluded from this repository. The holdout is not used for training or hyperparameter selection.
