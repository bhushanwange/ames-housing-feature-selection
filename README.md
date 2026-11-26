# Ames Housing Price Prediction (Feature Engineering & SelectKBest)

A Jupyter Notebook building a feature-rich scikit-learn regression pipeline on the Ames Housing dataset, using `SelectKBest(f_regression)` to retain the top 20 features.

## Steps Covered
1. Loaded the Ames Housing dataset via `fetch_openml(name="house_prices")`[cite: 10].
2. Engineered new features (`TotalSqFt`, `HouseAge`, `RemodAge`, `TotalBath`)[cite: 10].
3. Scaled numeric features (`StandardScaler`) and one-hot encoded categorical variables (`OneHotEncoder`)[cite: 10].
4. Applied `SelectKBest(score_func=f_regression, k=20)` to select the top 20 predictors[cite: 10].
5. Trained and evaluated a `Ridge` regression model on the selected features[cite: 10].

## How to Run
```bash
pip install pandas numpy scikit-learn ipykernel