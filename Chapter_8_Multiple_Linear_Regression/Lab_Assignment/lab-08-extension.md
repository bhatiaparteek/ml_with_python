# Lab 8 — Optional Extension (ungraded enrichment, ~30 minutes)

Work in a **duplicate of your completed Lab 8 notebook** — never in the file you submit, because this work must not overwrite `model`, `model_poly` or the other graded variables. The duplicate already contains the imports, the loaded data and the split.

## (a) Squares of everything — is targeted better than blanket?
In Part D you squared only the temperature column, because the residual plot pointed at temperature. What if you square *every* feature and add every pairwise product instead?
```
poly_all = PolynomialFeatures(degree=2, include_bias=False)
X_train_all = poly_all.fit_transform(X_train)
X_test_all = poly_all.transform(X_test)
model_all = LinearRegression()
model_all.fit(X_train_all, y_train)
rmse_all = np.sqrt(mean_squared_error(y_test, model_all.predict(X_test_all)))
print(f"{rmse_all:.2f}")
```
Compare `rmse_all` with both Part D test RMSE values (linear and temperature-squared). How many features did this model fit on 38 training households — count them with `X_train_all.shape[1]` — and does the score justify them?

## (b) One degree further — does a cubic temperature term earn its place?
```
poly3 = PolynomialFeatures(degree=3, include_bias=False)
t3_train = poly3.fit_transform(X_train[['AvgTemp_C']])
t3_test = poly3.transform(X_test[['AvgTemp_C']])
X_train_t3 = X_train.copy()
X_test_t3 = X_test.copy()
X_train_t3['AvgTemp_C_sq'] = t3_train[:, 1]
X_train_t3['AvgTemp_C_cu'] = t3_train[:, 2]
X_test_t3['AvgTemp_C_sq'] = t3_test[:, 1]
X_test_t3['AvgTemp_C_cu'] = t3_test[:, 2]
model_t3 = LinearRegression()
model_t3.fit(X_train_t3, y_train)
rmse_t3 = np.sqrt(mean_squared_error(y_test, model_t3.predict(X_test_t3)))
print(f"{rmse_t3:.2f}")
```
Compare `rmse_t3` with the degree-2 model's test RMSE from Part D. The difference is small either way — in one sentence, say whether the cubic term earned its place, and what makes you say so, given that the test set holds only 10 households.
