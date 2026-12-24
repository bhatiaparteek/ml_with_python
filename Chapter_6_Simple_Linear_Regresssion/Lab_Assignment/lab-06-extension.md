# Lab 6 — Optional Extension (ungraded enrichment, ~30 minutes)

Work in a **duplicate of your completed Lab 6 notebook** — never in the file you submit, because this work must not overwrite `model` or the other graded variables. The duplicate already contains the imports, the loaded data and the split.

## (a) Log transform — compare fairly
```
model_log = LinearRegression()
model_log.fit(X_train, np.log(y_train))
pred_log = np.exp(model_log.predict(X_test))
rmse_log = np.sqrt(mean_squared_error(y_test, pred_log))
print(f"{rmse_log:.2f}")
```
Compare `rmse_log` with your Part D test RMSE. Converting the predictions back to minutes with `np.exp(...)` before computing RMSE is essential: an RMSE in log-minutes and one in minutes are different units, and comparing them directly is meaningless. Which model wins, and by how much?

## (b) Gradient descent with SGDRegressor
Add two imports the extension needs:
```
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDRegressor
```
Then:
```
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
model_sgd = SGDRegressor(max_iter=1000, tol=1e-3, random_state=42)
model_sgd.fit(X_train_scaled, y_train)
print(model_sgd.coef_[0] / scaler.scale_[0])
```
The printed value is the coefficient converted back to per-kilometre units — a coefficient fitted on standardised X is per standard deviation, not per kilometre, so convert before comparing with your Part C coefficient. Note in one sentence why scaling was necessary before using gradient descent.
