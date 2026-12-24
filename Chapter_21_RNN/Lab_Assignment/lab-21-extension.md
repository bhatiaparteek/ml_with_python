# Lab 21 — Optional Extension (ungraded enrichment, ~30 minutes)

Work in a **duplicate of your completed Lab 21 notebook** — never in the file you submit, because this work must not overwrite `regressor`, `history` or the other graded variables. The duplicate already contains the imports, the loaded data, the split, the scaler and the trained class network.

## (a) Forecasting a week ahead — one day at a time
Part D forecast each test day from the *actual* previous 30 days. A planner who wants next week's demand does not have that luxury: after the first day, the window must be fed with the network's **own forecasts**. Forecast the seven days after the end of the series (31 December 2024 to 6 January 2025) recursively, starting from the last 30 actual days:
```
window = list(sc.transform(df.iloc[:, 1:2].values)[-30:, 0])
future_scaled = []
for step in range(7):
    x_next = np.array(window[-30:]).reshape(1, 30, 1)
    next_value = float(regressor.predict(x_next)[0, 0])
    future_scaled.append(next_value)
    window.append(next_value)
future_demand = sc.inverse_transform(np.array(future_scaled).reshape(-1, 1))
print([round(float(v), 1) for v in future_demand.ravel()])
```
Look at the seven values. Do they keep the weekly rhythm — and what happens to the size of the swings as the week goes on? Why does a recursive forecast drift toward a "typical" day, and what does that tell you about the difference between the one-day-ahead RMSE in Part D and the error of a genuine week-ahead forecast? (There are no actual values for these seven days in the dataset — the series ends on 30 December 2024 — so this is a judgement question, not a scoring one.)

## (b) Was the dropout worth its price?
Retrain the Part C network with the two dropout layers removed — everything else identical, including the seed:
```
keras.utils.set_random_seed(42)
regressor_nd = Sequential()
regressor_nd.add(LSTM(units=50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
regressor_nd.add(LSTM(units=50, return_sequences=False))
regressor_nd.add(Dense(units=1))
regressor_nd.compile(optimizer='adam', loss='mean_squared_error')
history_nd = regressor_nd.fit(x_train, y_train, epochs=300, batch_size=32)
predicted_nd = sc.inverse_transform(regressor_nd.predict(x_test))
rmse_nd = mean_squared_error(dataset_test, predicted_nd) ** 0.5
mae_nd = mean_absolute_error(dataset_test, predicted_nd)
print(f"{rmse_nd:.3f} {mae_nd:.3f}")
print(f"{history_nd.history['loss'][-1]:.6f}")
```
Compare `rmse_nd` and `mae_nd` with Part D. Did removing dropout help or hurt *on this dataset*? Dropout is usually introduced as protection against overfitting — write two or three sentences reconciling what you found here with that claim, using the training-loss curve from Part C and the size of the training set (640 windows) as part of your evidence.
