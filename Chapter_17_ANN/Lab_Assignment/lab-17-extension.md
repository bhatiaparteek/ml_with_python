# Lab 17 — Optional Extension (ungraded enrichment, ~30 minutes)

Work in a **duplicate of your completed Lab 17 notebook** — never in the file you submit, because this work must not overwrite `model`, `history` or the other graded variables. The duplicate already contains the imports, the loaded data, the split and the scaler.

## (a) The 0.5 threshold is a choice — what happens at 0.3?
The chapter converts probabilities to labels with the rule "above 0.5 means failure". That threshold is a policy choice, not a law. Re-score the **same** trained network — no retraining — with a lower threshold that flags more machines for inspection:
```
y_pred_03 = (y_pred_probs > 0.3).astype(int).ravel()
acc_03 = accuracy_score(y_test, y_pred_03)
precision_03 = precision_score(y_test, y_pred_03)
recall_03 = recall_score(y_test, y_pred_03)
print(f"{acc_03:.3f} {precision_03:.3f} {recall_03:.3f}")
print(confusion_matrix(y_test, y_pred_03))
```
Compare all three metrics and the confusion matrix with your Part D results. How many fewer failures are missed, and how many extra false alarms does that cost? For this factory, is the trade worth it — and what does your answer tell you about the difference between the *network* (which produces probabilities) and the *decision rule* (which turns them into actions)?

## (b) Was the dropout layer worth its price?
Retrain the Part C network with the dropout layer removed — everything else identical, including the seed:
```
keras.utils.set_random_seed(42)
model_nd = Sequential()
model_nd.add(Dense(units=16, kernel_initializer='uniform', activation='relu', input_dim=8))
model_nd.add(Dense(units=16, kernel_initializer='uniform', activation='relu'))
model_nd.add(Dense(units=16, kernel_initializer='uniform', activation='relu'))
model_nd.add(Dense(units=1, kernel_initializer='uniform', activation='sigmoid'))
model_nd.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history_nd = model_nd.fit(X_train_scaled, y_train, batch_size=100, epochs=150)
y_pred_nd = (model_nd.predict(X_test_scaled) > 0.5).astype(int).ravel()
acc_nd = accuracy_score(y_test, y_pred_nd)
print(f"{acc_nd:.3f}")
print(confusion_matrix(y_test, y_pred_nd))
```
Compare `acc_nd` and the confusion matrix with Part D. Did removing dropout help or hurt *on this dataset*? Dropout is usually introduced as protection against overfitting — write two or three sentences reconciling what you found here with that claim, using the training-vs-test accuracy gap from Part D as part of your evidence.
