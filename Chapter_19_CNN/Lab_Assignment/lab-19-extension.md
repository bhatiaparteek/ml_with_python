# Lab 19 — Optional Extension (ungraded enrichment, ~30 minutes)

Work in a **duplicate of your completed Lab 19 notebook** — never in the file you submit, because this work must not overwrite `model`, `history` or the other graded variables. The duplicate already contains the imports, the loaded data, the split and the preparation. Note that the split variables in your completed notebook (`X_train`, `X_test`) are already prepared — for part (a) you need the *raw* split again, so the code below re-splits from `X` and `y` with the class seed, which reproduces exactly the same split.

## (a) The divide-by-255 step is not cosmetic — what happens without it?
Part B divided every pixel by 255, following the chapter. Retrain the **same** Part C network on the raw pixel values — reshape and float conversion only, no division:
```
X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y, shuffle=True)
X_train_raw = X_train_raw.reshape(X_train_raw.shape[0], 28, 28, 1).astype("float32")
X_test_raw = X_test_raw.reshape(X_test_raw.shape[0], 28, 28, 1).astype("float32")
keras.utils.set_random_seed(42)
model_raw = Sequential()
model_raw.add(Conv2D(filters=32, kernel_size=3, activation='relu', input_shape=(28, 28, 1)))
model_raw.add(MaxPooling2D(pool_size=2, strides=2))
model_raw.add(Flatten())
model_raw.add(Dense(units=200, activation='relu'))
model_raw.add(Dropout(0.5))
model_raw.add(Dense(units=4, activation='softmax'))
model_raw.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history_raw = model_raw.fit(X_train_raw, y_train_raw, batch_size=32, epochs=10)
y_pred_raw = np.argmax(model_raw.predict(X_test_raw), axis=1)
acc_raw = accuracy_score(y_test_raw, y_pred_raw)
print(f"{history_raw.history['accuracy'][-1]:.3f} {acc_raw:.3f}")
print(confusion_matrix(y_test_raw, y_pred_raw))
```
Compare the final training accuracy and the test accuracy with your Part C and Part D results. The network architecture, data and seed are identical — only the input scale changed. Is the raw-pixel network *incapable* of learning this task, or is something else going on? What does the gap between its training accuracy and the Part C training accuracy tell you about what normalisation actually buys, given a fixed budget of 10 epochs?

## (b) Was the dropout layer worth its price?
Retrain the Part C network with the dropout layer removed — everything else identical, including the seed and the prepared images:
```
keras.utils.set_random_seed(42)
model_nd = Sequential()
model_nd.add(Conv2D(filters=32, kernel_size=3, activation='relu', input_shape=(28, 28, 1)))
model_nd.add(MaxPooling2D(pool_size=2, strides=2))
model_nd.add(Flatten())
model_nd.add(Dense(units=200, activation='relu'))
model_nd.add(Dense(units=4, activation='softmax'))
model_nd.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history_nd = model_nd.fit(X_train, y_train, batch_size=32, epochs=10)
y_pred_nd = np.argmax(model_nd.predict(X_test), axis=1)
acc_nd = accuracy_score(y_test, y_pred_nd)
print(f"{acc_nd:.3f}")
print(confusion_matrix(y_test, y_pred_nd))
```
Compare `acc_nd` and the confusion matrix with Part D. Did removing dropout help or hurt *on this dataset*, and by how many images? First check the parameter count of `model_nd` — does removing dropout change it, and why or why not? If you also did Lab 17's extension, you found the opposite result there: write two or three sentences reconciling the two outcomes. What is the general lesson about regularisation — is "dropout helps" a fact about dropout, or a claim that has to be re-tested on each dataset?
