# Lab 11 — Optional Extension (ungraded enrichment, ~30 minutes)

Work in a **duplicate of your completed Lab 11 notebook** — never in the file you submit, because this work must not overwrite `model`, `vectorizer` or the other graded variables. The duplicate already contains the imports, the loaded data, the cleaning and the split.

## (a) CountVectorizer instead of TF-IDF — does the weighting matter?
Rebuild the features with raw word counts instead of TF-IDF weights, and retrain the same classifier:
```
from sklearn.feature_extraction.text import CountVectorizer
vectorizer_cv = CountVectorizer(stop_words='english')
X_train_counts = vectorizer_cv.fit_transform(X_train)
X_test_counts = vectorizer_cv.transform(X_test)
model_cv = LogisticRegression(max_iter=1000)
model_cv.fit(X_train_counts, y_train)
y_pred_cv = model_cv.predict(X_test_counts)
acc_cv = accuracy_score(y_test, y_pred_cv)
print(f"{acc_cv:.3f}")
print(len(vectorizer_cv.get_feature_names_out()))
```
Compare `acc_cv` with your Part D accuracy. Is the vocabulary the same size as the TF-IDF vocabulary? Should it be? Which representation wins, and by how much — and what does that tell you about what TF-IDF's weighting was doing?

## (b) A support vector classifier on the same TF-IDF features
Train a third classifier from the chapter, on exactly the features and split you already have:
```
from sklearn.svm import SVC
model_svc = SVC()
model_svc.fit(X_train_tfidf, y_train)
y_pred_svc = model_svc.predict(X_test_tfidf)
acc_svc = accuracy_score(y_test, y_pred_svc)
print(f"{acc_svc:.3f}")
print(confusion_matrix(y_test, y_pred_svc))
```
Compare `acc_svc` with your Part D accuracy, and compare its confusion matrix with the Part D matrix cell by cell: does the SVC make the *same* mistakes as the logistic regression, or different ones? Note in one sentence what you would use to choose between the two classifiers if their accuracies tie.
