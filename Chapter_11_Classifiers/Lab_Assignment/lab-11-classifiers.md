# Lab 11 — Classifiers: Routing the Help-Desk Inbox

**Book:** *Machine Learning with Python: Principles and Practical Techniques* (Cambridge University Press), Chapter 11 — Classifiers
**Level:** Undergraduate / early postgraduate — adaptable to any course that teaches introductory machine learning
**Time required:** 2 hours (one lab session), plus an optional 30-minute ungraded extension
**Tools:** Google Colab (recommended, nothing to install) or a local Python setup (see "Before you begin")
**Dataset:** `helpdesk_lab11.csv` — attached to this assignment and kept in the book's GitHub chapter folder for Chapter 11

## The case
A university help desk receives a stream of short messages from students, and a staff member currently reads every one and forwards it to the right team by hand. The help desk wants a classifier that routes each message automatically. You are given a set of past messages, already labelled with the team that handled them. Your job: build a text classifier that predicts the category of a message, evaluate it honestly — including *which* categories it confuses, and what those mistakes cost — and compare it with a second classifier from the same chapter.

The five categories are: **Password & Access**, **Timetable**, **Fees & Payments**, **Library**, and **Hostel & Transport**.

## Dataset card
- **File:** `helpdesk_lab11.csv`.
- **Columns:** `Message` — the student's message, as short free text. `Category` — the team that handled it (one of the five categories above).
- **One row = one message.** Messages are short and written the way students actually write: some are one line, some are polite, some are not.
- **Source:** a teaching dataset created for this lab pack, simulated from the kinds of messages a university help desk receives, so that every class works with identical data. A few messages are deliberately hard to classify — real inboxes contain messages that mention two services at once, and an honest evaluation has to face them.
- **Limitations:** because the data is simulated and covers one institution's style of messages, the model you build is for learning the method — it is not a production router for any real help desk.

## Learning outcomes
After completing this lab, you can:
1. Load a text dataset with pandas and inspect its size, label balance and quality.
2. Clean short texts (lowercasing and punctuation removal) and state why cleaning happens before vectorising.
3. Split text data with stratification so every category appears in the test set in proportion.
4. Convert text to TF-IDF features with `TfidfVectorizer` and explain what the weights mean.
5. Train two classifiers from the chapter on identical features and the same split, and compare them fairly.
6. Evaluate a classifier using accuracy, a confusion matrix and per-class precision and recall, and judge what its errors would cost in practice.

## Prerequisites
You should already know: what a data table and a label (target category) are; the idea of training data and test data; and that a classifier learns from labelled examples. If any of this is new, first review the data-handling chapter of the book (Chapter 4) and the opening sections of this chapter. Everything else is introduced in the steps.

## Before you begin
**Option 1 — Google Colab (recommended).** Open https://colab.research.google.com, create a new notebook, and upload `helpdesk_lab11.csv` using the Files panel on the left. ⚠️ Colab forgets uploaded files when the session disconnects — if that happens, upload the file again before running anything. The first code cell of this lab checks that the file is present.

**Option 2 — Local Python.** You need Python 3.10 or newer with these packages: `pip install pandas numpy matplotlib scikit-learn jupyter`. Save the CSV **in the same folder as your notebook** and run the notebook from that folder.

**File check (both options).** Run this first; it must print `Dataset found`:
```python
import os
assert os.path.exists("helpdesk_lab11.csv"), "Dataset not found — upload it (Colab) or place it beside this notebook (local)."
print("Dataset found")
```

**How this lab is answered.** Everything — code and written answers — goes in **one notebook**. Each part ends with a Markdown cell headed `## Part X — My answers` where you write the answers to that part's written questions, in your own words. There is no separate report file.

**File name for submission:** `Lab11_<YourStudentID>.ipynb`. Before submitting, use **Restart and Run All** so every output in the notebook comes from one clean run, in order.

## Part A — Explore the data (25 marks)
1. Import exactly these, in one cell: `import pandas as pd`, `import numpy as np`, `import matplotlib.pyplot as plt`, `import re`, and `from sklearn.model_selection import train_test_split`, `from sklearn.feature_extraction.text import TfidfVectorizer`, `from sklearn.linear_model import LogisticRegression`, `from sklearn.ensemble import RandomForestClassifier`, `from sklearn.metrics import accuracy_score, confusion_matrix, classification_report`. *(5 marks)*
2. Load the data with `df = pd.read_csv("helpdesk_lab11.csv")`. Display the first 5 rows with `print(df.head())` and print the shape with `print(df.shape)`, and write the shape in your Part A answers cell. Self-check: the shape must show 150 rows and 2 columns — if it does not, you have loaded the wrong file; stop and fix that first. *(5 marks)*
3. Print how many messages each category has with `print(df['Category'].value_counts())`, and write the five counts in your Part A answers cell. *(5 marks)*
4. Check quality: print the missing counts with `print(df.isnull().sum())` and the duplicate count with `print(df.duplicated().sum())`. **Decision rule:** report both counts in your answers cell. Missing values are not expected — if you find any, **stop, note the count, and tell your instructor; do not drop rows**, because every later step and expected value assumes all rows in the file. *(5 marks)*
5. Draw a bar chart of the category counts with exactly this code: `df['Category'].value_counts().plot(kind='bar')`, `plt.xlabel('Category')`, `plt.ylabel('Messages')`, `plt.title('Messages per category')`, `plt.show()`. *(3 marks)*
6. **Write in your Part A answers cell (2–3 sentences)** *(2 marks)*: Is this dataset balanced across the five categories? Why does the balance matter before you trust a single accuracy number for a classifier?

## Part B — Clean the text and split (15 marks)
1. Clean the messages in exactly two steps, and keep the result in a new column: `df['CleanMessage'] = df['Message'].str.lower()`, then `df['CleanMessage'] = df['CleanMessage'].apply(lambda text: re.sub(r'[^\w\s]', '', text))`. Print the first 5 cleaned messages with `print(df['CleanMessage'].head())` and compare them with the originals from Part A step 2. *(5 marks)*
2. Set `X = df['CleanMessage']` and `y = df['Category']`, then split with exactly this call: `X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y)`. *(5 marks)*
3. Print the counts with `print(len(X_train), len(X_test))`, and write both numbers in your Part B answers cell. *(2 marks)*
4. **Write in your Part B answers cell (2–3 sentences):** Why does this split use `stratify=y` — what could go wrong with only 30 test messages if it did not? And why, in Part C, must the vectorizer be fitted on the training messages only, not on all 150? *(3 marks)*

## Part C — TF-IDF features and the first classifier (20 marks)
1. Create the vectorizer and build the features: `vectorizer = TfidfVectorizer(stop_words='english')`, then `X_train_tfidf = vectorizer.fit_transform(X_train)` and `X_test_tfidf = vectorizer.transform(X_test)`. Note the difference: the training features are *fitted and* transformed; the test features are only transformed. *(5 marks)*
2. Train the classifier and predict the test set: `model = LogisticRegression(max_iter=1000)`, `model.fit(X_train_tfidf, y_train)`, `y_pred = model.predict(X_test_tfidf)`. *(5 marks)*
3. **Write in your Part C answers cell (3–4 sentences):** Choose any one training message. Write out (i) the words that survive cleaning and stop-word removal, and (ii) the words that were removed, and say in one sentence why each group was treated that way. *(4 marks)*
4. Print the feature shapes and the vocabulary size: `print(X_train_tfidf.shape, X_test_tfidf.shape)` and `print(len(vectorizer.get_feature_names_out()))`, and write both shapes and the vocabulary size in your Part C answers cell. *(2 marks)*
5. **Write in your Part C answers cell (3–4 sentences):** Why TF-IDF? Explain what happens to a word that survives stop-word removal but still appears in messages of several different categories (such as "library" or "hostel" — both also turn up in other teams' messages) compared with a rare word that appears in only a few messages, all from one category (such as "password") — and why plain word counts would mislead the classifier. *(4 marks)*

## Part D — Evaluate honestly (25 marks)
1. Compute the accuracy and print it formatted to 3 decimal places: `acc = accuracy_score(y_test, y_pred)`, then `print(f"{acc:.3f}")`. Write the printed value in your Part D answers cell. *(3 marks)*
2. Build the confusion matrix and the full report. First set `labels = sorted(y.unique())` — this is the order of the rows and columns in the matrix. Then `cm = confusion_matrix(y_test, y_pred)`, `print(cm)`, and `print(classification_report(y_test, y_pred))`. Remember: in the confusion matrix, **rows are the actual category and columns are the predicted category**. *(6 marks)*
3. **Write one sentence per item in your Part D answers cell**, in plain words a help-desk manager would understand: (i) what the accuracy from step 1 means; (ii) **precision for Hostel & Transport** — using the matrix, of all the messages the model *sent to* Hostel & Transport, how many really belonged there? (iii) **recall for Library** — of all the messages that really were for the Library, how many did the model find? *(6 marks)*
4. Draw the confusion matrix as a labelled heatmap with exactly this code: `plt.imshow(cm, cmap='Blues')`, `plt.colorbar()`, `plt.xticks(range(len(labels)), labels, rotation=30, ha='left')`, `plt.yticks(range(len(labels)), labels)`, `plt.xlabel('Predicted label')`, `plt.ylabel('Actual label')`, `plt.title('Confusion matrix — help-desk classifier')`, then the numbers in the cells: `for i in range(len(labels)):` / `for j in range(len(labels)):` / `plt.text(j, i, cm[i][j], ha='center', va='center')`, and finally `plt.show()`. *(4 marks)*
5. List the messages the model got wrong: `results_df = pd.DataFrame({'Message': X_test.values, 'Actual': y_test.values, 'Predicted': y_pred})`, then `wrong_df = results_df[results_df['Actual'] != results_df['Predicted']]`, then `print(len(wrong_df))` and `print(wrong_df)`. Note that the `Message` column here is the *cleaned* text — the exact text the model saw. **Write one sentence:** how many messages were misclassified, and which actual → predicted pair repeats, if any? *(3 marks: code 2, sentence 1)*
6. **Write 3–4 sentences:** The help-desk manager asks: "So is this model good enough to route messages automatically?" Answer using the evidence: the accuracy from step 1, the confusion pair that repeats in step 5 and what that confusion costs the student whose message is misrouted, and the test-set size you reported in Part B (so these numbers would move if a different split were chosen). End with a clear verdict — good enough, or not good enough. *(3 marks)*
7. **Your personal split:** make a **second, separate** split using fresh variable names, so nothing from Parts B–E is overwritten: `X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X, y, test_size=0.2, random_state=<the last two digits of your student ID, as a number from 0 to 99>, shuffle=True, stratify=y)`, then build a fresh vectorizer and features: `vectorizer_p = TfidfVectorizer(stop_words='english')`, `X_train_tfidf_p = vectorizer_p.fit_transform(X_train_p)`, `X_test_tfidf_p = vectorizer_p.transform(X_test_p)`, then fit `model_p = LogisticRegression(max_iter=1000)` on the `_p` training features, predict `y_pred_p = model_p.predict(X_test_tfidf_p)`, and compute and print the accuracy: `acc_p = accuracy_score(y_test_p, y_pred_p)`, `print(f"{acc_p:.3f}")`. (Example: if your student ID ends in 07, write `random_state=7`. Special case: if your ID ends in 42, use 43 instead — otherwise your "personal" split would be identical to the class split. If your ID does not end in two digits at all, ask your instructor for your seed before you start.) Write your accuracy in your answers cell, to 3 decimal places. **Leave the original `X_train`, `X_test`, `y_train`, `y_test`, `vectorizer`, `model` and `y_pred` untouched — Part E and the grader use them.** **One sentence:** how much did the accuracy move, and what does that tell you about trusting an accuracy measured on one small test set? *(0 marks — required. It gives your submission its own number, which your instructor can check against the student ID in your file name.)*

## Part E — A second classifier, and a critique (15 marks)
1. From Part B you have the test-set size and, because the split was stratified, the number of test messages per category. Write both in your Part E answers cell. *(1 mark)*
2. Train the second classifier on the **same** TF-IDF features and the **same** split: `model2 = RandomForestClassifier(random_state=42)`, `model2.fit(X_train_tfidf, y_train)`, `y_pred2 = model2.predict(X_test_tfidf)`, then compute and print its accuracy: `acc2 = accuracy_score(y_test, y_pred2)`, `print(f"{acc2:.3f}")`. Write the printed value in your Part E answers cell. *(4 marks)*
3. Find where the two models disagree: `compare_df = pd.DataFrame({'Message': X_test.values, 'Actual': y_test.values, 'LogReg': y_pred, 'RandomForest': y_pred2})`, then `disagree_df = compare_df[compare_df['LogReg'] != compare_df['RandomForest']]`, then `print(len(disagree_df))` and `print(disagree_df)`. *(4 marks)*
4. **Write 4–5 sentences:** (i) Choose ONE misclassified message from Part D step 5. Quote it, state its true category and what the model predicted, and explain *why* the model plausibly got it wrong — name the specific words that pointed the model the wrong way. (ii) What extra training messages, or what change to the features, would most likely fix that kind of mistake? (iii) Using the accuracies from Parts D and E and the disagreements from step 3, state which of the two classifiers you would deploy, and why. *(6 marks)*

## Deliverables (submit on Canvas)
- One file: `Lab11_<YourStudentID>.ipynb`, restarted and run all the way through, with every part's code, outputs, plots, and `## Part X — My answers` Markdown cells in order.
- Nothing else is required. Do not submit screenshots or a separate report.
- ⚠️ A submission missing the Part D step 7 personal split is **returned unmarked**.

## Rubric (100 points)
| Criterion | Points | Full credit | Partial credit | No credit |
|---|---|---|---|---|
| A1–A2: Imports and loading | 10 | Exact import set; data loaded; first rows and shape (150 × 2) shown | Minor omission that does not block later parts | Data not loaded or wrong file |
| A3–A4: Category balance and quality checks | 10 | All five category counts (30 each) reported; missing and duplicate counts reported; decision rule followed | One check missing or counts reported without the decision | Checks absent |
| A5–A6: Distribution plot and judgement | 5 | Labelled bar chart of the counts (3); written judgement states the balance and why it matters for accuracy (2) | Plot or judgement missing or generic | Neither |
| B: Cleaning and the stratified split | 15 | Steps 5/5/2/3 — cleaning exactly as specified, in the `CleanMessage` column (5); X/y set and the exact split call with seed 42, shuffle and `stratify=y` (5); counts 120 and 30 reported (2); stratification and train-only vectorizer fitting both explained (3) | Cleaning or split correct but counts or explanation missing | Different seed/settings, no stratification, or text not cleaned |
| C: TF-IDF features, model, and meaning | 20 | Steps 5/5/4/2/4 — vectorizer created with `stop_words='english'`, fitted on training text only, test text only transformed (5); logistic regression trained and test predictions made (5); worked example of surviving vs removed words (4); shapes (120 × 201) and (30 × 201) and vocabulary 201 reported (2); TF-IDF explanation contrasts frequent vs rare words and raw counts (4) | Features or model correct but a written item missing or superficial | Vectorizer fitted on all data, or model not trained |
| D: Accuracy, confusion matrix, report | 15 | Accuracy computed from the student's own predictions and printed to 3 decimals (3); confusion matrix and classification report printed, rows read as actual and columns as predicted (6); three correct plain-words sentences — accuracy, Hostel & Transport precision from the matrix, Library recall from the matrix (6) | One element wrong, or sentences quote numbers without meaning | Metrics absent or computed on training data |
| D: Heatmap, misclassified messages, manager answer | 10 | Labelled heatmap of the matrix (4); misclassified messages listed with the repeated confusion pair named (3: code 2, sentence 1); manager answer uses the accuracy, the top confusion and its cost, and the 30-message test size, ending in a verdict (3) | One element missing or superficial | No heatmap, no error inspection, or answer based on accuracy alone |
| E: Second classifier and critique | 15 | Random forest trained on the same features and split, its accuracy printed (4); the two models' disagreements listed (4); test size and per-category counts stated (1); critique quotes one misclassified message, names the misleading words, proposes a fix, and chooses a model from the evidence (6) | Comparison done but critique generic, or the fix/deployment choice unsupported | Second classifier missing, or trained on a different split/features |

*Partial credit: there are no flat partial values. Award the step values that are met, using each row's step split (for example, in row B: cleaning 5 + split 5 + counts 2 + explanation 3) — the Partial credit column describes the typical case, and the marker deducts only the step values that are missing or wrong.*

*The personal-split step (Part D step 7) carries no marks but is required: a submission without it is returned unmarked.*

---
*Learn and Feel Labs · Prof. Parteek Bhatia · Machine Learning with Python (Cambridge University Press). Licensed CC BY-NC 4.0 — see LICENSE at repository root.*
