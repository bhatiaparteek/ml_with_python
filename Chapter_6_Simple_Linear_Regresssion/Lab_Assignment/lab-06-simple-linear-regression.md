# Lab 6 — Simple Linear Regression: How Long Will the Delivery Take?

**Book:** *Machine Learning with Python: Principles and Practical Techniques* (Cambridge University Press), Chapter 6 — Simple Linear Regression
**Level:** Undergraduate / early postgraduate — adaptable to any course that teaches introductory machine learning
**Time required:** 2 hours (one lab session), plus an optional 30-minute ungraded extension
**Tools:** Google Colab (recommended, nothing to install) or a local Python setup (see "Before you begin")
**Dataset:** `delivery_time_lab6.csv` — attached to this assignment and kept in the book's GitHub chapter folder for Chapter 6

## The case
A food-delivery platform wants to show customers an honest estimated delivery time before they order. The team believes the estimate should depend mainly on the distance between the restaurant and the customer. You are given the records of a set of completed deliveries. Your job: build a simple linear regression model that predicts delivery time (in minutes) from distance (in kilometres), evaluate it honestly, and state where the model should not be trusted.

## Dataset card
- **File:** `delivery_time_lab6.csv`.
- **Columns:** `Distance_km` — distance from restaurant to customer, in kilometres. `DeliveryTime_min` — actual delivery time, in minutes.
- **One row = one completed delivery.** Some deliveries share identical values (same distance, same time). Those are separate deliveries that happened to match, not data errors, and all of them are kept.
- **Source:** a teaching dataset created for this lab pack, simulated from realistic delivery patterns so that every class works with identical data. It represents one city, ordinary weather, and no traffic incidents.
- **Limitations:** because the data is simulated and covers one city, the model you build is for learning the method — it is not a production model for any real platform.

## Learning outcomes
After completing this lab, you can:
1. Load a dataset with pandas and inspect its structure, types, ranges and quality.
2. Use a scatter plot, a correlation value and a residual plot to judge whether linear regression is appropriate.
3. Split data into training and test sets with a fixed seed so results are reproducible.
4. Train a `LinearRegression` model and interpret its coefficient and intercept in plain, non-causal language.
5. Evaluate a regression model using MAE, RMSE and R², and state what each number means and in what units.
6. Make predictions for new inputs and identify when a prediction is an extrapolation.

## Prerequisites
You should already know: what a variable and a data table are; how to draw a scatter plot; the idea of a straight-line equation `y = a + b·x`. If any of this is new, first review the data-handling chapter of the book (Chapter 4) and your notes on scatter plots. Everything else is introduced in the steps.

## Before you begin
**Option 1 — Google Colab (recommended).** Open https://colab.research.google.com, create a new notebook, and upload `delivery_time_lab6.csv` using the Files panel on the left. ⚠️ Colab forgets uploaded files when the session disconnects — if that happens, upload the file again before running anything. The first code cell of this lab checks that the file is present.

**Option 2 — Local Python.** You need Python 3.10 or newer with these packages: `pip install pandas numpy matplotlib scikit-learn jupyter`. Save the CSV **in the same folder as your notebook** and run the notebook from that folder.

**File check (both options).** Run this first; it must print `Dataset found`:
```python
import os
assert os.path.exists("delivery_time_lab6.csv"), "Dataset not found — upload it (Colab) or place it beside this notebook (local)."
print("Dataset found")
```

**How this lab is answered.** Everything — code and written answers — goes in **one notebook**. Each part ends with a Markdown cell headed `## Part X — My answers` where you write the answers to that part's written questions, in your own words. There is no separate report file.

**File name for submission:** `Lab06_<YourStudentID>.ipynb`. Before submitting, use **Restart and Run All** so every output in the notebook comes from one clean run, in order.

## Part A — Explore the data (25 marks)
1. Import exactly these, in one cell: `import pandas as pd`, `import numpy as np`, `import matplotlib.pyplot as plt`, and `from sklearn.model_selection import train_test_split`, `from sklearn.linear_model import LinearRegression`, `from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score`. *(5 marks)*
2. Load the data with `df = pd.read_csv("delivery_time_lab6.csv")`. Display the first 5 rows with `print(df.head())` and print the shape with `print(df.shape)`, and write the shape in your Part A answers cell. Self-check: the shape must show 40 rows and 2 columns — if it does not, you have loaded the wrong file; stop and fix that first. *(5 marks)*
3. Print the types with `print(df.dtypes)` and confirm both columns are numeric. Print the extremes with `print(df['Distance_km'].min(), df['Distance_km'].max())` and `print(df['DeliveryTime_min'].min(), df['DeliveryTime_min'].max())`, and write them in your Part A answers cell. Also print the mean of `DeliveryTime_min` with `print(round(df['DeliveryTime_min'].mean(), 2))` and note it — Part D asks you to judge the model's errors against this average. *(5 marks)*
4. Check quality: print the missing counts with `print(df.isnull().sum())` and the duplicate count with `print(df.duplicated().sum())`. **Decision rule:** report both counts in your answers cell. Missing values are not expected — if you find any, **stop, note the count, and tell your instructor; do not drop rows**, because every later step and expected value assumes all rows in the file. Duplicate rows are **kept**: they are separate deliveries (see the dataset card). *(5 marks)*
5. Compute the correlation and print it with `print(f"{df['Distance_km'].corr(df['DeliveryTime_min']):.3f}")`, then draw the scatter plot with exactly this code: `plt.scatter(df['Distance_km'], df['DeliveryTime_min'])`, `plt.xlabel('Distance (km)')`, `plt.ylabel('Delivery time (min)')`, `plt.title('Distance vs Delivery Time')`, `plt.show()`. *(3 marks)*
6. **Write in your Part A answers cell (3–4 sentences)** *(2 marks)*: Does the relationship look linear? How strong is the correlation? Are there any points that look unusual? Would you trust a straight line here — why or why not?

## Part B — Prepare the data (15 marks)
1. Set `X = df[['Distance_km']]` and `y = df['DeliveryTime_min']`. Note the double brackets for `X` and single brackets for `y` — Part B's written question asks why. *(5 marks)*
2. Split with exactly this call: `X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)`. *(5 marks)*
3. Print the counts with `print(len(X_train), len(X_test))`, and write both numbers in your Part B answers cell. *(2 marks)*
4. **Write in your Part B answers cell (1–2 sentences):** Why must `X` be two-dimensional (a table with one column) while `y` is one-dimensional? *(3 marks)*

## Part C — Train the model (20 marks)
1. Create the model with `model = LinearRegression()` and fit it: `model.fit(X_train, y_train)`. *(5 marks)*
2. Print the coefficient and intercept as single numbers formatted to 3 decimal places: `print(f"{float(model.coef_[0]):.3f}")` and `print(f"{float(model.intercept_):.3f}")`. (Formatting matters: `round(x, 3)` would print 7.5, not 7.500.) *(5 marks)*
3. In your Part C answers cell, write the fitted equation in the form `DeliveryTime = a + b × Distance`, where **a is the intercept** and **b is the coefficient**, using your printed values. *(4 marks)*
4. Before interpreting, print the training range with `print(X_train['Distance_km'].min(), X_train['Distance_km'].max())` — the range the model actually learned from. *(2 marks)*
5. **Write in your Part C answers cell (3–4 sentences):** (i) Using this exact pattern — "the model's predicted mean delivery time changes by about ___ minutes for each additional kilometre" — state what the coefficient means. Do **not** write that distance *causes* the change; the model shows association, not cause. (ii) What does the intercept claim the delivery time is at distance 0? Looking at the training range from step 4, is that claim based on real data or on extending the line? *(4 marks)*

## Part D — Evaluate honestly (25 marks)
1. Predict the test set: `y_pred = model.predict(X_test)`. *(3 marks)*
2. Compute the three metrics with the functions you imported and print them: `mae = mean_absolute_error(y_test, y_pred)`, `rmse = np.sqrt(mean_squared_error(y_test, y_pred))`, `r2 = r2_score(y_test, y_pred)`, then `print(f"{mae:.2f} {rmse:.2f} {r2:.2f}")` — formatted, so RMSE shows as 3.00, not 3.0. In a Markdown table in your Part D answers cell, list each metric, its printed value, and its unit (minutes, minutes, or "no unit"). *(6 marks)*
3. **Write one sentence per metric in your Part D answers cell:** what does this number mean, in plain words a restaurant manager would understand? *(6 marks)*
4. Draw the fitted line correctly: create `xs = np.linspace(df['Distance_km'].min(), df['Distance_km'].max(), 100)`, then `line_pred = model.predict(pd.DataFrame({'Distance_km': xs}))`, then plot with exactly this code: `plt.scatter(X_test['Distance_km'], y_test)`, `plt.plot(xs, line_pred, color='red')`, `plt.xlabel('Distance (km)')`, `plt.ylabel('Delivery time (min)')`, `plt.title('Fitted line and test points')`, `plt.show()`. (Plotting predictions at unsorted test points joins them in the wrong order and draws a zigzag — that is why we predict across a sorted range.) *(4 marks)*
5. Draw a **residual plot** with exactly this code: first `residuals = y_test - y_pred`, then `plt.scatter(X_test['Distance_km'], residuals)`, `plt.axhline(0, color='red')`, `plt.xlabel('Distance (km)')`, `plt.ylabel('Residual (min)')`, `plt.title('Residual plot')`, `plt.show()`. **Write 2–3 sentences:** do the residuals look randomly scattered around 0, or is there a pattern? What does that say about the straight-line choice? *(3 marks: plot 2, sentences 1)*
6. **Write 3–4 sentences:** A manager asks: "So is this model good enough to show customers?" Answer using the evidence: the MAE compared with the average delivery time you computed in Part A, the test-set size you reported in Part B (so these metrics would move if a different split were chosen), and one sentence citing the pattern in your residual plot. End with a clear verdict — good enough, or not good enough — and state whether R² **alone** could ever answer the manager's question, and why not. *(3 marks)*
7. **Your personal split:** make a **second, separate** split using fresh variable names, so nothing from Parts B–E is overwritten: `X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X, y, test_size=0.2, random_state=<the last two digits of your student ID, as a number from 0 to 99>, shuffle=True)`, then fit `model_p = LinearRegression()` on the `_p` training data, predict `y_pred_p = model_p.predict(X_test_p)`, and compute and print the metrics exactly as in step 2 with the `_p` names: `mae_p = mean_absolute_error(y_test_p, y_pred_p)`, `rmse_p = np.sqrt(mean_squared_error(y_test_p, y_pred_p))`, `r2_p = r2_score(y_test_p, y_pred_p)`, `print(f"{mae_p:.2f} {rmse_p:.2f} {r2_p:.2f}")`. (Example: if your student ID ends in 07, write `random_state=7`. Special case: if your ID ends in 42, use 43 instead — otherwise your "personal" split would be identical to the class split. If your ID does not end in two digits at all, ask your instructor for your seed before you start.) Write the three metrics in your answers cell, rounded to 2 decimal places, as in step 2. **Leave the original `X_train`, `X_test`, `y_train`, `y_test`, `model` and `y_pred` untouched — Part E and the grader use them.** **One sentence:** how much did the metrics move, and what does that tell you about trusting metrics from one small test set? *(0 marks — required. It gives your submission its own numbers, which your instructor can check against the student ID in your file name.)*

## Part E — Predict and critique (15 marks)
1. From Part C step 4 you have the training range of distances. Write it in your Part E answers cell. *(1 mark)*
2. Predict the delivery time for **6.5 km** using a DataFrame with the column name, and print it formatted to 1 decimal place, exactly like this: `print(f"{float(model.predict(pd.DataFrame({'Distance_km': [6.5]}))[0]):.1f}")`. (Passing a bare list such as `[[6.5]]` works but produces a warning, because the model was trained with a named column.) Report the printed prediction, with its unit. *(4 marks)*
3. Predict the delivery time for **40 km** the same way: `print(f"{float(model.predict(pd.DataFrame({'Distance_km': [40.0]}))[0]):.1f}")`, and report the printed prediction, with its unit. *(4 marks)*
4. **Write 3–4 sentences:** Which prediction do you trust more, and why? Use the training range from step 1 and name the problem with the correct technical term. *(6 marks)*

## Deliverables (submit on Canvas)
- One file: `Lab06_<YourStudentID>.ipynb`, restarted and run all the way through, with every part's code, outputs, plots, and `## Part X — My answers` Markdown cells in order.
- Nothing else is required. Do not submit screenshots or a separate report.
- ⚠️ A submission missing the Part D step 7 personal split is **returned unmarked**.

## Rubric (100 points)
| Criterion | Points | Full credit | Partial credit | No credit |
|---|---|---|---|---|
| A1–A2: Imports and loading | 10 | Exact import set; data loaded; first rows and shape (40 × 2) shown | Minor omission that does not block later parts | Data not loaded or wrong file |
| A3–A4: Types, ranges, quality checks | 10 | dtypes correct; min/max and mean match the answer key; both counts reported; decision rule followed | One check missing or counts reported without the decision | Checks absent |
| A5–A6: Correlation, scatter, judgement | 5 | Correlation and labelled scatter (3); written judgement uses the plot and the value (2) | Plot or value missing; judgement generic | Neither |
| B: Split and shapes | 15 | Steps 5/5/2/3 — X/y shapes (5); exact split call, seed 42, shuffle on (5); counts 32 and 8 reported (2); 2-D explanation correct (3) | Split correct but counts or explanation missing | Different seed/settings, or X/y shapes wrong |
| C: Model, equation, interpretation | 20 | Steps 5/5/4/2/4 — model fitted (5); coefficient/intercept printed to 3 decimals (5); equation with a = intercept, b = coefficient (4); training range printed (2); non-causal interpretation with the intercept judged against that range (4) | Numbers right but interpretation causal, or range not used | Model not fitted or numbers wrong |
| D: Metrics and meaning | 15 | `y_pred` computed on `X_test` (3); all three metrics correct to 2 decimals with units (6 — the answers-cell table is the record of the printed values; a missing table deducts 2 of these 6); one correct plain-words sentence each (6) | One metric wrong or units missing | Metrics absent or computed on training data |
| D: Line plot, residuals, manager answer | 10 | Line drawn over sorted range; residual plot with zero line; manager answer uses MAE vs average time, the 8-delivery test size, a sentence citing the residual pattern, and states R² alone is not enough (step splits: line plot 4, residual plot 2, residual sentences 1, manager answer 3) | One element missing or superficial | Zigzag line, no residual plot, or answer based on R² alone |
| E: Predictions and extrapolation | 15 | Both predictions with units and 1-decimal rounding (8); training range stated (1); extrapolation named and explained (6) | Predictions right but range/term missing | Predictions missing or wrong method |

*Partial credit: there are no flat partial values. Award the step values that are met, using each row's step split (for example, in row B: shapes 5 + split 5 + counts 2 + explanation 3) — the Partial credit column describes the typical case, and the marker deducts only the step values that are missing or wrong.*

*The personal-split step (Part D step 7) carries no marks but is required: a submission without it is returned unmarked.*

---
*Learn and Feel Labs · Prof. Parteek Bhatia · Machine Learning with Python (Cambridge University Press). Licensed CC BY-NC 4.0 — see LICENSE at repository root.*
