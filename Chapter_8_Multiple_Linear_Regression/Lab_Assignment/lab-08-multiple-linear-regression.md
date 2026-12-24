# Lab 8 — Multiple & Polynomial Regression: What Drives a Household's Electricity Bill?

**Book:** *Machine Learning with Python: Principles and Practical Techniques* (Cambridge University Press), Chapter 8 — Multiple & Polynomial Regression
**Level:** Undergraduate / early postgraduate — adaptable to any course that teaches introductory machine learning
**Time required:** 2 hours (one lab session), plus an optional 30-minute ungraded extension
**Tools:** Google Colab (recommended, nothing to install) or a local Python setup (see "Before you begin")
**Dataset:** `electricity_lab8.csv` — attached to this assignment and kept in the book's GitHub chapter folder for Chapter 8

## The case
A city electricity utility wants to give households a fair advance estimate of their monthly bill, and to understand what actually drives consumption. For each household it can ask four things on a short form: the size of the home, how many people live there, how many hours a day the air-conditioning runs, and the average outdoor temperature that month. You are given one month of records for a set of households. Your job: build a multiple linear regression model that predicts monthly electricity use from the four features, evaluate it honestly, discover from its residuals that one feature's effect is curved, improve the model with a polynomial term, and state where the improved model should not be trusted.

## Dataset card
- **File:** `electricity_lab8.csv`.
- **Columns:** `HomeSize_sqft` — floor area of the home, in square feet. `Occupants` — number of people living in the home. `AC_hours_per_day` — average hours per day the air-conditioning runs. `AvgTemp_C` — average outdoor temperature for the month, in degrees Celsius. `Electricity_kWh` — the household's electricity use for the month, in kilowatt-hours (the value to predict).
- **One row = one household's record for one month.** Some households may share identical values. Those are separate households that happened to match, not data errors, and all of them are kept.
- **Source:** a teaching dataset created for this lab pack, simulated from realistic household consumption patterns so that every class works with identical data. It represents one city and one month per household.
- **Limitations:** because the data is simulated and covers one city, the model you build is for learning the method — it is not a production model for any real utility.

## Learning outcomes
After completing this lab, you can:
1. Load a dataset with pandas and inspect its structure, types, ranges and quality.
2. Use a correlation value and a scatter plot to spot a curved relationship before modelling.
3. Split data into training and test sets with a fixed seed so results are reproducible.
4. Train a multiple `LinearRegression` model and interpret each coefficient holding the other features constant, in plain, non-causal language.
5. Evaluate a regression model using MAE, RMSE and R², and use a residual plot against one feature to diagnose a missing curve.
6. Add a polynomial (squared) feature with `PolynomialFeatures`, refit, compare the models honestly on the test set, and identify when a prediction is an extrapolation.

## Prerequisites
You should already know: what a variable and a data table are; how to draw a scatter plot; simple linear regression and its fitted equation (Chapter 6 of the book). If simple regression is new, first review Chapter 6 and your notes on it. Everything else is introduced in the steps.

## Before you begin
**Option 1 — Google Colab (recommended).** Open https://colab.research.google.com, create a new notebook, and upload `electricity_lab8.csv` using the Files panel on the left. ⚠️ Colab forgets uploaded files when the session disconnects — if that happens, upload the file again before running anything. The first code cell of this lab checks that the file is present.

**Option 2 — Local Python.** You need Python 3.10 or newer with these packages: `pip install pandas numpy matplotlib scikit-learn jupyter`. Save the CSV **in the same folder as your notebook** and run the notebook from that folder.

**File check (both options).** Run this first; it must print `Dataset found`:
```python
import os
assert os.path.exists("electricity_lab8.csv"), "Dataset not found — upload it (Colab) or place it beside this notebook (local)."
print("Dataset found")
```

**How this lab is answered.** Everything — code and written answers — goes in **one notebook**. Each part ends with a Markdown cell headed `## Part X — My answers` where you write the answers to that part's written questions, in your own words. There is no separate report file.

**File name for submission:** `Lab08_<YourStudentID>.ipynb`. Before submitting, use **Restart and Run All** so every output in the notebook comes from one clean run, in order.

## Part A — Explore the data (25 marks)
1. Import exactly these, in one cell: `import pandas as pd`, `import numpy as np`, `import matplotlib.pyplot as plt`, and `from sklearn.model_selection import train_test_split`, `from sklearn.linear_model import LinearRegression`, `from sklearn.preprocessing import PolynomialFeatures`, `from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score`. *(5 marks)*
2. Load the data with `df = pd.read_csv("electricity_lab8.csv")`. Display the first 5 rows with `print(df.head())` and print the shape with `print(df.shape)`, and write the shape in your Part A answers cell. Self-check: the shape must show 48 rows and 5 columns — if it does not, you have loaded the wrong file; stop and fix that first. *(5 marks)*
3. Print the types with `print(df.dtypes)` and confirm every column is numeric. Print the extremes of every column with `print(df.min())` and `print(df.max())`, and write them in your Part A answers cell. Also print the mean of `Electricity_kWh` with `print(round(df['Electricity_kWh'].mean(), 2))` and note it — Part D asks you to judge the model's errors against this average. *(5 marks)*
4. Check quality: print the missing counts with `print(df.isnull().sum())` and the duplicate count with `print(df.duplicated().sum())`. **Decision rule:** report both counts in your answers cell. Missing values are not expected — if you find any, **stop, note the count, and tell your instructor; do not drop rows**, because every later step and expected value assumes all rows in the file. Duplicate rows are **kept**: they are separate households (see the dataset card). *(5 marks)*
5. Compute the correlation between average temperature and electricity use and print it with `print(f"{df['AvgTemp_C'].corr(df['Electricity_kWh']):.3f}")`, then draw the scatter plot with exactly this code: `plt.scatter(df['AvgTemp_C'], df['Electricity_kWh'])`, `plt.xlabel('Average temperature (°C)')`, `plt.ylabel('Electricity use (kWh)')`, `plt.title('Temperature vs Electricity Use')`, `plt.show()`. *(2 marks)*
6. **Write in your Part A answers cell (3–4 sentences)** *(3 marks)*: Does electricity use rise with temperature in a straight line, or does the scatter bend? What happens at the hottest temperatures? Would a single straight-line term for temperature capture this relationship — why or why not? Add one sentence: from the column meanings, which other feature do you expect to push consumption up the most, and why?

## Part B — Prepare the data (15 marks)
1. Set `X = df[['HomeSize_sqft', 'Occupants', 'AC_hours_per_day', 'AvgTemp_C']]` and `y = df['Electricity_kWh']`. Note the double brackets for `X` and single brackets for `y` — Part B's written question asks why. *(4 marks)*
2. Split with exactly this call: `X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)`. *(5 marks)*
3. Print the counts with `print(len(X_train), len(X_test))`, and write both numbers in your Part B answers cell. *(2 marks)*
4. **Write in your Part B answers cell (2–3 sentences):** (i) Why must `X` be two-dimensional (a table with one row per household and one column per feature) while `y` is one-dimensional? (ii) In Part D you will fit a `PolynomialFeatures` transformer as well as a model, and this lab's rule is: split first, then fit on the training rows only and merely apply the fitted transformer to the test rows. Why is fit-on-training-only the safe general rule for transformers — and would fitting *this particular* transformer on all 48 rows before splitting actually change the features it produces? Answer both parts. *(4 marks)*

## Part C — Train the multiple linear model (20 marks)
1. Create the model with `model = LinearRegression()` and fit it: `model.fit(X_train, y_train)`. *(5 marks)*
2. Print every coefficient with its feature name, and the intercept, each formatted to 3 decimal places, with exactly this code: `for name, coef in zip(X.columns, model.coef_): print(f"{name}: {coef:.3f}")` and then `print(f"Intercept: {float(model.intercept_):.3f}")`. (Formatting matters: `round(x, 3)` would print 7.5, not 7.500.) *(5 marks)*
3. In your Part C answers cell, write the fitted equation in the form `Electricity = a + b1 × HomeSize + b2 × Occupants + b3 × AC_hours + b4 × AvgTemp`, where **a is the intercept** and **b1…b4 are the coefficients in the order printed in step 2**, using your printed values. *(4 marks)*
4. Before interpreting, print the training range of temperature with `print(X_train['AvgTemp_C'].min(), X_train['AvgTemp_C'].max())` — the range the model actually learned from. *(2 marks)*
5. **Write in your Part C answers cell (4–5 sentences):** (i) Using this exact pattern twice — "holding all other features constant, the model's predicted mean electricity use changes by about ___ kWh for each additional square foot of home size" and the same pattern for one extra occupant — state what those two coefficients mean. Do **not** write that home size or occupants *cause* the change; the model shows association, not cause. (ii) What does the intercept claim the electricity use is when all four features are 0? Does such a household exist, or is the intercept only an anchor for the fitted plane? (iii) The temperature coefficient is a single number — one slope for all temperatures. Looking back at your Part A scatter, what might that single slope be hiding? *(4 marks)*

## Part D — Evaluate honestly, then improve (25 marks)
1. Predict the test set: `y_pred = model.predict(X_test)`. *(3 marks)*
2. Compute the three metrics with the functions you imported and print them: `mae = mean_absolute_error(y_test, y_pred)`, `rmse = np.sqrt(mean_squared_error(y_test, y_pred))`, `r2 = r2_score(y_test, y_pred)`, then `print(f"{mae:.2f} {rmse:.2f} {r2:.2f}")` — formatted to exactly 2 decimal places, so a value such as 41.7 would print as 41.70, never as a bare 41.7. In a Markdown table in your Part D answers cell, list each metric, its printed value, and its unit (kWh, kWh, or "no unit"). *(6 marks)*
3. **Write one sentence per metric in your Part D answers cell:** what does this number mean, in plain words a housing society's secretary would understand? *(6 marks)*
4. Draw a **residual plot against temperature** with exactly this code: first `residuals = y_test - y_pred`, then `plt.scatter(X_test['AvgTemp_C'], residuals)`, `plt.axhline(0, color='red')`, `plt.xlabel('Average temperature (°C)')`, `plt.ylabel('Residual (kWh)')`, `plt.title('Residuals vs Temperature')`, `plt.show()`. **Write 2–3 sentences:** do the residuals look randomly scattered around 0, or is there a pattern as temperature rises? At which temperatures does the model over-predict, and at which does it under-predict? *(3 marks: plot 2, sentences 1)*
5. The residual pattern says the straight-line temperature term is the wrong shape. Add a squared temperature term, using `PolynomialFeatures` on the temperature column only, with exactly this code: `poly = PolynomialFeatures(degree=2, include_bias=False)`, `X_train_poly = X_train.copy()`, `X_test_poly = X_test.copy()`, `X_train_poly['AvgTemp_C_sq'] = poly.fit_transform(X_train[['AvgTemp_C']])[:, 1]`, `X_test_poly['AvgTemp_C_sq'] = poly.transform(X_test[['AvgTemp_C']])[:, 1]`. Then fit the improved model: `model_poly = LinearRegression()`, `model_poly.fit(X_train_poly, y_train)`, and predict `y_pred_poly = model_poly.predict(X_test_poly)`. **Write one sentence in your Part D answers cell:** why is `fit_transform` used on the training rows but only `transform` on the test rows? *(4 marks: code 3, sentence 1)*
6. Compute the improved model's metrics and print them: `mae_poly = mean_absolute_error(y_test, y_pred_poly)`, `rmse_poly = np.sqrt(mean_squared_error(y_test, y_pred_poly))`, `r2_poly = r2_score(y_test, y_pred_poly)`, then `print(f"{mae_poly:.2f} {rmse_poly:.2f} {r2_poly:.2f}")`. Record both models' RMSE values in your Part D answers cell. *(3 marks)*
7. **Your personal split:** make a **second, separate** split using fresh variable names, so nothing from Parts B–E is overwritten: `X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X, y, test_size=0.2, random_state=<the last two digits of your student ID, as a number from 0 to 99>, shuffle=True)`, then fit `model_p = LinearRegression()` on the `_p` training data (the plain linear model, as in Part C — not the polynomial model), predict `y_pred_p = model_p.predict(X_test_p)`, and compute and print the metrics exactly as in step 2 with the `_p` names: `mae_p = mean_absolute_error(y_test_p, y_pred_p)`, `rmse_p = np.sqrt(mean_squared_error(y_test_p, y_pred_p))`, `r2_p = r2_score(y_test_p, y_pred_p)`, `print(f"{mae_p:.2f} {rmse_p:.2f} {r2_p:.2f}")`. (Example: if your student ID ends in 07, write `random_state=7`. Special case: if your ID ends in 42, use 43 instead — otherwise your "personal" split would be identical to the class split. If your ID does not end in two digits at all, ask your instructor for your seed before you start.) Write the three metrics in your answers cell, rounded to 2 decimal places, as in step 2. **Leave the original `X_train`, `X_test`, `y_train`, `y_test`, `model`, `y_pred`, `X_train_poly`, `X_test_poly`, `model_poly` and `y_pred_poly` untouched — the grader uses them.** **One sentence:** how much did the metrics move, and what does that tell you about trusting metrics from one small test set? *(0 marks — required. It gives your submission its own numbers, which your instructor can check against the student ID in your file name.)*

## Part E — Predict and critique (15 marks)
1. From Part C step 4 you have the training range of temperatures. Write it in your Part E answers cell. *(1 mark)*
2. Using the **improved (polynomial) model**, predict the monthly electricity use for a household with home size 1800 sq ft, 4 occupants, 6.0 AC hours per day and an average temperature of 30.0 °C. Build the input as a DataFrame with all five columns — the squared column is the temperature squared, 30.0² = 900.0 — and print the prediction formatted to 1 decimal place, exactly like this: `print(f"{float(model_poly.predict(pd.DataFrame({'HomeSize_sqft': [1800], 'Occupants': [4], 'AC_hours_per_day': [6.0], 'AvgTemp_C': [30.0], 'AvgTemp_C_sq': [900.0]}))[0]):.1f}")`. (The columns must appear in the same order as in `X_train_poly`, and passing a bare list such as `[[1800, 4, 6.0, 30.0, 900.0]]` produces a warning, because the model was trained with named columns.) Report the printed prediction, with its unit. *(4 marks)*
3. Predict for the **same household in an extreme heatwave month with an average temperature of 48.0 °C** (squared value 48.0² = 2304.0), the same way: `print(f"{float(model_poly.predict(pd.DataFrame({'HomeSize_sqft': [1800], 'Occupants': [4], 'AC_hours_per_day': [6.0], 'AvgTemp_C': [48.0], 'AvgTemp_C_sq': [2304.0]}))[0]):.1f}")`, and report the printed prediction, with its unit. *(4 marks)*
4. **Write 4–5 sentences:** (i) Compare the two models using their test RMSE values from Part D: which model wins, by how many kWh, and is the improvement believable — connect your answer to the curve you saw in the Part A scatter and the Part D residual plot, and to the size of the test set. (ii) Which Part E prediction do you trust more, and why? Use the training temperature range from step 1 and name the problem with the correct technical term. *(6 marks)*

## Deliverables (submit on Canvas)
- One file: `Lab08_<YourStudentID>.ipynb`, restarted and run all the way through, with every part's code, outputs, plots, and `## Part X — My answers` Markdown cells in order.
- Nothing else is required. Do not submit screenshots or a separate report.
- ⚠️ A submission missing the Part D step 7 personal split is **returned unmarked**.

## Rubric (100 points)
| Criterion | Points | Full credit | Partial credit | No credit |
|---|---|---|---|---|
| A1–A2: Imports and loading | 10 | Exact import set; data loaded; first rows and shape (48 × 5) shown | Minor omission that does not block later parts | Data not loaded or wrong file |
| A3–A4: Types, ranges, quality checks | 10 | dtypes correct; min/max of every column and the mean match the answer key; both counts reported; decision rule followed | One check missing or counts reported without the decision | Checks absent |
| A5–A6: Correlation, scatter, judgement | 5 | Correlation and labelled scatter (2); written judgement identifies the bend and reasons about the other features (3) | Plot or value missing; judgement generic | Neither |
| B: Split and shapes | 15 | Steps 4/5/2/4 — X/y shapes (4); exact split call, seed 42, shuffle on (5); counts 38 and 10 reported (2); 2-D explanation and the split-before-fitting explanation both correct (4) | Split correct but counts or one explanation missing | Different seed/settings, or X/y shapes wrong |
| C: Model, equation, interpretation | 20 | Steps 5/5/4/2/4 — model fitted (5); all four coefficients and intercept printed to 3 decimals (5); equation with a = intercept, b1…b4 in printed order (4); training temperature range printed (2); both holding-constant interpretations non-causal, intercept judged, and the single-slope limitation named (4) | Numbers right but interpretation causal, or intercept/range not used | Model not fitted or numbers wrong |
| D: Metrics and meaning | 15 | `y_pred` computed on `X_test` (3); all three metrics correct to 2 decimals with units (6 — the answers-cell table is the record of the printed values; a missing table deducts 2 of these 6); one correct plain-words sentence each (6) | One metric wrong or units missing | Metrics absent or computed on training data |
| D: Residuals and the polynomial improvement | 10 | Residual plot against temperature with zero line (2); residual sentences identify the pattern and the over/under-prediction regions (1); polynomial code exactly as specified and `model_poly` fitted (3); fit/transform sentence correct (1); polynomial metrics correct to 2 decimals and both RMSEs recorded (3) (step splits: residual plot 2, residual sentences 1, polynomial code 3, fit/transform sentence 1, polynomial metrics 3) | One element missing or superficial | No residual plot, polynomial features not built with the specified code, or metrics absent |
| E: Predictions and critique | 15 | Both predictions with units and 1-decimal rounding (8); training temperature range stated (1); model comparison with the RMSE margin and a believability argument, and extrapolation named and explained (6) | Predictions right but range/term or comparison missing | Predictions missing or wrong method |

*Partial credit: there are no flat partial values. Award the step values that are met, using each row's step split (for example, in row B: shapes 4 + split 5 + counts 2 + explanations 4) — the Partial credit column describes the typical case, and the marker deducts only the step values that are missing or wrong.*

*The personal-split step (Part D step 7) carries no marks but is required: a submission without it is returned unmarked.*

---
*Learn and Feel Labs · Prof. Parteek Bhatia · Machine Learning with Python (Cambridge University Press). Licensed CC BY-NC 4.0 — see LICENSE at repository root.*
