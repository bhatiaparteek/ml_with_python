# Lab 4 — Data Preprocessing: Cleaning a Bus Operator's Trip Records

**Book:** *Machine Learning with Python: Principles and Practical Techniques* (Cambridge University Press), Chapter 4 — Data Preprocessing
**Level:** Undergraduate / early postgraduate — adaptable to any course that teaches introductory machine learning
**Time required:** 2 hours (one lab session), plus an optional 30-minute ungraded extension
**Tools:** Google Colab (recommended, nothing to install) or a local Python setup (see "Before you begin")
**Dataset:** `bus_trips_lab4.csv` — attached to this assignment and kept in the book's GitHub chapter folder for Chapter 4

## The case
A city bus operator is preparing its trip records for a machine-learning project that will eventually predict delays. Before any model can be trained, the data itself has to be made trustworthy: the records were exported from the operator's logging system exactly as they were entered, and operational data entered by hand is rarely clean. Your job: explore the records, find everything that is wrong with them, clean and prepare them step by step — and finish with a principal component analysis (PCA) that compresses the prepared features into two components, so the operator can see the trips on a single plot.

## Dataset card
- **File:** `bus_trips_lab4.csv`.
- **Columns:** `TripID` — the operator's identifier for the trip. `RouteType` — the kind of route, typed in by depot staff. `Distance_km` — route distance, in kilometres. `Passengers` — passengers carried. `Delay_min` — minutes late at the final stop. `Duration_min` — total trip time, in minutes.
- **One row = one recorded trip.** The buses used on these routes carry **at most 50 passengers**.
- **Source:** a teaching dataset created for this lab pack, simulated from realistic bus-operation patterns so that every class works with identical data. It is the export *as received* — nothing has been cleaned in advance. Finding out exactly what is wrong with it is Part A of this lab.
- **Limitations:** because the data is simulated, the cleaned dataset and the PCA are for learning the method — they describe this teaching dataset, not any real operator's services.

## Learning outcomes
After completing this lab, you can:
1. Explore a dataset with pandas and audit its structure, types, ranges and quality.
2. Detect and remove exact duplicate records.
3. Standardise inconsistent category labels to a canonical set.
4. Apply a stated decision rule to an impossible value, and defend that rule against the alternatives.
5. Impute missing values with a mean or median strategy, and explain when each is appropriate.
6. One-hot encode a categorical feature and standard-scale numeric features, and explain why each step is needed before PCA.
7. Fit a PCA, report explained variance, and judge whether the reduced representation is adequate.

## Prerequisites
You should already know: what a data table (DataFrame) is; rows, columns and data types; and how to read a summary table such as `df.describe()`. If any of this is new, first review the opening sections of Chapter 4 of the book. Everything else is introduced in the steps.

## Before you begin
**Option 1 — Google Colab (recommended).** Open https://colab.research.google.com, create a new notebook, and upload `bus_trips_lab4.csv` using the Files panel on the left. ⚠️ Colab forgets uploaded files when the session disconnects — if that happens, upload the file again before running anything. The first code cell of this lab checks that the file is present.

**Option 2 — Local Python.** You need Python 3.10 or newer with these packages: `pip install pandas numpy matplotlib scikit-learn jupyter`. Save the CSV **in the same folder as your notebook** and run the notebook from that folder.

**File check (both options).** Run this first; it must print `Dataset found`:
```python
import os
assert os.path.exists("bus_trips_lab4.csv"), "Dataset not found — upload it (Colab) or place it beside this notebook (local)."
print("Dataset found")
```

**How this lab is answered.** Everything — code and written answers — goes in **one notebook**. Each part ends with a Markdown cell headed `## Part X — My answers` where you write the answers to that part's written questions, in your own words. There is no separate report file.

**File name for submission:** `Lab04_<YourStudentID>.ipynb`. Before submitting, use **Restart and Run All** so every output in the notebook comes from one clean run, in order.

## Part A — Explore and audit the data (24 marks)
1. Import exactly these, in one cell: `import pandas as pd`, `import numpy as np`, `import matplotlib.pyplot as plt`, and `from sklearn.impute import SimpleImputer`, `from sklearn.preprocessing import OneHotEncoder, StandardScaler`, `from sklearn.decomposition import PCA`. *(5 marks)*
2. Load the data with `df = pd.read_csv("bus_trips_lab4.csv")`. Display the first 5 rows with `print(df.head())` and print the shape with `print(df.shape)`, and write the shape in your Part A answers cell. *(5 marks)*
3. Print the types with `print(df.dtypes)` and print the summary statistics with `print(df.describe().round(2))`. In your Part A answers cell, write which column is text and which columns are numeric. *(5 marks)*
4. Audit the quality. Print the missing counts with `print(df.isnull().sum())`, the duplicate count with `print(df.duplicated().sum())`, and the distinct route labels with `print(sorted(df['RouteType'].unique()))`. Write all three results in your Part A answers cell: the missing count for each column that has any, the duplicate count, and every distinct `RouteType` spelling you found. *(5 marks)*
5. **Write in your Part A answers cell (4–5 sentences)** *(4 marks)*: List every problem you found in step 4 — there are four kinds — and for each one, add a clause saying what would go wrong if a model were trained with that problem left in.

## Part B — Clean the data (22 marks)
Work on a cleaned copy from here on; the original `df` stays untouched so you can always re-check the raw export.
1. Remove the exact duplicate rows: `df_clean = df.drop_duplicates().copy()`, then print the new shape with `print(df_clean.shape)` and write it in your Part B answers cell. Keep the row index exactly as it is — do **not** call `reset_index()`; later steps rely on the original row positions. *(5 marks)*
2. Standardise the route labels. First print the current spellings with `print(sorted(df_clean['RouteType'].unique()))`. Then replace them with the canonical set — `City` and `Intercity` — with exactly this code: `df_clean['RouteType'] = df_clean['RouteType'].str.strip().str.lower().replace({'city': 'City', 'intercity': 'Intercity', 'inter-city': 'Intercity'})`. Print the result with `print(sorted(df_clean['RouteType'].unique()))` and print the counts with `print(df_clean['RouteType'].value_counts())`. *(5 marks)*
3. Deal with the impossible value. Print the largest passenger count with `print(df_clean['Passengers'].max())`. The dataset card states that these buses carry at most 50 passengers, so any count above 50 cannot be a real count — it is a data-entry error. **Decision rule: treat an impossible passenger count as missing data** — set it to `NaN` with `df_clean.loc[df_clean['Passengers'] > 50, 'Passengers'] = np.nan` — so that Part C imputes it like every other missing value. Then print the new missing count with `print(df_clean['Passengers'].isnull().sum())` and write it in your Part B answers cell. *(5 marks)*
4. **Write in your Part B answers cell (3–4 sentences)** *(4 marks)*: The decision rule in step 3 treats the impossible count as missing. Defend that choice against the two alternatives: (i) deleting the whole trip row, and (ii) replacing the count with 50, the vehicle capacity. Say what each alternative would lose or invent.
5. **Write in your Part B answers cell (2–3 sentences)** *(3 marks)*: Why did the labels have to be unified in step 2 *before* any encoding? What would an encoder have done with the data as it arrived in Part A?

## Part C — Impute the missing values (14 marks)
1. Fill the missing delays with the median delay, which is robust against the few very large delays in the data: `delay_median = df_clean['Delay_min'].median()`, then print it with `print(delay_median)`, fill with `df_clean['Delay_min'] = df_clean['Delay_min'].fillna(delay_median)`, and confirm none are left with `print(df_clean['Delay_min'].isnull().sum())`. *(5 marks)*
2. **Your personal imputation branch.** Fill the missing passenger counts with `SimpleImputer`, using the strategy assigned by your student ID: look at the **last digit of your student ID** — if it is **even** (0, 2, 4, 6, 8), use `strategy='median'`; if it is **odd** (1, 3, 5, 7, 9), use `strategy='mean'`. Run exactly: `imputer = SimpleImputer(strategy='<your strategy>')`, then `df_clean['Passengers'] = imputer.fit_transform(df_clean[['Passengers']])`, then print the value your imputer used, formatted to 2 decimal places: `print(f"{float(imputer.statistics_[0]):.2f}")`, and confirm none are left with `print(df_clean['Passengers'].isnull().sum())`. Write the strategy you used and the printed fill value in your Part C answers cell. *(5 marks — the step is scored on the branch you actually use, but a submission whose imputation branch contradicts the parity of the ID in its file name is returned unmarked via the gate, regardless of step scores; see Deliverables.)*
3. **Write in your Part C answers cell (3–4 sentences)** *(4 marks)*: When is the median a safer fill than the mean, and when does it make little difference? Your answer must mention what a few very large or impossible-but-not-caught values would do to each one. Then state, for the passenger counts in this dataset, whether your branch's fill and the other branch's fill would be close or far apart, and why you expect that.

## Part D — Encode and scale (21 marks)
1. One-hot encode the route type. Run exactly: `encoder = OneHotEncoder(sparse_output=False)`, then `route_encoded = encoder.fit_transform(df_clean[['RouteType']])`, then `route_df = pd.DataFrame(route_encoded, columns=encoder.get_feature_names_out(['RouteType']), index=df_clean.index)`. Build the feature table by joining the numeric columns to the encoded ones, in this fixed column order: `X = pd.concat([df_clean[['Distance_km', 'Passengers', 'Delay_min', 'Duration_min']], route_df], axis=1)`. Print the columns with `print(list(X.columns))`, the shape with `print(X.shape)`, and the first rows with `print(X.head())`. *(8 marks)*
2. Standard-scale the four numeric columns (the 0/1 encoded columns are already on a common scale and are left as they are): `scaler = StandardScaler()`, then `X_scaled = X.copy()`, then `X_scaled[['Distance_km', 'Passengers', 'Delay_min', 'Duration_min']] = scaler.fit_transform(X[['Distance_km', 'Passengers', 'Delay_min', 'Duration_min']])`. Print the first rows with `print(X_scaled.head())` and check the centring by printing the scaled distance mean formatted to 2 decimal places: `print(f"{float(X_scaled['Distance_km'].mean()):.2f}")` — it must show `0.00` (a display of `-0.00` means the same zero). *(7 marks)*
3. **Write in your Part D answers cell:** (i) *(3 marks, 2–3 sentences)* Why is `RouteType` one-hot encoded rather than label-encoded as 0 and 1 in a single column? Your answer must say what false information a single numeric column would give a model. (ii) *(3 marks, 2–3 sentences)* Why must the numeric features be scaled before PCA? Your answer must say what PCA pays attention to, and which unscaled column would have dominated it here.

## Part E — Reduce with PCA (19 marks)
1. Fit the PCA with exactly: `pca = PCA(n_components=2)`, then `X_pca = pca.fit_transform(X_scaled)`, and print the result's shape with `print(X_pca.shape)`. *(4 marks)*
2. Report the explained variance. Print the two ratios formatted to 3 decimal places: `print(f"{pca.explained_variance_ratio_[0]:.3f} {pca.explained_variance_ratio_[1]:.3f}")`, and print the cumulative share the same way: `print(f"{pca.explained_variance_ratio_.sum():.3f}")`. Record all three numbers in the table in your Part E answers cell. *(4 marks)*
3. Plot the trips in PCA space with exactly this code: `plt.scatter(X_pca[:, 0], X_pca[:, 1])`, `plt.xlabel('PC1')`, `plt.ylabel('PC2')`, `plt.title('Trips in PCA space')`, `plt.show()`. *(2 marks)*
4. **Write in your Part E answers cell (3–4 sentences)** *(6 marks)*: Is keeping just two components good enough for this operator's purpose — a plot that shows how trips group? Use the cumulative explained variance from step 2 as your evidence, say what share of the information is being thrown away, and end with a clear verdict — good enough, or not good enough. Then state whether your verdict would change if the goal were not a plot but feeding the components into a delay-prediction model, and why.
5. **Write in your Part E answers cell (2–3 sentences)** *(3 marks)*: Look at the Part E scatter and at what varies together in the original data: the first component is dominated by two of the original features travelling together. Name them, say what PC1 therefore roughly measures, and name one thing about the trips that a two-component view cannot show.

## Deliverables (submit on Canvas)
- One file: `Lab04_<YourStudentID>.ipynb`, restarted and run all the way through, with every part's code, outputs, plots, and `## Part X — My answers` Markdown cells in order.
- Nothing else is required. Do not submit screenshots or a separate report.
- ⚠️ A submission whose Part C step 2 imputation branch (mean vs median) contradicts the parity of the student ID in its file name — even last digit → median, odd last digit → mean — is **returned unmarked**.

## Rubric (100 points)
| Criterion | Points | Full credit | Partial credit | No credit |
|---|---|---|---|---|
| A1–A2: Imports and loading | 10 | Exact import set; data loaded; first rows and shape (64 × 6) shown | Minor omission that does not block later parts | Data not loaded or wrong file |
| A3–A4: Exploration and quality census | 10 | dtypes and describe shown (5); missing counts, duplicate count and all six route spellings reported (5) | One check missing or counts reported without the label list | Checks absent |
| A5: Judgement — what is wrong | 4 | All four problem kinds named, each with a correct consequence for modelling | One kind missing or a consequence wrong | Generic answer not tied to the audit |
| B1–B3: Cleaning | 15 | Steps 5/5/5 — duplicates dropped, shape 60 × 6 (5); labels canonical, counts 36 City / 24 Intercity (5); impossible value set to missing by the rule, 6 passenger values to impute (5) | One step's evidence missing | Cleaning absent or raw `df` modified instead |
| B4–B5: Written — cleaning decisions | 7 | Rule defended against both alternatives, naming what each loses or invents (4); label-before-encoding reason correct (3) | One alternative or the encoding reason superficial | Decisions unexplained |
| C: Imputation | 10 | Steps 5/5 — delays filled with the median, none left (5); passengers filled via SimpleImputer on the branch the student actually used, fill value printed, none left (5) | One column's imputation incomplete | Missing values remain |
| C3: Written — mean vs median | 4 | Robustness explained with the effect of extreme values on each; a correct closeness judgement for this dataset with a reason | Explanation generic | Absent or wrong |
| D: Encoding and scaling | 15 | Steps 8/7 — X built exactly as specified with the six mandated columns in order, shape 60 × 6 (8); numerics standard-scaled, encoded columns untouched, centring check shown (7) | Column order or one transformation wrong | Encoding or scaling absent |
| D3: Written — encoding and scaling reasoning | 6 | One-hot vs label encoding: false order/distance named (3); scaling before PCA: variance argument with the dominant unscaled column named (3) | One answer superficial | Absent or wrong |
| E: PCA — fit, variance, plot | 10 | Steps 4/4/2 — PCA fitted on X_scaled, X_pca shape 60 × 2 (4); both ratios and the cumulative share printed to 3 decimals (4); labelled scatter in PCA space (2) | One element missing | PCA absent or fitted on unscaled data |
| E4–E5: Written — judging the reduction | 9 | Verdict argued from the cumulative variance and the discarded share, with the prediction-goal contrast (6); PC1's two dominant features named and interpreted, one limitation of the 2-component view (3) | Verdict without evidence, or PC1 unnamed | Absent |

*Partial credit: there are no flat partial values. Award the step values that are met, using each row's step split (for example, in row B1–B3: duplicates 5 + labels 5 + impossible value 5) — the Partial credit column describes the typical case, and the marker deducts only the step values that are missing or wrong.*

*The imputation-branch step (Part C step 2) is scored on the branch the student actually used; a submission whose branch contradicts the parity of the ID in its file name is returned unmarked via the gate, regardless of step scores.*

---
*Learn and Feel Labs · Prof. Parteek Bhatia · Machine Learning with Python (Cambridge University Press). Licensed CC BY-NC 4.0 — see LICENSE at repository root.*
