# Lab 13 — Clustering: Finding the Viewer Segments

**Book:** *Machine Learning with Python: Principles and Practical Techniques* (Cambridge University Press), Chapter 13 — Clustering
**Level:** Undergraduate / early postgraduate — adaptable to any course that teaches introductory machine learning
**Time required:** 2 hours (one lab session), plus an optional 30-minute ungraded extension
**Tools:** Google Colab (recommended, nothing to install) or a local Python setup (see "Before you begin")
**Dataset:** `streaming_users_lab13.csv` — attached to this assignment and kept in the book's GitHub chapter folder for Chapter 13

## The case
A video-streaming service knows how much each subscriber watches, but not *how* they watch. The content team suspects there are distinct kinds of viewers — some mostly watch films, some binge series, some barely watch at all — and wants to plan its homepage rows and recommendations around those groups. Nobody has labelled any viewer: this is unsupervised learning. You are given two viewing measures for each of 120 subscribers. Your job: find the natural groups with the two clustering methods of this chapter — K-Means and hierarchical clustering — choose the number of clusters honestly, profile each group, and judge how much the answer depends on the method and the settings you chose.

## Dataset card
- **File:** `streaming_users_lab13.csv`.
- **Columns:** `UserID` — an anonymised subscriber identifier (U001–U120). `Movies_per_month` — films watched per month. `Episodes_per_month` — series episodes watched per month.
- **One row = one subscriber.** The two viewing measures are the only features used for clustering; `UserID` is an identifier, never a feature.
- **Source:** a teaching dataset created for this lab pack, simulated from realistic viewing patterns so that every class works with identical data.
- **Limitations:** because the data is simulated and covers one service and one month, the segments you find are for learning the method — they are not a market research result for any real platform.

## Learning outcomes
After completing this lab, you can:
1. Load a dataset with pandas and inspect its structure, ranges and quality before clustering it.
2. Use the elbow method (WCSS against k) to choose a number of clusters, and explain why the smallest WCSS cannot make that choice.
3. Train a K-Means model with a fixed seed, and read its inertia, cluster sizes and centroids.
4. Profile and name clusters from their centroids, in plain language a non-technical team can use.
5. Build a dendrogram and an agglomerative (hierarchical) clustering with Ward linkage, and recover the clusters' centroids with `NearestCentroid`.
6. Compare two clustering methods and two K-Means seeds on the same data, and judge how stable the segmentation is.

## Prerequisites
You should already know: what a variable and a data table are; how to draw a scatter plot; and the idea of distance between two points on a graph. If any of this is new, first review the data-handling chapter of the book (Chapter 4) and your notes on scatter plots. Everything else is introduced in the steps. Note that clustering needs no labels and no train/test split — there is nothing to predict yet, so all 120 subscribers are clustered together.

## Before you begin
**Option 1 — Google Colab (recommended).** Open https://colab.research.google.com, create a new notebook, and upload `streaming_users_lab13.csv` using the Files panel on the left. ⚠️ Colab forgets uploaded files when the session disconnects — if that happens, upload the file again before running anything. The first code cell of this lab checks that the file is present.

**Option 2 — Local Python.** You need Python 3.10 or newer with these packages: `pip install pandas numpy matplotlib scikit-learn scipy jupyter`. Save the CSV **in the same folder as your notebook** and run the notebook from that folder.

**File check (both options).** Run this first; it must print `Dataset found`:
```python
import os
assert os.path.exists("streaming_users_lab13.csv"), "Dataset not found — upload it (Colab) or place it beside this notebook (local)."
print("Dataset found")
```

**How this lab is answered.** Everything — code and written answers — goes in **one notebook**. Each part ends with a Markdown cell headed `## Part X — My answers` where you write the answers to that part's written questions, in your own words. There is no separate report file.

**File name for submission:** `Lab13_<YourStudentID>.ipynb`. Before submitting, use **Restart and Run All** so every output in the notebook comes from one clean run, in order.

**A warning about cluster labels.** The numbers 0, 1, 2, 3 that the algorithms attach to clusters are arbitrary names, not rankings and not meanings: cluster 3 is not "higher" than cluster 0, and the same group of viewers can receive a different number in a different run or a different method. Always compare clusters by their **profiles** (centroids and sizes), never by their label numbers alone.

## Part A — Explore the data (25 marks)
1. Import exactly these, in one cell: `import pandas as pd`, `import numpy as np`, `import matplotlib.pyplot as plt`, `from sklearn.cluster import KMeans, AgglomerativeClustering`, `import scipy.cluster.hierarchy as sch`, and `from sklearn.neighbors import NearestCentroid`. *(5 marks)*
2. Load the data with `df = pd.read_csv("streaming_users_lab13.csv")`. Display the first 5 rows with `print(df.head())` and print the shape with `print(df.shape)`, and write the shape in your Part A answers cell. Self-check: the shape must show 120 rows and 3 columns — if it does not, you have loaded the wrong file; stop and fix that first. *(5 marks)*
3. Print the extremes of both viewing measures with `print(df['Movies_per_month'].min(), df['Movies_per_month'].max())` and `print(df['Episodes_per_month'].min(), df['Episodes_per_month'].max())`, then their means with `print(round(df['Movies_per_month'].mean(), 2))` and `print(round(df['Episodes_per_month'].mean(), 2))`, and write all six numbers in your Part A answers cell. *(5 marks)*
4. Check quality: print the missing counts with `print(df.isnull().sum())`, the duplicate count with `print(df.duplicated().sum())`, and the number of distinct subscribers with `print(df['UserID'].nunique())`. **Decision rule:** report all three results in your answers cell. Missing values are not expected — if you find any, **stop, note the count, and tell your instructor; do not drop rows**, because every later step and expected value assumes all 120 subscribers in the file. *(3 marks)*
5. Draw a scatter plot of the raw data with exactly this code: `plt.scatter(df['Movies_per_month'], df['Episodes_per_month'])`, `plt.xlabel('Movies per month')`, `plt.ylabel('Series episodes per month')`, `plt.title('Streaming users — two viewing measures')`, `plt.show()`. *(3 marks)*
6. **Write in your Part A answers cell (4–5 sentences)** *(4 marks)*: (i) Looking at the scatter plot, how many natural groups do you think there are, and roughly where does each sit? (ii) The two measures have different spreads — compare the two ranges you printed in step 3. K-Means and hierarchical clustering both work with distances, so which measure will dominate those distances, and why? (iii) Are there subscribers who sit between the groups rather than inside one?

## Part B — Choosing k: the elbow method (15 marks)
1. Build the feature matrix with `X = df[['Movies_per_month', 'Episodes_per_month']].values` and print its shape with `print(X.shape)`. Note what is **not** in `X`: the `UserID` column — an identifier is not a viewing measure, and including it would let an arbitrary numbering pull the clusters apart. *(5 marks)*
2. Run the elbow loop with exactly this code — it fits K-Means for every k from 1 to 10 with the chapter's settings (`init='k-means++'`) and a fixed seed, and collects each fit's WCSS (the `inertia_`):
```python
wcss = []
for i in range(1, 11):
    km_i = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    km_i.fit(X)
    wcss.append(km_i.inertia_)
print([round(w, 1) for w in wcss])
```
*(5 marks)*
3. Draw the elbow graph with exactly this code: `plt.plot(range(1, 11), wcss, marker='o')`, `plt.xlabel('Number of clusters (k)')`, `plt.ylabel('WCSS')`, `plt.title('The Elbow Method')`, `plt.show()`. *(2 marks)*
4. **Write in your Part B answers cell (3–4 sentences)** *(3 marks)*: Where is the elbow in your graph? Support the choice with the falls in WCSS: how much does WCSS drop from k = 3 to k = 4, from k = 4 to k = 5, and from k = 5 to k = 6? Then explain why "choose the k with the smallest WCSS" can never be the rule — what would happen at k = 120, and why would that segmentation be useless?

## Part C — K-Means with k = 4 (20 marks)
1. Fit the model with exactly: `kmeans = KMeans(n_clusters=4, init='k-means++', random_state=42, n_init=10)`, then `y_kmeans = kmeans.fit_predict(X)`. *(5 marks)*
2. Print the WCSS of this fit with `print(f"{kmeans.inertia_:.1f}")` — it must match the k = 4 entry of your Part B list — then the cluster sizes with `sizes_km = np.bincount(y_kmeans)` and `print(sizes_km)`, and write the inertia and the four sizes in your Part C answers cell. *(4 marks)*
3. Print the centroids with `print(np.round(kmeans.cluster_centers_, 1))`, and copy the four centroids into the table in your Part C answers cell. *(2 marks)*
4. Draw the clusters with exactly this code: `plt.scatter(X[:, 0], X[:, 1], c=y_kmeans)`, then the centroids on top: `plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=200, marker='X', c='red')`, `plt.xlabel('Movies per month')`, `plt.ylabel('Series episodes per month')`, `plt.title('Viewer segments — K-Means (k = 4)')`, `plt.show()`. *(3 marks)*
5. **Write in your Part C answers cell** *(6 marks)*: complete the profile table (cluster number, centroid, size, and a plain-language name you give the segment, such as "casual viewers"), then answer in 2–3 sentences: which cluster is the largest and which the smallest? And which **two** segments are closest to each other — judge from the centroids — and therefore the hardest to tell apart? Say what it is about those two groups' viewing that makes them neighbours.

## Part D — Hierarchical clustering (25 marks)
1. Build the dendrogram with exactly this code: `linked = sch.linkage(X, method='ward')`, `sch.dendrogram(linked)`, `plt.title('Dendrogram')`, `plt.xlabel('Users')`, `plt.ylabel('Euclidean distance')`, `plt.show()`. Then print the height of the final merge with `print(round(linked[-1, 2], 1))` and write it in your Part D answers cell. *(4 marks)*
2. Fit the agglomerative model with exactly: `hc = AgglomerativeClustering(n_clusters=4, linkage='ward')`, then `y_hc = hc.fit_predict(X)`, then the sizes with `sizes_hc = np.bincount(y_hc)` and `print(sizes_hc)`, and write the four sizes in your Part D answers cell. (One version note: the chapter's code was written for an older scikit-learn and passes `affinity='euclidean'`; current versions removed that argument — Ward linkage already works with Euclidean distances, so the call above is the modern equivalent.) *(5 marks)*
3. Draw the hierarchical clusters with exactly this code: `plt.scatter(X[:, 0], X[:, 1], c=y_hc)`, `plt.xlabel('Movies per month')`, `plt.ylabel('Series episodes per month')`, `plt.title('Viewer segments — Hierarchical (Ward)')`, `plt.show()`. *(3 marks)*
4. Recover the hierarchical clusters' centroids the way the chapter does — with a nearest-centroid model fitted on the hierarchical labels: `clf = NearestCentroid()`, `clf.fit(X, y_hc)`, `print(np.round(clf.centroids_, 1))`, and copy the four centroids into your Part D answers cell. *(4 marks)*
5. **Write in your Part D answers cell (3–4 sentences)** *(4 marks)*: Compare the two segmentations **by profile, not by label number** (the same viewers may carry different numbers in the two methods). Compare the sorted size lists and the two sets of centroids: are these the same four segments, found twice? What does it mean for the content team's confidence if two different methods agree — and what would it have meant if they had disagreed?
6. **Write in your Part D answers cell (3–4 sentences)** *(5 marks)*: The content team asks: "So which segmentation do we build the homepage on?" Choose **one** method — K-Means or hierarchical — and defend the choice with one practical reason (think about: a brand-new subscriber arrives tomorrow — which method can place them in a segment, and how? Or: which method's result can change if it is simply run again?). End with one sentence naming something the team must **not** conclude from any clustering: the segments describe *what* viewers watch, not *why*.
7. **Your personal sample:** repeat the K-Means fit on a sample that is personal to you, using fresh variable names so nothing from Parts B–E is overwritten:
```python
df_p = df.sample(n=80, random_state=<the last two digits of your student ID, as a number from 0 to 99>)
X_p = df_p[['Movies_per_month', 'Episodes_per_month']].values
km_p = KMeans(n_clusters=4, init='k-means++', random_state=42, n_init=10)
labels_p = km_p.fit_predict(X_p)
inertia_p = km_p.inertia_
sizes_p = sorted(np.bincount(labels_p).tolist(), reverse=True)
print(f"{inertia_p:.1f}")
print(sizes_p)
```
(Example: if your student ID ends in 07, write `random_state=7`. If your ID does not end in two digits at all, ask your instructor for your seed before you start.) Write your printed inertia and your four sizes, largest first, in your answers cell. **Leave the original `df`, `X`, `kmeans`, `y_kmeans`, `hc` and `y_hc` untouched — Part E and the grader use them.** **One sentence:** your personal sample holds only 80 of the 120 subscribers — why do your inertia and sizes differ from Part C's, even though the algorithm, k and settings are identical? *(0 marks — required. It gives your submission its own numbers, which your instructor can check against the student ID in your file name.)*

## Part E — Stability, new viewers, and a critique (15 marks)
1. From Part C you have the k = 4 inertia and the four cluster sizes. Write the inertia and the largest cluster's size in your Part E answers cell. *(1 mark)*
2. The chapter's own code uses `random_state=0`. Refit with exactly: `kmeans0 = KMeans(n_clusters=4, init='k-means++', random_state=0, n_init=10)`, `y_km0 = kmeans0.fit_predict(X)`, `print(f"{kmeans0.inertia_:.1f}")`, `print(np.bincount(y_km0))`. Write the inertia and the four sizes in your Part E answers cell. *(4 marks)*
3. Place two new subscribers into the Part C segments, using a nearest-centroid model fitted on the K-Means labels: `clf_km = NearestCentroid()`, `clf_km.fit(X, y_kmeans)`, `print(clf_km.predict([[16, 6]]))`, `print(clf_km.predict([[4, 31]]))`. Write the two predicted cluster numbers in your Part E answers cell, with the segment name you gave each cluster in Part C. *(3 marks)*
4. **Write in your Part E answers cell (5–6 sentences)** *(7 marks)*: (i) Did changing the seed in step 2 change the segmentation? Judge from the inertia and the sizes, not from the label numbers. What does that tell you about this dataset — and why might a messier dataset behave differently? (ii) A subscriber who watches 10 movies and 18 episodes a month sits between the segments: what does a hard cluster label hide about such a viewer, and what could the content team do instead of treating the label as exact? (iii) Name **one** extra per-subscriber measure that would most improve these segments, and say why.

## Deliverables (submit on Canvas)
- One file: `Lab13_<YourStudentID>.ipynb`, restarted and run all the way through, with every part's code, outputs, plots, and `## Part X — My answers` Markdown cells in order.
- Nothing else is required. Do not submit screenshots or a separate report.
- ⚠️ A submission missing the Part D step 7 personal sample is **returned unmarked**.

## Rubric (100 points)
| Criterion | Points | Full credit | Partial credit | No credit |
|---|---|---|---|---|
| A1–A2: Imports and loading | 10 | Exact import set; data loaded; first rows and shape (120 × 3) shown | Minor omission that does not block later parts | Data not loaded or wrong file |
| A3–A4: Ranges, means, quality checks | 8 | Steps 5/3 — both ranges and both means match the answer key (5); missing/duplicate counts and the 120 distinct IDs reported, decision rule followed (3) | One check missing or values reported without the decision | Checks absent |
| A5–A6: Scatter and judgement | 7 | Steps 3/4 — labelled scatter of the raw data (3); written judgement states the group count and positions, the spread/distance consequence, and the between-group subscribers (4) | Plot or one written element missing; judgement generic | Neither |
| B: The elbow method | 15 | Steps 5/5/2/3 — X built from the two viewing measures only, shape (120, 2) (5); the exact elbow loop with the chapter's settings and seed 42, all ten WCSS values printed (5); labelled elbow graph (2); elbow located at k = 4 from the falls, with the k = 120 argument against smallest-WCSS (3) | Loop correct but graph or explanation missing | Different settings/seed, or k chosen by smallest WCSS |
| C: K-Means segmentation | 20 | Steps 5/4/2/3/6 — model fitted with the exact settings (5); inertia 1995.7 and sizes 29/30/31/30 in label order (4); centroids printed to 1 decimal (2); coloured scatter with centroids marked (3); profile table names all four segments from their centroids, with largest/smallest and the closest pair identified (6) | Numbers right but profiles generic, or the plot missing | Model not fitted, or profiles invented without the centroids |
| D: Hierarchical clustering (code) | 16 | Steps 4/5/3/4 — dendrogram built with Ward linkage and the final merge height printed (4); agglomerative model fitted with n_clusters=4, Ward, sizes printed (5); coloured scatter (3); hierarchical centroids recovered with NearestCentroid and printed (4) | One step missing or a wrong setting that does not change the segments | No dendrogram or no agglomerative fit |
| D: Comparison and the manager answer | 9 | Steps 4/5 — comparison by sorted sizes and centroids, concluding whether the same four segments were found twice and what agreement means (4); manager answer chooses one method with a practical reason and states the not-a-cause caution (5) | Comparison done by label numbers, or the caution missing | No comparison, or an unjustified method choice |
| E: Stability, new viewers, critique | 15 | Steps 1/4/3/7 — Part C inertia and largest size restated (1); seed-0 refit with its inertia and sizes (4); both new subscribers placed, with segment names (3); critique judges stability from the numbers, treats the between-segments viewer honestly, and proposes one improving measure with a reason (7) | Refit or predictions done but critique generic | No refit, or labels treated as exact truths |

*Partial credit: there are no flat partial values. Award the step values that are met, using each row's step split (for example, in row B: X build 5 + elbow loop 5 + graph 2 + explanation 3) — the Partial credit column describes the typical case, and the marker deducts only the step values that are missing or wrong.*

*The personal-sample step (Part D step 7) carries no marks but is required: a submission without it is returned unmarked.*

---
*Learn and Feel Labs · Prof. Parteek Bhatia · Machine Learning with Python (Cambridge University Press). Licensed CC BY-NC 4.0 — see LICENSE at repository root.*
