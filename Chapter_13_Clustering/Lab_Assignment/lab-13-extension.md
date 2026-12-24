# Lab 13 — Optional Extension (ungraded enrichment, ~30 minutes)

Work in a **duplicate of your completed Lab 13 notebook** — never in the file you submit, because this work must not overwrite `kmeans`, `y_kmeans` or the other graded variables. The duplicate already contains the imports, the loaded data and the feature matrix `X`.

## (a) Standardised features — does scaling change the segments?
In Part A you found that episodes span a wider range than movies, so episode differences dominate the distances. Re-run K-Means on standardised features (a technique from Chapter 4 of the book) and see whether the segments survive:
```
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
kmeans_s = KMeans(n_clusters=4, init='k-means++', random_state=42, n_init=10)
y_s = kmeans_s.fit_predict(X_scaled)
print(f"{kmeans_s.inertia_:.1f}")
print(np.bincount(y_s))
for c in range(4):
    print(c, np.round(X[y_s == c].mean(axis=0), 1), int((y_s == c).sum()))
```
The last loop reports each new cluster's centre in the *original* units, so you can match the new clusters to your Part C segments by profile. Compare the sizes and profiles with Part C: which segments survive unchanged, and which border moves? And why must the printed inertia **not** be compared with Part C's 1995.7?

## (b) A different linkage — complete instead of Ward
Chapter 13 itself works with Ward linkage only; this part deliberately steps beyond the chapter to show how much a clustering can depend on that one choice. Re-run the hierarchical clustering with a different linkage criterion, keeping everything else the same:
```
hc_complete = AgglomerativeClustering(n_clusters=4, linkage='complete')
y_complete = hc_complete.fit_predict(X)
print(np.bincount(y_complete))
for c in range(4):
    print(c, np.round(X[y_complete == c].mean(axis=0), 1), int((y_complete == c).sum()))
```
Compare the four profiles with the Ward result from Part D. Which segments survive, and which are carved differently? Ward linkage merges the pair of clusters whose union raises the within-cluster variance least; complete linkage merges by the *farthest* pair of points between two clusters. In one or two sentences: what does the difference between the two results tell you about how much of a clustering is "in the data" and how much is in the choices the analyst made?
