# Lab 4 — Optional Extension (ungraded enrichment, ~30 minutes)

Work in a **duplicate of your completed Lab 4 notebook** — never in the file you submit, because this work must not overwrite `X`, `X_scaled`, `pca` or the other graded variables. The duplicate already contains your cleaned, imputed `df_clean`, built with your own imputation branch.

## (a) Min-max scaling instead of standard scaling
Scale the same four numeric columns with `MinMaxScaler`, which squeezes each column into the range 0 to 1 using its minimum and maximum, then re-run the PCA on the result (the one-hot columns stay as they are):
```
from sklearn.preprocessing import MinMaxScaler
scaler_mm = MinMaxScaler()
X_mm = X.copy()
X_mm[['Distance_km', 'Passengers', 'Delay_min', 'Duration_min']] = scaler_mm.fit_transform(X[['Distance_km', 'Passengers', 'Delay_min', 'Duration_min']])
pca_mm = PCA(n_components=2)
X_pca_mm = pca_mm.fit_transform(X_mm)
print(f"{pca_mm.explained_variance_ratio_[0]:.3f} {pca_mm.explained_variance_ratio_[1]:.3f}")
print(f"{pca_mm.explained_variance_ratio_.sum():.3f}")
```
Compare the cumulative share with your Part E result. Which scaling gives the higher two-component share here, and why does changing the scaling change the components at all, when the data underneath has not changed?

## (b) Label encoding instead of one-hot encoding
Replace the two one-hot columns with a single numeric code for `RouteType`, standard-scale the numerics exactly as in Part D, and re-run the PCA:
```
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
X_le = df_clean[['Distance_km', 'Passengers', 'Delay_min', 'Duration_min']].copy()
X_le['RouteType_code'] = le.fit_transform(df_clean['RouteType'])
scaler_le = StandardScaler()
X_le[['Distance_km', 'Passengers', 'Delay_min', 'Duration_min']] = scaler_le.fit_transform(X_le[['Distance_km', 'Passengers', 'Delay_min', 'Duration_min']])
pca_le = PCA(n_components=2)
X_pca_le = pca_le.fit_transform(X_le)
print(f"{pca_le.explained_variance_ratio_[0]:.3f} {pca_le.explained_variance_ratio_[1]:.3f}")
print(f"{pca_le.explained_variance_ratio_.sum():.3f}")
```
The cumulative share comes out close to your Part E result. In two or three sentences, explain why label encoding is still the wrong choice for a category like `RouteType` — your answer must say what the single code column claims about the categories, and what would go wrong with three or more unordered categories.
