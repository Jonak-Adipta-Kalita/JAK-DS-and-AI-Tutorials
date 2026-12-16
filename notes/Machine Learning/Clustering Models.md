# Clustering Models
- [[Supervised & Unsupervised Learning|Unsupervised]] problem, group data points into `clusters`
- Same cluster = similar, different clusters = different
- Training set has only $x^{(i)}$, no labels
- Example: given purchase history of customers → find groups of similar customers

## Similarity
- "Similar" = small distance. Euclidean: $d(a, b) = \sqrt{\sum_{j}(a_j - b_j)^2}$
- A feature with a large range dominates the distance, so always scale first, see [[Linear Regression#Feature Scaling]]

## Types

| Type | Idea | Needs `k`? | Cluster shape |
|---|---|---|---|
| Centroid-based | Each point joins the nearest center | Yes | Round, similar size |
| Hierarchical | Build a tree by merging (or splitting) clusters | No, cut the tree at a level | Depends on linkage |
| Density-based | Crowded regions separated by empty regions | No | Any shape, marks `noise` |

## Choosing `k`
- `k` = number of clusters, a **hyperparameter** set before training. Often ambiguous, depends on the data and the goal
- *Elbow Method*: plot cost (`inertia`) vs `k`, pick the bend
    - `inertia`: sum of squared distances from each point to its assigned center
    - Always drops as `k` grows (`0` at `k = m`), so look for the bend, not the minimum
    - The elbow is not always clear
- *Downstream purpose*: often the best way to pick `k`, e.g. T-shirt sizes `S / M / L` vs `XS / S / M / L / XL` depends on cost vs fit

## Evaluation
- No ground truth, harder than Supervised
- *Silhouette Score*: $s = \frac{b - a}{\max(a, b)}$, range `-1` to `1`
    - `a` = avg distance to own cluster, `b` = avg distance to nearest other cluster
    - near `1` well clustered, near `0` on the border, negative probably wrong cluster
- If true labels exist, use external metrics like Adjusted Rand Index

## Common Issues
- *Outliers*: pull centers, or form tiny clusters
- *Initialization*: some methods depend on the starting point, runs can differ
- *High dimensions*: distances lose meaning, consider [[Dimensionality Reduction]] first

## Models
- [[K-Means]] (Centroid-based)
- [[Hierarchical Clustering]] (Hierarchical)
- [[DBSCAN]] (Density-based)
- [[Gaussian Mixture Models]]

### How to Decide
- Know the number of clusters?
    - Yes → [[K-Means]]
    - No → [[Hierarchical Clustering]] / [[DBSCAN]]
- Non-round clusters or noise? → [[DBSCAN]]
- Want rare unusual points instead of groups? → Anomaly Detection, see [[Supervised & Unsupervised Learning#Unsupervised Learning]]