# Clustering Models
- [[Supervised & Unsupervised Learning|Unsupervised]] problem: group data points so that points in the same `cluster` are similar, and points in different clusters are different

- No labels, the model finds the groups itself
- "Similar" = small **distance**, usually Euclidean: $d(a, b) = \sqrt{\sum_{i}(a_i - b_i)^2}$
- Example: given purchase history of customers, find groups of similar customers

## Types
| Type | Idea | Needs `k`? | Cluster shape |
|---|---|---|---|
| Centroid-based | Each point joins the nearest center | Yes | Round, similar size |
| Hierarchical | Build a tree by merging (or splitting) clusters | No, cut the tree at a level | Depends on linkage |
| Density-based | Crowded regions separated by empty regions | No | Any shape, marks `noise` |

## Choosing `k`
- `k` is a **hyper-parameter**
- *Elbow Method*: plot `inertia` vs `k`, pick the bend
    - `inertia`: sum of squared distances from each point to its cluster center
    - Always drops as `k` grows (`0` at `k = n`), so look for the bend, not the minimum

## Evaluation
- No ground truth, so harder than Supervised
- *Silhouette Score*: $s = \frac{b - a}{\max(a, b)}$
    - `a` = avg distance to own cluster, `b` = avg distance to nearest other cluster
    - Range `-1` to `1`: near `1` well clustered, near `0` on the border, negative probably wrong cluster
- If true labels exist: Adjusted Rand Index

## Models
- [[K-Means]]: Centroid-based
- [[Hierarchical Clustering]]: Hierarchical
- [[DBSCAN]]: Density-based
- [[Gaussian Mixture Models]]

## How to Decide
- Do I know the number of clusters?
    - Yes → [[K-Means]]
    - No → [[Hierarchical Clustering]] / [[DBSCAN]]
- Are the clusters non-round or is there noise?
    - Yes → [[DBSCAN]]

- Always **scale** features first, distance-based methods get dominated by large-range features