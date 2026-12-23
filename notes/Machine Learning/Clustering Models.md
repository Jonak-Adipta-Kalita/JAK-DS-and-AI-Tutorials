# Clustering Models
- "*An [[Supervised & Unsupervised Learning|Unsupervised]] Problem, where we group Data Points into **Clusters***"
- Same Cluster -> *Similar* | Different Clusters -> *Different*
- Only $x^{(i)}$, no Labels
- **Example**: Customer Purchase History -> Groups of similar Customers

## Similarity
- "Similar" just means *small Distance*
- **Euclidean**: $\boxed{d(a,b) = \sqrt{\sum_j (a_j - b_j)^2}}$
- **\*** A Feature with a large Range dominates the Distance, so *always scale first*, see [[Linear Regression#Feature Scaling]]

## Types
- **Centroid-Based**: Each Point joins the *nearest Center*
    - Needs $k$ | Round, similar sized Clusters

- **Hierarchical**: Build a *Tree* by merging (or splitting) Clusters
    - No $k$, cut the Tree at some level | Shape depends on *Linkage*

- **Density-Based**: *Crowded Regions* separated by empty ones
    - No $k$ | Any Shape, also marks *Noise*

## Choosing k
- $k$ = Number of Clusters, a **Hyperparameter**. Often ambiguous, depends on Data and Goal

- **Elbow Method**: Plot *Inertia* vs $k$, pick the bend
    - **Inertia**: Sum of Squared Distances of each Point from its Center
    - **\*** It always drops as $k$ grows (0 at $k = m$), so look for the *bend*, not the minimum
    - The Elbow is not always clear

- **Downstream Purpose**: Often the best way
    - T-Shirt Sizes S/M/L vs XS/S/M/L/XL -> depends on *Cost vs Fit*

## Evaluation
- No *Ground Truth*, so harder than Supervised
- **Silhouette Score**: $\boxed{s = \frac{b-a}{\max(a,b)}}$ ranges from -1 to 1
    - $a$ = Avg. Distance to *own* Cluster | $b$ = Avg. Distance to *nearest other* Cluster
    - Near 1 -> Well Clustered | Near 0 -> On the Border | Negative -> Probably wrong Cluster
- If true Labels exist -> *Adjusted Rand Index*

## Common Issues
- **Outliers**: Pull Centers, or form tiny Clusters
- **Initialization**: Some Methods depend on the Starting Point, so runs can differ
- **High Dimensions**: Distances lose meaning -> [[Dimensionality Reduction]] first

## How to Decide
- Know the Number of Clusters? -> [[K-Means]]
- Don't know? -> [[Hierarchical Clustering]] / [[DBSCAN]]
- Non-Round Clusters or Noise? -> [[DBSCAN]]
- Want rare unusual Points? -> That's Anomaly Detection, see [[Supervised & Unsupervised Learning#Unsupervised Learning]]

## Map of Contents
- -> [[K-Means]] (Centroid)
- -> [[Hierarchical Clustering]]
- -> [[DBSCAN]] (Density)
- -> [[Gaussian Mixture Models]]
