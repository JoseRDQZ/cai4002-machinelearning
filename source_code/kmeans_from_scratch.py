# kmeans_from_scratch.py
#
# Implementation of K-means clustering without using sklearn's KMeans.
# This module will be used in the main analysis script to:
#   - Run K-means for different K values (for the elbow method)
#   - Obtain cluster labels and centroids for the chosen K
#
# The implementation is written to be:
#   - Clear and easy to explain in a report
#   - Deterministic when a random_state is provided
#   - Independent of external ML libraries

from typing import List, Tuple
import numpy as np


def initialize_centroids(
    X: np.ndarray,
    k: int,
    random_state: int | None = None
) -> np.ndarray:
    """
    Initializes centroids by randomly selecting k distinct data points from X.

    Parameters
    ----------
    X : np.ndarray
        Data matrix of shape (n_samples, n_features).
    k : int
        Number of clusters.
    random_state : int | None
        Optional seed for reproducibility.

    Returns
    -------
    centroids : np.ndarray
        Initial centroids of shape (k, n_features).
    """
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    n_samples = X.shape[0]
    if k > n_samples:
        raise ValueError("k cannot be greater than the number of samples.")

    rng = np.random.default_rng(random_state)
    indices = rng.choice(n_samples, size=k, replace=False)
    centroids = X[indices].copy()
    return centroids


def compute_distances(
    X: np.ndarray,
    centroids: np.ndarray
) -> np.ndarray:
    """
    Computes the squared Euclidean distance from each point in X
    to each centroid.

    Parameters
    ----------
    X : np.ndarray
        Data matrix of shape (n_samples, n_features).
    centroids : np.ndarray
        Centroids matrix of shape (k, n_features).

    Returns
    -------
    distances : np.ndarray
        Matrix of squared distances of shape (n_samples, k),
        where distances[i, j] is the squared distance between
        sample i and centroid j.
    """
    # Using broadcasting: (n_samples, 1, n_features) - (1, k, n_features)
    diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    # Sum over features axis to get squared Euclidean distance
    distances = np.sum(diff ** 2, axis=2)
    return distances


def assign_clusters(distances: np.ndarray) -> np.ndarray:
    """
    Assigns each data point to the closest centroid based on distances.

    Parameters
    ----------
    distances : np.ndarray
        Matrix of squared distances of shape (n_samples, k).

    Returns
    -------
    labels : np.ndarray
        Cluster labels of shape (n_samples,), each in [0, k-1].
    """
    labels = np.argmin(distances, axis=1)
    return labels


def update_centroids(
    X: np.ndarray,
    labels: np.ndarray,
    k: int
) -> np.ndarray:
    """
    Updates centroids by computing the mean of all points assigned
    to each cluster.

    Parameters
    ----------
    X : np.ndarray
        Data matrix of shape (n_samples, n_features).
    labels : np.ndarray
        Cluster labels of shape (n_samples,).
    k : int
        Number of clusters.

    Returns
    -------
    new_centroids : np.ndarray
        Updated centroids of shape (k, n_features).
    """
    n_features = X.shape[1]
    new_centroids = np.zeros((k, n_features), dtype=float)

    for cluster_id in range(k):
        cluster_points = X[labels == cluster_id]
        if len(cluster_points) == 0:
            # If a cluster lost all its points, reinitialize it
            # randomly from the existing data.
            # This avoids division-by-zero and keeps k clusters.
            random_idx = np.random.randint(0, X.shape[0])
            new_centroids[cluster_id] = X[random_idx]
        else:
            new_centroids[cluster_id] = cluster_points.mean(axis=0)

    return new_centroids


def compute_wcss(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray
) -> float:
    """
    Computes the Within-Cluster Sum of Squares (WCSS).

    WCSS is the sum over all clusters of the squared distances
    between each point and its assigned centroid.

    Parameters
    ----------
    X : np.ndarray
        Data matrix of shape (n_samples, n_features).
    labels : np.ndarray
        Cluster labels of shape (n_samples,).
    centroids : np.ndarray
        Centroids matrix of shape (k, n_features).

    Returns
    -------
    wcss : float
        Total within-cluster sum of squares.
    """
    distances = compute_distances(X, centroids)
    # Pick the distance of each sample to its assigned centroid
    sample_distances = distances[np.arange(X.shape[0]), labels]
    wcss = float(np.sum(sample_distances))
    return wcss


def kmeans(
    X: np.ndarray,
    k: int,
    max_iter: int = 200,
    tol: float = 1e-4,
    random_state: int | None = None,
    verbose: bool = False
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """
    Runs the K-means clustering algorithm.

    Parameters
    ----------
    X : np.ndarray
        Data matrix of shape (n_samples, n_features).
    k : int
        Number of clusters.
    max_iter : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance based on centroid movement.
    random_state : int | None
        Optional seed for centroid initialization.
    verbose : bool
        If True, prints WCSS at each iteration for debugging.

    Returns
    -------
    labels : np.ndarray
        Final cluster labels of shape (n_samples,).
    centroids : np.ndarray
        Final centroids of shape (k, n_features).
    wcss_history : List[float]
        WCSS value per iteration, useful for debugging or analysis.
    """
    # Initialize centroids
    centroids = initialize_centroids(X, k, random_state=random_state)
    wcss_history: List[float] = []

    for iteration in range(max_iter):
        # Step 1: assign each point to the nearest centroid
        distances = compute_distances(X, centroids)
        labels = assign_clusters(distances)

        # Step 2: recompute centroids based on current assignments
        new_centroids = update_centroids(X, labels, k)

        # Compute WCSS for monitoring / debugging
        wcss = compute_wcss(X, labels, new_centroids)
        wcss_history.append(wcss)

        if verbose:
            print(f"Iteration {iteration + 1:3d} - WCSS: {wcss:.4f}")

        # Check convergence by centroid movement
        centroid_shift = np.linalg.norm(new_centroids - centroids)
        if centroid_shift < tol:
            if verbose:
                print(f"Converged after {iteration + 1} iterations "
                      f"(shift={centroid_shift:.6f} < tol={tol}).")
            centroids = new_centroids
            break

        centroids = new_centroids

    return labels, centroids, wcss_history


def run_elbow(
    X: np.ndarray,
    k_values: List[int],
    max_iter: int = 200,
    tol: float = 1e-4,
    random_state: int | None = None
) -> List[Tuple[int, float]]:
    """
    Runs K-means for multiple K values and collects WCSS for
    elbow-curve analysis.

    Parameters
    ----------
    X : np.ndarray
        Standardized numeric data of shape (n_samples, n_features).
    k_values : List[int]
        List of K values to evaluate.
    max_iter : int
        Maximum iterations for each run.
    tol : float
        Convergence tolerance.
    random_state : int | None
        Optional seed for centroid initialization.

    Returns
    -------
    results : List[Tuple[int, float]]
        List of (k, final_wcss) tuples.
    """
    results: List[Tuple[int, float]] = []

    for k in k_values:
        labels, centroids, wcss_history = kmeans(
            X,
            k=k,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            verbose=False
        )
        final_wcss = wcss_history[-1]
        results.append((k, final_wcss))

    return results


if __name__ == "__main__":
    # Small self-test on synthetic data.
    # This is only for verifying that the K-means implementation works.
    rng = np.random.default_rng(42)

    # Create a simple dataset with three clusters in 2D
    cluster_1 = rng.normal(loc=[-2, 0], scale=0.5, size=(50, 2))
    cluster_2 = rng.normal(loc=[2, 0], scale=0.5, size=(50, 2))
    cluster_3 = rng.normal(loc=[0, 3], scale=0.5, size=(50, 2))

    X_test = np.vstack([cluster_1, cluster_2, cluster_3])

    print("Synthetic test dataset shape:", X_test.shape)

    labels, centroids, wcss_history = kmeans(
        X_test,
        k=3,
        max_iter=100,
        tol=1e-4,
        random_state=0,
        verbose=True
    )

    print("\nFinal centroids:")
    print(centroids)

    print("\nWCSS history (first 5 values):", wcss_history[:5])
    print("WCSS history (last 5 values):", wcss_history[-5:])

    elbow_results = run_elbow(X_test, k_values=[1, 2, 3, 4, 5], random_state=0)
    print("\nElbow results (k, WCSS):")
    for k, wcss in elbow_results:
        print(f"  k={k}: WCSS={wcss:.4f}")
