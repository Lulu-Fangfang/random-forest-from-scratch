"""
Random Forest from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impurity
import numpy as np


def impurity(labels):
    """Return a non-negative impurity score for a 1D array of integer class labels."""
    # TODO: score how mixed the labels are; 0 for a pure set, larger for more mixed sets.
    labels = np.asarray(labels)
    
    value ,counts = np.unique(labels, return_counts = True)
    probabilities = counts / labels.size
    return float(1.0 - np.sum(probabilities ** 2))

# Step 2 - split_dataset
import numpy as np

def split_dataset(features, labels, feature_index, threshold):
    # TODO: partition rows into left (feature <= threshold) and right (feature > threshold)
    features = np.asarray(features, dtype = float)
    labels = np.asarray(labels, dtype = int)
    left_index = np.flatnonzero(features[:, feature_index] <= threshold)
    right_index = np.flatnonzero(features[:, feature_index] > threshold)

    return features[left_index],labels[left_index], features[right_index], labels[right_index]

# Step 3 - split_score
def split_score(parent_labels, left_labels, right_labels):
    # TODO: return a score where higher means the children are purer than the parent.
    left_score = impurity(left_labels)
    right_score = impurity(right_labels)
    parent_score = impurity(parent_labels)
    left_weight = len(left_labels)
    right_weight = len(right_labels)
    n = len(parent_labels)

    return  parent_score - (left_weight/ n) * left_score - (right_weight / n) * right_score

# Step 4 - best_split
import numpy as np

def best_split(features, labels, feature_indices):
    # TODO: search feature_indices for the (feature, threshold) that best improves purity.
    best = {"feature_index": None, "threshold": None, "score": 0.0}

    for feature_index in feature_indices:
        values = np.unique(features[:, feature_index])

        for low, high in zip(values[:-1], values[1:]):
            threshold = (float(low) + float(high)) / 2.0
            _, left_labels, _, right_labels = split_dataset(
                features, labels, feature_index, threshold
            )

            if len(left_labels) == 0 or len(right_labels) == 0:
                continue
            score = split_score(labels, left_labels, right_labels)
            if score > best["score"]:
                best = {
                    "feature_index": int(feature_index),
                    "threshold": threshold,
                    "score": float(score),
                }
    return best

# Step 5 - should_stop
def should_stop(labels, depth, max_depth, min_samples_split):
    """Return True if this node should become a leaf instead of splitting further."""
    # TODO: decide whether to stop growing based on purity, depth, and size...
    v = (labels == labels[0]).all()
    if v == True or depth >= max_depth or len(labels) < min_samples_split:
        return True
    return False

# Step 6 - leaf_prediction
def leaf_prediction(labels):
    # TODO: choose a single class label to output for a leaf given the labels that reached it
    labels = np.asarray(labels, dtype = int)
    v, c = np.unique(labels, return_counts=True)
    max_idx = np.argmax(c)
    max_v = v[max_idx]
    return int(max_v)

# Step 7 - build_tree
def build_tree(features, labels, max_depth=10, min_samples_split=2, feature_subset=None, depth=0):
    # TODO: recursively grow a decision tree, returning a nested dict of leaf/internal nodes.
    def make_leaf():
        return {"leaf": True, "prediction": int(leaf_prediction(labels))}
    
    if should_stop(labels, depth, max_depth, min_samples_split):
        return make_leaf()

    candidate_features = (
        range(features.shape[1])
        if feature_subset is None
        else list(feature_subset)
    )

    split = best_split(features, labels, candidate_features)
    feature_index = split["feature_index"]
    if feature_index is None:
        return make_leaf()

    threshold = split["threshold"]

    left_features, left_labels, right_features, right_labels = split_dataset(
        features, labels, feature_index, threshold
    )

    if len(left_labels) == 0 or len(right_labels) == 0:
        return make_leaf()


    child_options = {
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
        "feature_subset": None if feature_subset is None else candidate_features,
        "depth": depth + 1,
    }

    return {
        "leaf": False,
        "feature_index": int(feature_index),
        "threshold": float(threshold),
        "left": build_tree(left_features, left_labels, **child_options),
        "right": build_tree(right_features, right_labels, **child_options),



    }

# Step 8 - predict_example_tree
def predict_example_tree(tree, example):
    # TODO: walk the example down the fitted tree until you reach a leaf, then return its prediction.
    node = tree

    while not node["leaf"]:
        feature_value = example[node["feature_index"]]

        if feature_value <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]

    return int(node["prediction"])

# Step 9 - predict_tree
def predict_tree(tree, features):
    """Predict class labels for every row of `features` using a fitted decision tree.

    tree: dict returned by build_tree
    features: np.ndarray of shape (n, d)
    returns: np.ndarray of shape (n,) with integer class labels
    """
    # TODO: return predicted class for each row of features using the fitted tree.
    predictions = [predict_example_tree(tree, row) for row in features]
    return np.array(predictions, dtype = int)

# Step 10 - bootstrap_sample
def bootstrap_sample(features, labels, rng):
    # TODO: draw a bootstrap sample of rows (with replacement) using rng.
    n = features.shape[0]
    indices = rng.choice(n, size = n, replace=True)
    return features[indices], labels[indices]

# Step 11 - feature_subset
import numpy as np

def feature_subset(num_features, num_to_pick, rng):
    # TODO: return num_to_pick distinct random feature indices from range(num_features) using rng.
    if not 1 <= num_to_pick <= num_features:
        raise ValueError("num_to_pick 需要在1 到 num_features 之间")
    return rng.choice(num_features, size = num_to_pick, replace = False)

# Step 12 - train_forest
import numpy as np

def train_forest(features, labels, num_trees=10, max_depth=10, min_samples_split=2, num_features_per_split=None, random_state=0):
    # TODO: grow num_trees decision trees on bootstrap samples with random feature subsets.
    rng = np.random.default_rng(random_state)
    num_features = features.shape[1]

    if num_features_per_split is None:
        num_features_per_split = max(1, round(num_features ** 0.5))

    forest = []

    for _ in range(num_trees):
        sampled_features, sampled_labels = bootstrap_sample(features, labels, rng)
        indices = feature_subset(num_features, num_features_per_split, rng)

        tree = build_tree(sampled_features, sampled_labels, max_depth = max_depth,
        min_samples_split = min_samples_split, feature_subset = indices)
        forest.append({"tree": tree, "feature_indices":indices})
    return forest

# Step 13 - combine_predictions
def combine_predictions(tree_predictions):
    # TODO: aggregate the per-tree predictions of an ensemble into one prediction per example.
    n = tree_predictions.shape[1]
    predictions = np.empty(n, dtype = int)

    for i in range(n):
        votes = tree_predictions[:, i]
        labels, counts = np.unique(votes, return_counts=True)
        predictions[i] = labels[np.argmax(counts)]
    return predictions

# Step 14 - predict_forest
def predict_forest(forest, features):
    # TODO: predict classes for a dataset using the whole trained forest.
    tree_predictions = np.array([
        predict_tree(entry["tree"], features)
        for entry in forest
        
    ], dtype = int)
    return combine_predictions(tree_predictions)

# Step 15 - accuracy
def accuracy(predictions, labels):
    # TODO: compute the fraction of entries where predictions equals labels
    return float((predictions == labels).mean())

