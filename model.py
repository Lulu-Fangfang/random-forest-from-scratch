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
    mix_ratio = 0
    if len(value) == 1:
        return mix_ratio
    elif len(value) == 2:

        mix_ratio = counts[1] / np.sum(counts)
    else:
        mix_ratio = np.sum(counts[1:]) / np.sum(counts)

    return mix_ratio

# Step 2 - split_dataset
import numpy as np

def split_dataset(features, labels, feature_index, threshold):
    # TODO: partition rows into left (feature <= threshold) and right (feature > threshold)
    features = np.asarray(features, dtype = float)
    labels = np.asarray(labels, dtype = int)
    left_index = np.flatnonzero(features[:, feature_index] <= threshold)
    right_index = np.flatnonzero(features[:, feature_index] > threshold)

    return features[left_index],labels[left_index], features[right_index], labels[right_index]

# Step 3 - split_score (not yet solved)
# TODO: implement

# Step 4 - best_split (not yet solved)
# TODO: implement

# Step 5 - should_stop (not yet solved)
# TODO: implement

# Step 6 - leaf_prediction (not yet solved)
# TODO: implement

# Step 7 - build_tree (not yet solved)
# TODO: implement

# Step 8 - predict_example_tree (not yet solved)
# TODO: implement

# Step 9 - predict_tree (not yet solved)
# TODO: implement

# Step 10 - bootstrap_sample (not yet solved)
# TODO: implement

# Step 11 - feature_subset (not yet solved)
# TODO: implement

# Step 12 - train_forest (not yet solved)
# TODO: implement

# Step 13 - combine_predictions (not yet solved)
# TODO: implement

# Step 14 - predict_forest (not yet solved)
# TODO: implement

# Step 15 - accuracy (not yet solved)
# TODO: implement

