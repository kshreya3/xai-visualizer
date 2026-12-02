"""
LOREsa-style local explanation engine.

For a target instance:
  1. Generate a synthetic neighborhood around it (uniform or Gaussian
     perturbation of numeric features, resampling of categorical features).
  2. Label the neighborhood with the black-box model.
  3. Fit a shallow decision tree surrogate on the neighborhood.
  4. Project the neighborhood into 2D (PCA, t-SNE or UMAP) for the scatter view.
  5. Serialize the surrogate tree into a JSON node-link structure, and for
     every neighborhood point record which tree node (leaf) it falls into
     and the full root->leaf path, so the frontend can do bidirectional
     highlighting between the scatter plot and the tree.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.tree import DecisionTreeClassifier

from data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, ALL_FEATURES


def generate_neighborhood(x0_raw, feature_ranges, n_samples, sampling, rng):
    """x0_raw: dict of feature -> value (original, mixed-type). Returns a
    DataFrame of n_samples synthetic instances including x0 itself as row 0.
    """
    rows = [dict(x0_raw)]
    for _ in range(n_samples - 1):
        row = {}
        for feat in NUMERIC_FEATURES:
            info = feature_ranges[feat]
            base = x0_raw[feat]
            if sampling == "gaussian":
                sigma = max(info["std"] * 0.35, 1e-6)
                val = rng.normal(base, sigma)
            else:  # uniform, within a window around the instance
                span = (info["max"] - info["min"]) * 0.25
                val = rng.uniform(base - span, base + span)
            val = float(np.clip(val, info["min"], info["max"]))
            row[feat] = val
        for feat in CATEGORICAL_FEATURES:
            levels = feature_ranges[feat]["levels"]
            keep_prob = 0.65  # bias towards the instance's own value, LORE-style
            if rng.random() < keep_prob:
                row[feat] = x0_raw[feat]
            else:
                row[feat] = rng.choice(levels)
        rows.append(row)
    return pd.DataFrame(rows, columns=ALL_FEATURES)


def encode_like(df, feature_names):
    """One-hot encode a neighborhood df and align columns to the black-box
    model's training feature_names (fills missing dummy columns with 0)."""
    enc = pd.get_dummies(df, columns=CATEGORICAL_FEATURES)
    enc = enc.reindex(columns=feature_names, fill_value=0)
    return enc


def default_perplexity(n):
    return min(30, max(5, n // 4))


def project(X_encoded, method, perplexity=None):
    """Returns (coords, perplexity_used). perplexity_used is None for PCA."""
    X = X_encoded.values.astype(float)
    n = X.shape[0]
    if method == "tsne":
        if perplexity is None:
            perplexity = default_perplexity(n)
        # t-SNE requires perplexity < n_samples
        perplexity = float(max(2, min(perplexity, n - 1)))
        reducer = TSNE(n_components=2, perplexity=perplexity, random_state=42, init="pca")
        coords = reducer.fit_transform(X)
        return coords, perplexity
    if method == "umap":
        # imported lazily so the app still runs without umap-learn installed
        import umap
        n_neighbors = int(max(2, min(15, n - 1)))
        reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, min_dist=0.1, random_state=42)
        coords = reducer.fit_transform(X)
        return coords, None
    reducer = PCA(n_components=2, random_state=42)
    coords = reducer.fit_transform(X)
    return coords, None


def _split_feature(feat):
    """One-hot dummy columns are named "<categorical feature>_<level>".
    Returns (base_feature, level) or (feat, None) for numeric features."""
    base = next((c for c in CATEGORICAL_FEATURES if feat.startswith(c + "_")), None)
    if base is None:
        return feat, None
    return base, feat[len(base) + 1:]


def branch_condition(feat, thresh, goes_left, levels_map):
    """Readable condition for one branch of a split, as (operator_and_value, full_text).
    Dummies split at 0.5: the left branch means "not this level". For a
    two-level feature, "not yes" is written as the other level ("= no")."""
    base, level = _split_feature(feat)
    if level is None:
        short = f"≤ {thresh:.3g}" if goes_left else f"> {thresh:.3g}"
        return short, f"{feat} {'<=' if goes_left else '>'} {thresh:.3g}"
    if not goes_left:
        return f"= {level}", f"{base} = {level}"
    levels = levels_map.get(base, [])
    if len(levels) == 2 and level in levels:
        other = levels[0] if levels[1] == level else levels[1]
        return f"= {other}", f"{base} = {other}"
    return f"≠ {level}", f"{base} != {level}"


def _tree_to_json(tree, feature_names, sample_indices_per_node, class_names, levels_map=None):
    levels_map = levels_map or {}
    t = tree.tree_
    importances = tree.feature_importances_

    def node_depth_map():
        depth = {0: 0}
        for i in range(t.node_count):
            left, right = t.children_left[i], t.children_right[i]
            if left != -1:
                depth[left] = depth[i] + 1
            if right != -1:
                depth[right] = depth[i] + 1
        return depth

    depths = node_depth_map()

    def build(node_id):
        is_leaf = t.children_left[node_id] == -1
        n_node_samples = int(t.n_node_samples[node_id])
        value = t.value[node_id][0]
        pred_class = int(np.argmax(value))
        node = {
            "id": int(node_id),
            "depth": int(depths[node_id]),
            "is_leaf": bool(is_leaf),
            "n_samples": n_node_samples,
            "prediction": class_names[pred_class],
            # newer scikit-learn stores class fractions in tree_.value; convert to counts
            "class_counts": {
                class_names[i]: int(round(v * n_node_samples)) if value.sum() <= 1.0 + 1e-9 else int(v)
                for i, v in enumerate(value)
            },
            "sample_indices": sample_indices_per_node.get(node_id, []),
        }
        if is_leaf:
            node["children"] = []
        else:
            feat = feature_names[t.feature[node_id]]
            thresh = float(t.threshold[node_id])
            node["feature"] = feat
            node["threshold"] = thresh
            # Gini importance of the split feature in the surrogate (sums to 1)
            node["feature_importance"] = float(importances[t.feature[node_id]])
            # one-hot dummy columns are named "<categorical feature>_<level>"
            # and split at 0.5: left branch = not that level, right = that level
            base = next((c for c in CATEGORICAL_FEATURES if feat.startswith(c + "_")), None)
            if base is not None:
                node["split_kind"] = "categorical"
                node["base_feature"] = base
                node["category"] = feat[len(base) + 1:]
            else:
                node["split_kind"] = "numeric"
                node["base_feature"] = feat
            node["condition_left"] = f"{feat} <= {thresh:.3g}"
            node["condition_right"] = f"{feat} > {thresh:.3g}"
            # readable branch labels, e.g. "= yes" / "= no" or "≤ 1.29" / "> 1.29"
            node["edge_left"] = branch_condition(feat, thresh, True, levels_map)[0]
            node["edge_right"] = branch_condition(feat, thresh, False, levels_map)[0]
            node["children"] = [
                build(t.children_left[node_id]),
                build(t.children_right[node_id]),
            ]
        return node

    return build(0)


def extract_rule_for_instance(tree, feature_names, x_row_encoded, class_names, levels_map=None):
    levels_map = levels_map or {}
    t = tree.tree_
    node_id = 0
    conditions = []
    readable = []
    while t.children_left[node_id] != -1:
        feat_idx = t.feature[node_id]
        feat = feature_names[feat_idx]
        thresh = t.threshold[node_id]
        val = x_row_encoded[feat_idx]
        if val <= thresh:
            conditions.append(f"{feat} <= {thresh:.3g}")
            readable.append(branch_condition(feat, thresh, True, levels_map)[1])
            node_id = t.children_left[node_id]
        else:
            conditions.append(f"{feat} > {thresh:.3g}")
            readable.append(branch_condition(feat, thresh, False, levels_map)[1])
            node_id = t.children_right[node_id]
    pred_class = int(np.argmax(t.value[node_id][0]))
    return {
        "conditions": conditions,  # raw form, unchanged (used by the stability analysis)
        "conditions_readable": readable,
        "prediction": class_names[pred_class],
        "leaf_id": int(node_id),
    }


def default_seed(instance_row_index):
    return 1234 + int(instance_row_index)


def explain_instance(bundle, instance_row_index, n_samples, sampling, max_depth, projection,
                     seed=None, perplexity=None):
    """seed=None keeps the original deterministic per-instance seed
    (1234 + instance id), so earlier results are reproduced exactly.
    Passing an explicit seed draws a different neighborhood ("Regenerate")."""
    df = bundle.df
    feature_names = bundle.feature_names
    x0_raw = df.loc[instance_row_index, ALL_FEATURES].to_dict()

    if seed is None:
        seed = default_seed(instance_row_index)
    rng = np.random.default_rng(int(seed))
    neighborhood_df = generate_neighborhood(x0_raw, bundle.feature_ranges, n_samples, sampling, rng)
    X_neigh = encode_like(neighborhood_df, feature_names)

    bb_pred = bundle.model.predict(X_neigh)
    # probability of the "bad" class (column 1), used for confidence coloring
    bb_proba_bad = bundle.model.predict_proba(X_neigh)[:, 1]
    class_names = ["good", "bad"]

    surrogate = DecisionTreeClassifier(max_depth=max_depth, random_state=42, min_samples_leaf=max(2, n_samples // 50))
    surrogate.fit(X_neigh.values, bb_pred)
    surrogate_pred = surrogate.predict(X_neigh.values)
    fidelity = float(np.mean(surrogate_pred == bb_pred))

    coords, perplexity_used = project(X_neigh, projection, perplexity)

    decision_paths = surrogate.decision_path(X_neigh.values)
    leaf_ids = surrogate.apply(X_neigh.values)

    sample_indices_per_node = {}
    n_nodes = surrogate.tree_.node_count
    dp = decision_paths.toarray()
    for node_id in range(n_nodes):
        members = np.where(dp[:, node_id] == 1)[0].tolist()
        sample_indices_per_node[node_id] = members

    levels_map = {f: bundle.feature_ranges[f]["levels"] for f in CATEGORICAL_FEATURES}
    tree_json = _tree_to_json(surrogate, feature_names, sample_indices_per_node, class_names, levels_map)

    points = []
    for i in range(len(neighborhood_df)):
        path_nodes = np.where(dp[i, :] == 1)[0].tolist()
        points.append({
            "index": i,
            "x": float(coords[i, 0]),
            "y": float(coords[i, 1]),
            "is_target": i == 0,
            "blackbox_pred": class_names[bb_pred[i]],
            "blackbox_proba_bad": float(bb_proba_bad[i]),
            "blackbox_confidence": float(max(bb_proba_bad[i], 1 - bb_proba_bad[i])),
            "surrogate_pred": class_names[surrogate_pred[i]],
            "leaf_id": int(leaf_ids[i]),
            "path": path_nodes,
            "features": {
                feat: (float(neighborhood_df.iloc[i][feat]) if feat in NUMERIC_FEATURES else neighborhood_df.iloc[i][feat])
                for feat in ALL_FEATURES
            },
        })

    rule = extract_rule_for_instance(surrogate, feature_names, X_neigh.iloc[0].values, class_names, levels_map)

    return {
        "tree": tree_json,
        "points": points,
        "rule": rule,
        "fidelity": fidelity,
        "n_nodes": n_nodes,
        "seed": int(seed),
        "perplexity": perplexity_used,
        "feature_importances": {
            feature_names[j]: float(v)
            for j, v in enumerate(surrogate.feature_importances_) if v > 0
        },
        "target_blackbox_pred": class_names[bb_pred[0]],
        "target_raw_features": {
            feat: (float(x0_raw[feat]) if feat in NUMERIC_FEATURES else x0_raw[feat])
            for feat in ALL_FEATURES
        },
    }
