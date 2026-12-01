import os

from flask import Flask, jsonify, request, send_from_directory

from data import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_bundle
from explainer import explain_instance

MAX_TREE_DEPTH = 8  # matches the UI slider (1 to 8)
DEFAULT_TREE_DEPTH = 5

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")

BUNDLE = build_bundle()


@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/api/meta")
def meta():
    return jsonify({
        "n_instances": len(BUNDLE.df),
        "n_features": len(ALL_FEATURES),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "blackbox_accuracy": BUNDLE.accuracy,
        "test_size": len(BUNDLE.X_test_idx),
        "class_names": ["good", "bad"],
        "max_tree_depth": MAX_TREE_DEPTH,
        "default_tree_depth": DEFAULT_TREE_DEPTH,
    })


@app.get("/api/instances")
def instances():
    """Return the test-set instances so the user can pick a target to explain."""
    idx = BUNDLE.X_test_idx
    df = BUNDLE.df
    preds = BUNDLE.model.predict(BUNDLE.X.iloc[idx])
    class_names = ["good", "bad"]
    out = []
    for row_pos, i in enumerate(idx):
        out.append({
            "id": int(i),
            "actual": "bad" if df.loc[i, "risk"] == "bad" else "good",
            "predicted": class_names[preds[row_pos]],
            "summary": {
                "checking_status": df.loc[i, "checking_status"],
                "duration_months": int(df.loc[i, "duration_months"]),
                "credit_amount": int(df.loc[i, "credit_amount"]),
                "purpose": df.loc[i, "purpose"],
                "age": int(df.loc[i, "age"]),
            },
        })
    return jsonify(out)


@app.get("/api/instance/<int:instance_id>")
def instance_detail(instance_id):
    if instance_id not in BUNDLE.df.index:
        return jsonify({"error": "not found"}), 404
    row = BUNDLE.df.loc[instance_id, ALL_FEATURES].to_dict()
    row = {k: (float(v) if k in NUMERIC_FEATURES else v) for k, v in row.items()}
    return jsonify(row)


@app.post("/api/explain")
def explain():
    body = request.get_json(force=True) or {}
    instance_id = int(body.get("instance_id"))
    n_samples = int(body.get("n_samples", 300))
    sampling = body.get("sampling", "gaussian")
    max_depth = int(body.get("max_depth", DEFAULT_TREE_DEPTH))
    projection = body.get("projection", "pca")
    seed = body.get("seed")  # None -> deterministic per-instance default
    seed = None if seed in (None, "") else int(seed)
    perplexity = body.get("perplexity")
    perplexity = None if perplexity in (None, "") else float(perplexity)
    if perplexity is not None:
        perplexity = max(5.0, min(perplexity, 50.0))

    n_samples = max(30, min(n_samples, 2000))
    max_depth = max(1, min(max_depth, MAX_TREE_DEPTH))
    if sampling not in ("gaussian", "uniform"):
        sampling = "gaussian"
    if projection not in ("pca", "tsne", "umap"):
        projection = "pca"

    if instance_id not in BUNDLE.df.index:
        return jsonify({"error": "unknown instance_id"}), 400

    result = explain_instance(
        BUNDLE, instance_id, n_samples=n_samples, sampling=sampling,
        max_depth=max_depth, projection=projection,
        seed=seed, perplexity=perplexity if projection == "tsne" else None,
    )
    result["params"] = {
        "instance_id": instance_id,
        "n_samples": n_samples,
        "sampling": sampling,
        "max_depth": max_depth,
        "projection": projection,
        "seed": result["seed"],
        "perplexity": result["perplexity"],
    }
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
