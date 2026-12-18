# XAI Explorer

Interactive visualization framework for local, rule-based Explainable AI —
implements the system described in *"Interactive Visualization for
Explainable AI: Bridging Human Understanding and Machine Learning Decisions
Through Visual Interfaces."*

A **Scatter Projection View** (2D PCA/t-SNE projection of a LOREsa-style
sampled neighborhood) and a **Decision Tree View** (the surrogate tree
extracted from that neighborhood) are bidirectionally linked: selecting
points highlights their decision path in the tree, and clicking a tree node
highlights the instances it covers.

## Stack

- **Backend**: Python / Flask — trains a Random Forest black-box model on a
  German-Credit-style dataset, then for a chosen target instance generates a
  synthetic neighborhood (Gaussian or uniform sampling), labels it with the
  black-box, and fits a shallow `DecisionTreeClassifier` surrogate (the
  LOREsa-style local explanation).
- **Frontend**: vanilla JS + [D3.js](https://d3js.org) — scatter plot with
  brush/zoom, decision tree with vertical/radial/horizontal layouts,
  parameter controls, and an explanation history panel.

## Run it

```bash
cd backend
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5000

## Project layout

```
backend/
  app.py          Flask routes (/api/meta, /api/instances, /api/explain)
  data.py         dataset loading + black-box (Random Forest) training
  fetch_real_data.py  downloads the real UCI German Credit dataset
  explainer.py    LOREsa-style neighborhood sampling, surrogate tree, projection
  data/           german_credit.csv is generated here on first run
  cache/          trained-model cache (delete to force retraining)
frontend/
  index.html
  css/style.css
  js/api.js       fetch wrappers
  js/scatter.js   Scatter Projection View (D3)
  js/tree.js      Decision Tree View, 3 layouts (D3)
  js/main.js      wiring, bidirectional linking, history panel
```

## Dataset

The accompanying paper reports results on the real
[UCI German Credit dataset](https://archive.ics.uci.edu/ml/datasets/Statlog+(German+Credit+Data)).
To use it, run the fetch helper once (needs internet access), delete the
cached model if there is one, and start the app:

```bash
cd backend
python fetch_real_data.py     # downloads and decodes the dataset to data/german_credit.csv
rm -f cache/bundle.pkl        # forces retraining on the real data
python app.py
```

With the bundled settings (Random Forest, 200 trees, max depth 8, seed 42,
stratified 70/30 split), test accuracy on the real data is **75.0%**.

Without this step, the app falls back to a synthetic dataset with the same
schema (1000 instances, 20 features) so it can run fully offline. Accuracy
and explanations on the synthetic data differ from those in the paper.
