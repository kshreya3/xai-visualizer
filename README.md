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

## Using a real dataset

By default a synthetic German-Credit-like dataset (1000 instances, 20
features, matching the UCI Statlog schema) is generated so the app runs
fully offline. To use the real
[UCI German Credit dataset](https://archive.ics.uci.edu/ml/datasets/Statlog+(German+Credit+Data)),
drop a CSV with the same 20 feature columns plus a `risk` column
(`good`/`bad`) at `backend/data/german_credit.csv` and delete
`backend/cache/bundle.pkl` before restarting.
