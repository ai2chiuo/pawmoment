# PawMoment — prototype

Entry for the Kaggle **PetFinder.my — AI Fur Good** hackathon (US$50,000, deadline 2027-02-28).

PawMoment turns everyday pet-lover moments into steady shelter funding:
owners post a daily pet photo, a browser-side model scores its appeal and
generates a share card; sponsors fund each verified moment into a shelter
pool, and every card carries a micro-donation entry for an adoptable animal.

This prototype is a single static page (`index.html`) with distilled model
weights (`model.json`, embedded in the page). Inference runs entirely in the
browser — zero inference cost, zero backend.

- Listing appeal model: gradient boosting AUC 0.709 (5-fold CV), distilled
  logistic regression AUC 0.654 running client-side.
- Photo appeal model: Ridge RMSE 20.25 vs 20.59 mean baseline (Pawpularity).

Training code: `train.py`. Data: PetFinder.my adoption dataset (2019) via
public mirrors; official competition starter to be swapped in.

Demo only — no real money moves. In production, donations would be held by
PetFinder.my or a qualified charity.
