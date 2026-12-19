#!/usr/bin/env python3
"""PawMoment prototype models.

A) Photo appeal regressor  -> Pawpularity (0-100) from photo attributes.
B) Listing appeal classifier -> P(adopted within 30 days) from listing fields.
Both distilled to linear/logistic weights exported as JSON for client-side
inference in the static demo (zero server inference cost).
Data: public mirrors of PetFinder.my starter datasets (official competition
files require accepting competition rules first).
"""
import json, re
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold, KFold
from sklearn.metrics import mean_squared_error, roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(42)
out = {}

# ---------- A) Pawpularity photo appeal ----------
paw = pd.read_csv("data/pawpularity/mergedtrain.csv")
photo_cols = ["Subject Focus","Eyes","Face","Near","Action","Accessory","Group",
              "Collage","Human","Occlusion","Info","Blur","is_cat"]
X = paw[photo_cols].astype(float).values
y = paw["Pawpularity"].astype(float).values
kf = KFold(5, shuffle=True, random_state=42)
base_rmse = float(np.sqrt(mean_squared_error(y, np.full_like(y, y.mean()))))
gbm_pred = cross_val_predict(HistGradientBoostingRegressor(random_state=42), X, y, cv=kf)
ridge_pred = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=10.0)), X, y, cv=kf)
out["pawpularity"] = {
    "n": int(len(y)), "baseline_rmse": round(base_rmse, 3),
    "gbm_cv_rmse": round(float(np.sqrt(mean_squared_error(y, gbm_pred))), 3),
    "ridge_cv_rmse": round(float(np.sqrt(mean_squared_error(y, ridge_pred))), 3),
    "features": photo_cols,
}
# fit ridge on all data, export raw-space weights
scaler = StandardScaler().fit(X)
ridge = Ridge(alpha=10.0).fit(scaler.transform(X), y)
w = ridge.coef_ / scaler.scale_
b = float(ridge.intercept_ - np.sum(ridge.coef_ * scaler.mean_ / scaler.scale_))
out["pawpularity"]["weights"] = {c: round(float(v), 4) for c, v in zip(photo_cols, w)}
out["pawpularity"]["bias"] = round(b, 4)

# ---------- B) Listing appeal: adopted within 30 days ----------
df = pd.read_csv("data/petfinder-adoption-tabular-only-tables/train.csv")
df["desc_len"] = df["Description"].fillna("").str.len()
df["desc_words"] = df["Description"].fillna("").str.split().str.len().fillna(0)
df["has_name"] = (~df["Name"].fillna("").isin(["", "No Name Yet"])).astype(int)
df["is_dog"] = (df["Type"] == 1).astype(int)
df["purebred"] = ((df["Breed2"] == 0) & (df["Breed1"] != 307)).astype(int)
df["fee_free"] = (df["Fee"] == 0).astype(int)
df["log_fee"] = np.log1p(df["Fee"].clip(lower=0))
df["age_young"] = (df["Age"] <= 3).astype(int)
df["age_senior"] = (df["Age"] >= 60).astype(int)
df["vaccinated"] = (df["Vaccinated"] == 1).astype(int)
df["sterilized"] = (df["Sterilized"] == 1).astype(int)
df["healthy"] = (df["Health"] == 1).astype(int)
feat_b = ["is_dog","Age","age_young","age_senior","Gender","MaturitySize","FurLength",
          "vaccinated","sterilized","healthy","Quantity","log_fee","fee_free",
          "PhotoAmt","VideoAmt","desc_len","desc_words","has_name","purebred"]
Xb = df[feat_b].fillna(0).astype(float).values
yb = (df["AdoptionSpeed"] <= 2).astype(int).values  # 0:same day 1:<=7d 2:<=30d
skf = StratifiedKFold(5, shuffle=True, random_state=42)
gbm_p = cross_val_predict(HistGradientBoostingClassifier(random_state=42), Xb, yb, cv=skf, method="predict_proba")[:, 1]
log_p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5)), Xb, yb, cv=skf, method="predict_proba")[:, 1]
out["listing_appeal"] = {
    "n": int(len(yb)), "positive_rate": round(float(yb.mean()), 4),
    "gbm_cv_auc": round(float(roc_auc_score(yb, gbm_p)), 4),
    "logreg_cv_auc": round(float(roc_auc_score(yb, log_p)), 4),
    "logreg_cv_logloss": round(float(log_loss(yb, log_p)), 4),
    "features": feat_b,
}
scaler_b = StandardScaler().fit(Xb)
logreg = LogisticRegression(max_iter=1000, C=0.5).fit(scaler_b.transform(Xb), yb)
wb = logreg.coef_[0] / scaler_b.scale_
bb = float(logreg.intercept_[0] - np.sum(logreg.coef_[0] * scaler_b.mean_ / scaler_b.scale_))
out["listing_appeal"]["weights"] = {c: round(float(v), 5) for c, v in zip(feat_b, wb)}
out["listing_appeal"]["bias"] = round(bb, 5)

# feature direction sanity (top drivers)
out["pawpularity"]["top_drivers"] = sorted(out["pawpularity"]["weights"].items(), key=lambda kv: -abs(kv[1]))[:6]
out["listing_appeal"]["top_drivers"] = sorted(out["listing_appeal"]["weights"].items(), key=lambda kv: -abs(kv[1]))[:8]

json.dump(out, open("prototype/model.json", "w"), indent=2)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("weights",)} for k, v in out.items()}, indent=2))
