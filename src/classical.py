"""Classical pipeline: {pixels+PCA, HOG, LBP, HOG+LBP} x {LR, SVM, RF, XGBoost}.

Hyper-parameters are chosen by 5-fold stratified cross-validation (ROC-AUC) on the
training split only; the validation split is used for threshold selection and the
test split is touched once, for reporting.

Usage:  python -m src.classical
"""
from __future__ import annotations

import os
import time
import warnings

# scikit-learn >= 1.10 renames LogisticRegression's C to alpha = 1/C (identical results); silence
# the deprecation notice here and in the joblib workers that inherit the environment.
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

import numpy as np  # noqa: E402
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .common import RESULTS, binary_metrics, save_predictions
from .features import FEATURE_SETS, get_features

SEED = 0


def make_models(pos_weight: float):
    """Return {name: (estimator, param_grid)}; grids are deliberately small."""
    return {
        "LR": (
            LogisticRegression(class_weight="balanced", max_iter=5000),
            {"clf__C": [0.01, 0.1, 1.0]},
        ),
        "SVM": (
            SVC(kernel="rbf", class_weight="balanced", gamma="scale"),
            {"clf__C": [1.0, 10.0]},
        ),
        "RF": (
            RandomForestClassifier(n_estimators=500, max_features="sqrt", class_weight="balanced_subsample",
                                   random_state=SEED, n_jobs=1),
            {"clf__max_depth": [None, 20], "clf__min_samples_leaf": [1, 3]},
        ),
        "XGB": (
            XGBClassifier(n_estimators=400, learning_rate=0.1, subsample=0.8, colsample_bytree=0.5,
                          scale_pos_weight=pos_weight, tree_method="hist", eval_metric="logloss",
                          random_state=SEED, n_jobs=1),
            {"clf__max_depth": [3, 6]},
        ),
    }


def build_pipeline(feat: str, clf):
    steps = [("scale", StandardScaler())]
    if feat == "pixels":
        steps.append(("pca", PCA(n_components=100, random_state=SEED)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def predict_proba(model, X):
    return model.predict_proba(X)[:, 1]


def main():
    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for feat in FEATURE_SETS:
        Xtr, ytr = get_features(feat, "train")
        Xva, yva = get_features(feat, "val")
        Xte, yte = get_features(feat, "test")
        pos_weight = (ytr == 0).sum() / (ytr == 1).sum()
        print(f"\n== {feat}: X_train {Xtr.shape}")
        for clf_name, (clf, grid) in make_models(pos_weight).items():
            t0 = time.time()
            gs = GridSearchCV(build_pipeline(feat, clf), grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=False)
            gs.fit(Xtr, ytr)
            best = clone(build_pipeline(feat, clf)).set_params(**gs.best_params_)
            if clf_name == "SVM":  # Platt-scaled probabilities only for the final refit
                best.set_params(clf__probability=True, clf__random_state=SEED)
            best.fit(Xtr, ytr)
            p_va, p_te = predict_proba(best, Xva), predict_proba(best, Xte)
            name = f"{clf_name}_{feat}"
            save_predictions(name, "classical", yva, p_va, yte, p_te, classifier=clf_name, features=feat,
                             best_params=gs.best_params_, n_features=Xtr.shape[1])
            i = gs.best_index_
            va, te = binary_metrics(yva, p_va), binary_metrics(yte, p_te)
            rows.append({
                "model": name, "classifier": clf_name, "features": feat, "n_features": Xtr.shape[1],
                "best_params": str(gs.best_params_),
                "cv_auc": gs.cv_results_["mean_test_score"][i], "cv_auc_std": gs.cv_results_["std_test_score"][i],
                "val_auc": va["auc"], "test_auc": te["auc"], "test_acc@0.5": te["acc"],
                "fit_s": time.time() - t0,
            })
            print(f"  {clf_name:4s} cv_auc={rows[-1]['cv_auc']:.4f} val_auc={va['auc']:.4f} "
                  f"test_auc={te['auc']:.4f} ({rows[-1]['fit_s']:.0f}s) {gs.best_params_}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "classical_cv.csv", index=False)
    print(df.sort_values("cv_auc", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
