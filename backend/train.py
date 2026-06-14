"""
train.py — Train RF, SVM, KNN classifiers on the medulloblastoma DNA methylation dataset.
Saves trained models, scaler, PCA, and pre-computed visualisation data to backend/models/.

Usage:
    python backend/train.py                          # uses ../data/dataset.csv by default
    python backend/train.py --csv path/to/data.csv  # custom path

Outputs (all in backend/models/):
    scaler.joblib         StandardScaler fitted on X_train
    pca.joblib            PCA (50 components) fitted on X_train_scaled
    rf_model.joblib       Best RandomForest from RandomizedSearchCV
    svm_model.joblib      Best SVM (RBF) from GridSearchCV
    knn_model.joblib      Best KNN from GridSearchCV
    feature_cols.json     Ordered list of CpG probe column names
    metrics.json          Per-model accuracy / F1 / classification report
    viz_data.json         PCA + t-SNE 2D coordinates for all samples (train+test)
"""

import argparse
import json
import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             confusion_matrix)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DEFAULT_CSV = ROOT / "data" / "dataset.csv"
MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

SEED = 42
np.random.seed(SEED)


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(DEFAULT_CSV), help="Path to preprocessed CSV")
    p.add_argument("--n-pca", type=int, default=50, help="PCA components (default 50)")
    p.add_argument("--rf-iter", type=int, default=20, help="RandomizedSearchCV iterations for RF")
    return p.parse_args()


# ── Load ──────────────────────────────────────────────────────────────────────
def load_data(csv_path: str):
    print(f"[1/7] Loading data from {csv_path} …")
    df = pd.read_csv(csv_path, index_col=0)

    label_col = "Group"
    df = df.dropna(subset=[label_col])

    feat_cols = [c for c in df.columns if c != label_col]
    X = df[feat_cols].astype("float32")
    y = df[label_col].astype(float).astype(int)

    # Median imputation
    X = X.fillna(X.median())

    print(f"    Samples: {X.shape[0]} | Features: {X.shape[1]} | Classes: {sorted(y.unique())}")
    return X, y, feat_cols


# ── Split + Scale + PCA ───────────────────────────────────────────────────────
def preprocess(X, y, n_pca: int):
    print("[2/7] Splitting 80/20, scaling, applying PCA …")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    print(f"    Train: {X_train_raw.shape} | Test: {X_test_raw.shape}")

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_raw)
    X_test_sc  = scaler.transform(X_test_raw)

    pca = PCA(n_components=n_pca, random_state=SEED)
    X_train = pca.fit_transform(X_train_sc)
    X_test  = pca.transform(X_test_sc)

    var = pca.explained_variance_ratio_.sum() * 100
    print(f"    PCA {n_pca} components explain {var:.1f}% variance")

    return (X_train_raw, X_test_raw,
            X_train_sc, X_test_sc,
            X_train, X_test,
            y_train, y_test,
            scaler, pca)


# ── Train models ──────────────────────────────────────────────────────────────
def train_rf(X_train, y_train, cv, n_iter: int):
    print("[3/7] Training Random Forest …")
    param_dist = {
        "n_estimators":       randint(100, 400),
        "max_depth":          [None, 10, 20, 30],
        "min_samples_split":  randint(2, 10),
        "min_samples_leaf":   randint(1, 5),
        "max_features":       ["sqrt", "log2"],
    }
    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        param_dist, n_iter=n_iter, scoring="f1_weighted",
        cv=cv, random_state=SEED, n_jobs=-1, verbose=0,
    )
    search.fit(X_train, y_train)
    print(f"    Best params: {search.best_params_}")
    print(f"    CV F1: {search.best_score_:.4f}")
    return search.best_estimator_, search.best_score_


def train_svm(X_train, y_train, cv):
    print("[4/7] Training SVM (RBF) …")
    param_grid = {
        "C":     [0.1, 1, 10, 100],
        "gamma": ["scale", "auto", 0.001, 0.01],
    }
    search = GridSearchCV(
        SVC(kernel="rbf", random_state=SEED, probability=True),
        param_grid, scoring="f1_weighted", cv=cv, n_jobs=-1, verbose=0,
    )
    search.fit(X_train, y_train)
    print(f"    Best params: {search.best_params_}")
    print(f"    CV F1: {search.best_score_:.4f}")
    return search.best_estimator_, search.best_score_


def train_knn(X_train, y_train, cv):
    print("[5/7] Training KNN …")
    param_grid = {
        "n_neighbors": [3, 5, 7, 11, 15],
        "weights":     ["uniform", "distance"],
    }
    search = GridSearchCV(
        KNeighborsClassifier(), param_grid,
        scoring="f1_weighted", cv=cv, n_jobs=-1, verbose=0,
    )
    search.fit(X_train, y_train)
    print(f"    Best params: {search.best_params_}")
    print(f"    CV F1: {search.best_score_:.4f}")
    return search.best_estimator_, search.best_score_


# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate(model, X_test, y_test, name: str, cv_f1: float):
    y_pred = model.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average="weighted")
    rep  = classification_report(
        y_test, y_pred,
        target_names=[f"Subtype {l}" for l in sorted(y_test.unique())],
        output_dict=True,
    )
    cm = confusion_matrix(y_test, y_pred).tolist()
    print(f"    {name}: Acc={acc:.4f}  F1={f1:.4f}")
    return {
        "name": name,
        "cv_f1": round(cv_f1, 4),
        "test_accuracy": round(acc, 4),
        "test_f1_weighted": round(f1, 4),
        "classification_report": rep,
        "confusion_matrix": cm,
    }


# ── Visualisation data ────────────────────────────────────────────────────────
def make_viz(X_scaled, y_all, pca):
    print("[6/7] Computing t-SNE for visualisation …")
    X_pca2 = pca.transform(X_scaled)[:, :2]                     # first 2 PCs
    X_pca50 = pca.transform(X_scaled)

    tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, n_jobs=-1)
    X_tsne = tsne.fit_transform(X_pca50)

    records = []
    for i, label in enumerate(y_all):
        records.append({
            "id": i,
            "label": int(label),
            "pc1": round(float(X_pca2[i, 0]), 4),
            "pc2": round(float(X_pca2[i, 1]), 4),
            "tsne1": round(float(X_tsne[i, 0]), 4),
            "tsne2": round(float(X_tsne[i, 1]), 4),
        })
    return records


# ── Save ──────────────────────────────────────────────────────────────────────
def save_all(scaler, pca, rf, svm, knn, feat_cols, metrics, viz):
    print("[7/7] Saving models and data …")
    joblib.dump(scaler,  MODEL_DIR / "scaler.joblib")
    joblib.dump(pca,     MODEL_DIR / "pca.joblib")
    joblib.dump(rf,      MODEL_DIR / "rf_model.joblib")
    joblib.dump(svm,     MODEL_DIR / "svm_model.joblib")
    joblib.dump(knn,     MODEL_DIR / "knn_model.joblib")

    (MODEL_DIR / "feature_cols.json").write_text(json.dumps(feat_cols))
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (MODEL_DIR / "viz_data.json").write_text(json.dumps(viz))
    print(f"    All saved to {MODEL_DIR}/")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    X, y, feat_cols = load_data(args.csv)

    (X_train_raw, X_test_raw,
     X_train_sc,  X_test_sc,
     X_train,     X_test,
     y_train,     y_test,
     scaler, pca) = preprocess(X, y, args.n_pca)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rf,  rf_cv  = train_rf(X_train, y_train, cv, args.rf_iter)
    svm, svm_cv = train_svm(X_train, y_train, cv)
    knn, knn_cv = train_knn(X_train, y_train, cv)

    metrics = [
        evaluate(rf,  X_test, y_test, "Random Forest", rf_cv),
        evaluate(svm, X_test, y_test, "SVM (RBF)",     svm_cv),
        evaluate(knn, X_test, y_test, "KNN",           knn_cv),
    ]

    # viz on all samples (scale full dataset, then PCA)
    X_all_sc = scaler.transform(X.fillna(X.median()))
    viz = make_viz(X_all_sc, y.values, pca)

    save_all(scaler, pca, rf, svm, knn, list(feat_cols), metrics, viz)

    print("\n✅  Training complete!")
    for m in metrics:
        print(f"   {m['name']:15s}  acc={m['test_accuracy']:.4f}  f1={m['test_f1_weighted']:.4f}")


if __name__ == "__main__":
    main()
