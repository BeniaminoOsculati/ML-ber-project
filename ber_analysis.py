"""
CT5228 Principles of Machine Learning - Assignment 3
Irish Building Energy Rating (BER): exploration, classification and clustering.

Author : Beniamino Osculati (26104723)
Usage  : python ber_analysis.py            (expects data/BER_Train.csv and data/BER_Test.csv)
Outputs: figures/*.pdf  (plots used in the report)
         results/*.csv, results/results.json  (every number quoted in the report)

Protocol (best practice required by the brief)
  1. BER_Train is split once into TRAIN (80%) and VALIDATION (20%), stratified by EnergyRating.
  2. Hyper-parameters of every model are tuned with 5-fold stratified cross-validation on TRAIN only.
  3. The tuned models are compared on VALIDATION; the best one is selected there.
  4. The selected model is refitted on TRAIN+VALIDATION and evaluated on BER_Test exactly once.
  5. Clustering is fitted on BER_Train without EnergyRating (and without label-like features)
     and then applied unchanged to BER_Test (optional sub-task).
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from scipy.spatial.distance import cdist
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix, f1_score,
                             silhouette_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
ROOT = Path(__file__).resolve().parent
DATA, FIG, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "legend.fontsize": 7, "figure.dpi": 150, "savefig.bbox": "tight"})

# SEAI BER scale: 15 ordered bands defined on primary energy (kWh/m2/yr).
BANDS = ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3", "D1", "D2", "E1", "E2", "F", "G"]
UPPER = np.array([25, 50, 75, 100, 125, 150, 175, 200, 225, 260, 300, 340, 380, 450])  # band upper limits
MIDPOINT = np.array([12.5, 37.5, 62.5, 87.5, 112.5, 137.5, 162.5, 187.5, 212.5,
                     242.5, 280, 320, 360, 415, 520])  # representative value per band (G is open-ended)
TARGET = "EnergyRating"
RESULTS = {}


def save_json():
    with open(RES / "results.json", "w") as f:
        json.dump(RESULTS, f, indent=2, default=float)


# =====================================================================================
# 0. Loading and cleaning
# =====================================================================================
def load(path):
    df = pd.read_csv(path)
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("object").where(df[c].isna(), df[c].astype(str).str.strip())
    return df


def add_features(df):
    """Domain features derived from the building physics behind the BER calculation (DEAP)."""
    df = df.copy()
    area = df["GroundFloorArea(sq m)"]
    # Fabric heat loss: sum of U-value x area over the envelope (W/K), and per m2 of floor
    df["FabricHeatLoss"] = (df.UValueWall * df.WallArea + df.UValueRoof * df.RoofArea
                            + df.UValueFloor * df.FloorArea + df.UValueWindow * df.WindowArea
                            + df.UvalueDoor * df.DoorArea)
    df["FabricHeatLossPerM2"] = df.FabricHeatLoss / area
    df["VolumePerM2"] = df.Volume / area
    df["GlazingPercent"] = df.GlazingPercent.clip(upper=1.0)        # 83 rows > 100% are entry errors
    # Region: Dublin postal districts and cities collapsed into their county
    r = df.CountyName.str.replace(r"^Dublin \d+\w*$", "Co. Dublin", regex=True)
    df["Region"] = r.str.replace(r"^(\w+) City$", r"Co. \1", regex=True)
    df["HeatPump"] = (df.HSMainSystemEfficiency > 100).astype(int)  # efficiency >100% = heat pump
    return df


# =====================================================================================
# 1. Data exploration
# =====================================================================================
def explore(train, test):
    print("== 1. Data exploration")
    n, p = train.shape
    num_cols = [c for c in train.columns if pd.api.types.is_numeric_dtype(train[c])]
    cat_cols = [c for c in train.columns if c not in num_cols and c != TARGET]
    counts = train[TARGET].value_counts().reindex(BANDS)
    test_counts = test[TARGET].value_counts().reindex(BANDS)
    miss = train.isna().sum()
    miss = miss[miss > 0]
    # Missing values come in blocks: list each block once
    blocks = (miss.reset_index().groupby(0)["index"].apply(list).sort_index(ascending=False))
    dup = int(train.duplicated().sum())
    overlap = len(train.merge(test, how="inner"))
    RESULTS["exploration"] = {
        "n_train": n, "n_test": len(test), "n_columns": p, "n_numeric": len(num_cols),
        "n_categorical": len(cat_cols), "class_counts_train": counts.to_dict(),
        "class_counts_test": test_counts.to_dict(),
        "imbalance_ratio": float(counts.max() / counts.min()),
        "missing_blocks": {int(k): v for k, v in blocks.items()},
        "rows_with_missing": int(train.isna().any(axis=1).sum()),
        "duplicates": dup, "train_test_overlap": overlap,
        "glazing_gt_1": int((train.GlazingPercent > 1).sum()),
        "negative_co2": int((train.CO2Rating < 0).sum()),
        "heat_pumps": int((train.HSMainSystemEfficiency > 100).sum()),
        "year_min": int(train.Year_of_Construction.min()), "year_median": float(train.Year_of_Construction.median()),
        "fuel_counts": train.MainSpaceHeatingFuel.value_counts().head(5).to_dict(),
        "dwelling_counts": train.DwellingTypeDescr.value_counts().head(5).to_dict(),
    }

    # Key numeric features: summary table by efficiency group
    grp = pd.cut(train[TARGET].map({b: i for i, b in enumerate(BANDS)}), [-1, 2, 5, 8, 10, 14],
                 labels=["A", "B", "C", "D", "E-G"])
    key = ["Year_of_Construction", "GroundFloorArea(sq m)", "UValueWall", "UValueWindow",
           "HSMainSystemEfficiency", "CO2Rating"]
    tab = train[key].groupby(grp, observed=True).median().round(2)
    tab.to_csv(RES / "table_key_features_by_group.csv")
    RESULTS["exploration"]["median_by_group"] = tab.to_dict()
    corr = (train[num_cols].corrwith(train[TARGET].map({b: i for i, b in enumerate(BANDS)}),
                                     method="spearman").dropna().sort_values(key=abs, ascending=False))
    RESULTS["exploration"]["top_spearman"] = corr.head(8).round(3).to_dict()

    # Figure 1: class distribution | CO2 by band | year by band | missingness
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.1), gridspec_kw={"width_ratios": [1.2, 1.2, 1.2, 1]})
    x = np.arange(len(BANDS))
    ax[0].bar(x - 0.2, counts / counts.sum() * 100, 0.4, label="train", color="#2f6db5")
    ax[0].bar(x + 0.2, test_counts / test_counts.sum() * 100, 0.4, label="test", color="#f0a030")
    ax[0].set_xticks(x, BANDS, rotation=90)
    ax[0].set_ylabel("% of homes")
    ax[0].set_title("(a) BER class distribution")
    ax[0].set_ylim(0, 13)
    ax[0].legend(frameon=False, ncol=2, loc="upper left", handlelength=1, fontsize=6, columnspacing=0.8)
    palette = sns.color_palette("RdYlGn_r", len(BANDS))
    sns.boxplot(data=train, x=TARGET, y="CO2Rating", order=BANDS, palette=palette, ax=ax[1],
                fliersize=0.5, linewidth=0.5)
    ax[1].set_ylim(-5, 150)
    ax[1].set_title("(b) CO2Rating by band")
    ax[1].tick_params(axis="x", rotation=90)
    sns.boxplot(data=train, x=TARGET, y="Year_of_Construction", order=BANDS, palette=palette, ax=ax[2],
                fliersize=0.5, linewidth=0.5)
    ax[2].set_ylim(1880, 2025)
    ax[2].set_title("(c) Year built by band")
    ax[2].set_ylabel("Year")
    ax[2].tick_params(axis="x", rotation=90)
    block_name = {"StorageLosses": "Water storage", "MainSpaceHeatingFuel": "Heating fuels",
                  "NoOfFluelessGasFires": "Flueless fires", "NoOfChimneys": "Ventilation"}
    mb = [(f"{block_name.get(v[0], v[0])} ({len(v)})", k) for k, v in blocks.items()]
    vals = [m[1] / n * 100 for m in mb]
    ax[3].barh(range(len(mb)), vals, color="#888", height=0.35)
    for i, (lab, v) in enumerate(zip([m[0] for m in mb], vals)):
        ax[3].text(1, i - 0.25, lab, va="bottom", fontsize=6)          # block name above the bar
        ax[3].text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=6)   # value at the end of the bar
    ax[3].set_xlim(0, 60)
    ax[3].set_ylim(len(mb) - 0.5, -0.9)
    ax[3].set_yticks([])
    ax[3].set_xlabel("% rows missing")
    ax[3].set_title("(d) Missing-value blocks")
    for a in ax[:3]:  # every band labelled, rotated so the 15 labels do not overlap
        a.set_xticks(range(len(BANDS)))
        a.set_xticklabels(BANDS, rotation=90, fontsize=6)
        a.set_xlabel("BER band")
    plt.tight_layout(w_pad=0.3)
    fig.savefig(FIG / "exploration.pdf")
    plt.close(fig)


# =====================================================================================
# 2. Classification
# =====================================================================================
class EnergyBandRegressor(BaseEstimator, ClassifierMixin):
    """Gradient-boosting regression + thresholds ("regress-then-threshold").

    The 15 BER bands are intervals of one continuous quantity (primary energy, kWh/m2/yr).
    The model therefore (1) maps each band to its mid-point energy, (2) learns log(energy)
    with a gradient-boosting regressor and (3) converts the prediction back to a band with the
    official SEAI band limits used as thresholds.  Optionally a domain feature is added inside
    fit(): CO2Rating divided by the typical CO2-per-kWh ratio of the home's main heating fuel,
    learned from the training data only (no leakage)."""

    def __init__(self, max_iter=1500, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=20,
                 use_physics=True, random_state=SEED):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.use_physics = use_physics
        self.random_state = random_state

    def _add_estimate(self, X):
        X = X.copy()
        if self.use_physics:
            fuel = X.MainSpaceHeatingFuel.astype(object).fillna("Missing")
            ratio = fuel.map(self.ratio_).fillna(self.global_ratio_).astype(float)
            X["EstPrimaryEnergy"] = X.CO2Rating / ratio
        return X

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.arange(len(BANDS))
        if self.use_physics:
            fuel = X.MainSpaceHeatingFuel.astype(object).fillna("Missing")
            r = X.CO2Rating / MIDPOINT[y]
            stats = r.groupby(fuel).agg(["median", "size"])
            self.global_ratio_ = float(r.median())
            self.ratio_ = stats.loc[stats["size"] >= 10, "median"].to_dict()  # rare fuels -> global ratio
        Xf = self._add_estimate(X)
        num = [c for c in Xf.columns if pd.api.types.is_numeric_dtype(Xf[c])]
        cat = [c for c in Xf.columns if c not in num]
        self.model_ = Pipeline([
            ("pre", make_onehot_pre(num, cat, scale=False)),
            ("reg", HistGradientBoostingRegressor(max_iter=self.max_iter, learning_rate=self.learning_rate,
                                                  max_leaf_nodes=self.max_leaf_nodes,
                                                  min_samples_leaf=self.min_samples_leaf,
                                                  early_stopping=False, random_state=self.random_state))])
        self.model_.fit(Xf, np.log(MIDPOINT[y]))
        return self

    def predict_energy(self, X):
        return np.exp(self.model_.predict(self._add_estimate(X)))

    def predict(self, X):
        return np.searchsorted(UPPER, self.predict_energy(X), side="left")


def make_onehot_pre(num_cols, cat_cols, scale):
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                   min_frequency=10, sparse_output=False))]), cat_cols),
    ])


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "within_one": float(np.mean(np.abs(y_true - y_pred) <= 1)),
        # average misclassification cost with cost matrix C[i, j] = |i - j| (bands apart)
        "avg_cost": float(np.mean(np.abs(y_true - y_pred))),
    }


def classify(train, test):
    print("== 2. Classification")
    y_all = train[TARGET].map({b: i for i, b in enumerate(BANDS)}).values
    X_all = train.drop(columns=[TARGET, "CountyName"])
    X_test = test.drop(columns=[TARGET, "CountyName"])
    y_test = test[TARGET].map({b: i for i, b in enumerate(BANDS)}).values

    # 2.1 Hold-out validation set carved from BER_Train (test set untouched)
    X_tr, X_val, y_tr, y_val = train_test_split(X_all, y_all, test_size=0.2, stratify=y_all,
                                                random_state=SEED)
    # Exact duplicates are removed from the training part only (5 rows)
    keep = ~X_tr.assign(_y=y_tr).duplicated().values
    X_tr, y_tr = X_tr[keep], y_tr[keep]
    RESULTS["split"] = {"train": len(X_tr), "validation": len(X_val), "test": len(X_test),
                        "dropped_duplicates": int((~keep).sum())}

    num_cols = [c for c in X_all.columns if pd.api.types.is_numeric_dtype(X_all[c])]
    cat_cols = [c for c in X_all.columns if c not in num_cols]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def onehot(model, scale):
        return Pipeline([("pre", make_onehot_pre(num_cols, cat_cols, scale=scale)), ("clf", model)])

    candidates = {
        "Decision Tree": (
            onehot(DecisionTreeClassifier(random_state=SEED), scale=False),
            {"clf__max_depth": [6, 8, 12, None], "clf__min_samples_leaf": [1, 5]}),
        "Naive Bayes (Gaussian)": (
            onehot(GaussianNB(), scale=True),
            {"clf__var_smoothing": [1e-9, 1e-3]}),
        "k-NN": (
            onehot(KNeighborsClassifier(weights="distance"), scale=True),
            {"clf__n_neighbors": [5, 15, 30]}),
        "Logistic Regression": (
            onehot(LogisticRegression(max_iter=3000), scale=True),
            {"clf__C": [0.3, 3.0, 30.0]}),
        "Random Forest": (
            onehot(RandomForestClassifier(n_estimators=500, n_jobs=2, random_state=SEED), scale=False),
            {"clf__max_features": ["sqrt", 0.3], "clf__min_samples_leaf": [1, 2]}),
        "Gradient Boosting classifier": (
            onehot(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, early_stopping=False,
                                                  random_state=SEED), scale=False),
            {"clf__max_leaf_nodes": [15, 31]}),
        "Gradient Boosting regression + thresholds": (
            Pipeline([("clf", EnergyBandRegressor())]),
            {"clf__max_leaf_nodes": [15, 31], "clf__min_samples_leaf": [10, 20],
             "clf__use_physics": [False, True]}),
    }

    rows, fitted = [], {}
    for name, (pipe, grid) in candidates.items():
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, scoring="accuracy", cv=cv, n_jobs=1, refit=True)
        gs.fit(X_tr, y_tr)
        best = gs.best_estimator_
        val_pred = best.predict(X_val)
        i = gs.best_index_
        row = {"model": name, "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
               "cv_acc_mean": gs.cv_results_["mean_test_score"][i], "cv_acc_std": gs.cv_results_["std_test_score"][i],
               **{f"val_{k}": v for k, v in metrics(y_val, val_pred).items()},
               "fit_seconds": time.time() - t0}
        rows.append(row)
        fitted[name] = best
        print(f"   {name:42s} CV acc {row['cv_acc_mean']:.3f}+-{row['cv_acc_std']:.3f} | "
              f"val acc {row['val_accuracy']:.3f} F1 {row['val_macro_f1']:.3f} ({row['fit_seconds']:.0f}s)")

    best_name = max(rows, key=lambda r: r["val_accuracy"])["model"]
    gbr = fitted["Gradient Boosting regression + thresholds"]
    # Ablation on validation: the regression model without the assessment outputs. This is the realistic
    # scenario for a home with no certificate (CO2Rating / MPCDERValue are produced by the BER software).
    for key, drop in [("ablation_no_co2_val", ["CO2Rating"]),
                      ("ablation_no_co2_mpcder_val", ["CO2Rating", "MPCDERValue"])]:
        abl = clone(gbr).set_params(clf__use_physics=False).fit(X_tr.drop(columns=drop), y_tr)
        RESULTS[key] = metrics(y_val, abl.predict(X_val.drop(columns=drop)))
    # Ablation: the regression model with the other setting of the EstPrimaryEnergy feature
    flip = not gbr.named_steps["clf"].use_physics
    alt = clone(gbr).set_params(clf__use_physics=flip).fit(X_tr, y_tr)
    RESULTS["ablation_physics_flipped_val"] = {"use_physics": flip, **metrics(y_val, alt.predict(X_val))}
    tbl = pd.DataFrame(rows)
    tbl.to_csv(RES / "model_comparison.csv", index=False)
    RESULTS["model_comparison"] = rows
    RESULTS["selected_model"] = best_name
    print(f"   selected on validation: {best_name}")

    # 2.2 Final model: refit on TRAIN+VALIDATION with the selected hyper-parameters, test ONCE
    final = clone(fitted[best_name])
    keep_all = ~X_all.assign(_y=y_all).duplicated().values
    t0 = time.time()
    final.fit(X_all[keep_all], y_all[keep_all])
    fit_s = time.time() - t0
    t0 = time.time()
    test_pred = final.predict(X_test)
    RESULTS["final_model_timing"] = {"fit_seconds": fit_s,
                                     "predictions_per_second": len(X_test) / (time.time() - t0)}
    RESULTS["test"] = metrics(y_test, test_pred)
    # 95% bootstrap confidence interval of the test accuracy (resampling the 501 test homes)
    rng = np.random.default_rng(SEED)
    correct = (test_pred == y_test).astype(float)
    boot = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(2000)]
    RESULTS["test"]["accuracy_ci95"] = np.percentile(boot, [2.5, 97.5]).tolist()
    per_class = f1_score(y_test, test_pred, average=None, labels=range(len(BANDS)))
    RESULTS["test_per_class_f1"] = dict(zip(BANDS, per_class.round(3)))
    print("   TEST:", {k: np.round(v, 3) for k, v in RESULTS["test"].items()})

    # Permutation importance: drop in validation accuracy when one column is shuffled
    # (computed for the selected model fitted on the training part)
    pi = permutation_importance(fitted[best_name], X_val, y_val, scoring="accuracy", n_repeats=3,
                                random_state=SEED)
    imp = pd.Series(pi.importances_mean * 100, index=X_val.columns).sort_values(ascending=False)
    RESULTS["feature_importance_top"] = imp.head(10).round(2).to_dict()

    # Figure 2: confusion matrix (test) + feature importance
    cm = confusion_matrix(y_test, test_pred, labels=range(len(BANDS)))
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.35, 1]})
    sns.heatmap(cmn, annot=cm, fmt="d", cmap="Blues", cbar=False, xticklabels=BANDS, yticklabels=BANDS,
                ax=ax[0], annot_kws={"size": 5.5}, linewidths=0.2, linecolor="white")
    ax[0].set_xlabel("Predicted band")
    ax[0].set_ylabel("True band")
    ax[0].set_title("(a) Test confusion matrix (counts; colour = row %)")
    top = imp.head(12)[::-1]
    ax[1].barh(top.index.str.replace("(sq m)", "", regex=False), top.values, color="#2f6db5")
    ax[1].set_xlabel("Drop in validation accuracy when shuffled (points)")
    ax[1].set_title("(b) Top-12 features (permutation importance)")
    plt.tight_layout()
    fig.savefig(FIG / "classification.pdf")
    plt.close(fig)
    save_json()
    return final, gbr, test_pred


# =====================================================================================
# 3. Clustering
# =====================================================================================
CLUSTER_FEATURES = ["Year_of_Construction", "UValueWall", "UValueRoof", "UValueFloor", "UValueWindow",
                    "UvalueDoor", "FabricHeatLossPerM2", "HSMainSystemEfficiency", "WHMainSystemEff",
                    "GlazingPercent", "LogFloorArea"]
LOG_COLS = ["UValueWall", "UValueRoof", "UValueFloor", "FabricHeatLossPerM2"]


def cluster_matrix(df):
    D = df.copy()
    D["LogFloorArea"] = np.log(D["GroundFloorArea(sq m)"])
    D = D[CLUSTER_FEATURES].copy()
    D["HSMainSystemEfficiency"] = D.HSMainSystemEfficiency.clip(upper=400)
    D["WHMainSystemEff"] = D.WHMainSystemEff.clip(upper=400)
    for c in LOG_COLS:
        D[c] = np.log1p(D[c])
    return D


def sse(Z, labels):
    """Within-cluster sum of squared distances to the centroid (K-Means objective / inertia)."""
    return float(sum(((Z[labels == c] - Z[labels == c].mean(0)) ** 2).sum() for c in np.unique(labels)))


def dunn(Z, labels):
    """Dunn index = smallest distance between two clusters / largest cluster diameter (higher is better)."""
    groups = [Z[labels == c] for c in np.unique(labels)]
    diam = max(cdist(g, g).max() for g in groups)
    sep = min(cdist(a, b).min() for i, a in enumerate(groups) for b in groups[i + 1:])
    return float(sep / diam)


def cluster(train, test, test_pred, gbr):
    print("== 3. Clustering")
    y = train[TARGET].map({b: i for i, b in enumerate(BANDS)}).values
    y_te = test[TARGET].map({b: i for i, b in enumerate(BANDS)}).values
    group = lambda v: np.digitize(v, [3, 9])  # A | B-C | D-G
    D, D_te = cluster_matrix(train), cluster_matrix(test)
    imp = SimpleImputer(strategy="median").fit(D)
    sc = StandardScaler().fit(imp.transform(D))
    Z, Z_te = sc.transform(imp.transform(D)), sc.transform(imp.transform(D_te))

    # 3.1 Choice of k: elbow (inertia) + silhouette, k = 2..10, both algorithms
    ks = list(range(2, 11))
    sel = {"k": ks, "inertia": [], "sil_km": [], "sil_ag": []}
    for k in ks:
        km = KMeans(k, n_init=20, random_state=SEED).fit(Z)
        ag = AgglomerativeClustering(k, linkage="ward").fit_predict(Z)
        sel["inertia"].append(km.inertia_)
        sel["sil_km"].append(silhouette_score(Z, km.labels_))
        sel["sil_ag"].append(silhouette_score(Z, ag))
    RESULTS["k_selection"] = sel
    k_best = ks[int(np.argmax(sel["sil_km"]))]
    RESULTS["k_best"] = k_best
    print("   silhouette (K-Means):", dict(zip(ks, np.round(sel["sil_km"], 3))), "-> k =", k_best)

    # Why not DBSCAN: eps taken from the k-distance curve (minPts = 2 x dimensions), several percentiles
    min_pts = 2 * Z.shape[1]
    kdist = np.sort(NearestNeighbors(n_neighbors=min_pts).fit(Z).kneighbors(Z)[0][:, -1])
    db = []
    for q in [80, 90, 95]:
        eps = float(np.percentile(kdist, q))
        l = DBSCAN(eps=eps, min_samples=min_pts).fit_predict(Z)
        sizes = pd.Series(l[l >= 0]).value_counts(normalize=False)
        db.append({"eps_percentile": q, "eps": eps, "n_clusters": int(len(sizes)),
                   "noise_share": float((l == -1).mean()), "largest_share": float(sizes.max() / len(l))})
    RESULTS["dbscan_check"] = {"min_samples": min_pts, "runs": db}

    km = KMeans(k_best, n_init=20, random_state=SEED).fit(Z)
    ag = AgglomerativeClustering(k_best, linkage="ward").fit(Z)
    labels = {"K-Means": km.labels_, "Agglomerative (Ward)": ag.labels_}

    # Order clusters from most to least efficient (by mean BER band) so names are comparable
    def relabel(l, ref=y):
        order = pd.Series(ref).groupby(l).mean().sort_values().index
        return pd.Series(l).map({c: i for i, c in enumerate(order)}).values
    labels = {k: relabel(v) for k, v in labels.items()}

    rows = []
    for name, l in labels.items():
        rows.append({"algorithm": name, "k": k_best,
                     "silhouette": silhouette_score(Z, l), "sse": sse(Z, l), "dunn": dunn(Z, l),
                     "ari_15": adjusted_rand_score(y, l),
                     "ari_3groups": adjusted_rand_score(group(y), l),
                     "agreement_km_ag": adjusted_rand_score(labels["K-Means"], l)})
    RESULTS["clustering_metrics"] = rows
    pd.DataFrame(rows).to_csv(RES / "clustering_metrics.csv", index=False)

    # Cluster profiles (K-Means, original units)
    prof = train.assign(cluster=labels["K-Means"], band=y)
    prof_tab = prof.groupby("cluster").agg(
        size=("band", "size"), mean_band=("band", "mean"),
        year=("Year_of_Construction", "median"), u_wall=("UValueWall", "median"),
        u_window=("UValueWindow", "median"), heat_eff=("HSMainSystemEfficiency", "median"),
        heat_pump_pct=("HeatPump", "mean"), co2=("CO2Rating", "median"),
        apartment_pct=("DwellingTypeDescr", lambda s: s.str.contains("apartment|Apartment|Maisonette").mean()),
        top_fuel=("MainSpaceHeatingFuel", lambda s: s.mode().iat[0]))
    prof_tab["mode_band"] = prof.groupby("cluster")["band"].agg(lambda s: BANDS[s.mode().iat[0]])
    prof_tab["share_A"] = prof.groupby("cluster")["band"].apply(lambda s: (s <= 2).mean())
    prof_tab["share_EFG"] = prof.groupby("cluster")["band"].apply(lambda s: (s >= 11).mean())
    prof_tab.to_csv(RES / "cluster_profiles.csv")
    RESULTS["cluster_profiles"] = json.loads(prof_tab.to_json(orient="index"))
    ct = pd.crosstab(labels["K-Means"], train[TARGET]).reindex(columns=BANDS)
    ct.to_csv(RES / "crosstab_train.csv")

    # 3.2 Optional sub-task: apply the fitted clustering to the test set
    km_te = km.predict(Z_te)
    order = pd.Series(y).groupby(km.labels_).mean().sort_values().index
    km_te = pd.Series(km_te).map({c: i for i, c in enumerate(order)}).values
    # Agglomerative has no predict(): assign each test home to the nearest training-cluster centroid
    cent = np.vstack([Z[labels["Agglomerative (Ward)"] == c].mean(0) for c in range(k_best)])
    ag_te = np.argmin(((Z_te[:, None, :] - cent[None]) ** 2).sum(-1), axis=1)
    ct_te = pd.crosstab(km_te, test[TARGET]).reindex(columns=BANDS).fillna(0).astype(int)
    ct_te.to_csv(RES / "crosstab_test.csv")
    RESULTS["test_clustering"] = {
        "K-Means": {"ari_15": adjusted_rand_score(y_te, km_te),
                    "ari_3groups": adjusted_rand_score(group(y_te), km_te), "silhouette": silhouette_score(Z_te, km_te)},
        "Agglomerative (Ward)": {"ari_15": adjusted_rand_score(y_te, ag_te),
                                 "ari_3groups": adjusted_rand_score(group(y_te), ag_te),
                                 "silhouette": silhouette_score(Z_te, ag_te)},
        "crosstab": ct_te.to_dict(orient="index"),
        "train_cluster_share": pd.Series(labels["K-Means"]).value_counts(normalize=True).sort_index().to_dict(),
        "test_cluster_share": pd.Series(km_te).value_counts(normalize=True).sort_index().to_dict(),
    }

    # 3.3 Classification vs clustering on a common scale (test set, 3 groups A / B-C / D-G).
    # Each cluster is mapped to the majority group of its TRAINING homes (labels used only for naming).
    to_grp = pd.Series(group(y)).groupby(labels["K-Means"]).agg(lambda s: s.mode().iat[0]).to_dict()
    cl_grp = pd.Series(km_te).map(to_grp).values
    # Supervised model restricted to the same 11 physical descriptors used by the clustering
    sup = clone(gbr).set_params(clf__use_physics=False).fit(D, y)
    sup_pred = sup.predict(D_te)
    RESULTS["comparison_test"] = {
        "cluster_to_group": {int(k): ["A", "B-C", "D-G"][v] for k, v in to_grp.items()},
        "kmeans_3group_acc": float(np.mean(cl_grp == group(y_te))),
        "classifier_3group_acc": float(np.mean(group(test_pred) == group(y_te))),
        "classifier_15_acc": float(np.mean(test_pred == y_te)),
        "physical_only_3group_acc": float(np.mean(group(sup_pred) == group(y_te))),
        "physical_only": metrics(y_te, sup_pred),
    }
    print("   comparison:", {k: v for k, v in RESULTS["comparison_test"].items() if "acc" in k})

    # Figure 3 (two rows): k-selection | Ward dendrogram  /  PCA by K-Means | PCA by Ward | PCA by BER band
    pca = PCA(2, random_state=SEED).fit(Z)
    P, P_te = pca.transform(Z), pca.transform(Z_te)
    RESULTS["pca_explained"] = pca.explained_variance_ratio_.tolist()
    cl_col = ["#1a9850", "#fdae61", "#d73027", "#4575b4", "#984ea3", "#999999", "#a6761d", "#e7298a",
              "#66a61e", "#000000"]
    band_cmap = plt.get_cmap("RdYlGn_r")
    names = {0: "C0 efficient", 1: "C1 average", 2: "C2 inefficient"}
    fig = plt.figure(figsize=(7.2, 3.6))
    top, bottom = fig.add_gridspec(2, 1, height_ratios=[1, 1.15], hspace=0.6)
    g1 = top.subgridspec(1, 2, wspace=0.45)
    g2 = bottom.subgridspec(1, 3, wspace=0.2)
    ax_k, ax_d = fig.add_subplot(g1[0]), fig.add_subplot(g1[1])
    ax_p = [fig.add_subplot(g2[i]) for i in range(3)]

    # (a) elbow + silhouette
    a2 = ax_k.twinx()
    ax_k.plot(ks, sel["inertia"], "o-", color="#555", ms=3, lw=1, label="Inertia, K-Means (left)")
    a2.plot(ks, sel["sil_km"], "s-", color="#2f6db5", ms=3, lw=1, label="Silhouette, K-Means (right)")
    a2.plot(ks, sel["sil_ag"], "^--", color="#f0a030", ms=3, lw=1, label="Silhouette, Ward (right)")
    a2.axvline(k_best, color="red", lw=0.7, ls=":")
    ax_k.set_xlabel("Number of clusters k")
    ax_k.set_ylabel("Inertia (SSE)")
    a2.set_ylabel("Silhouette")
    ax_k.set_title("(a) Choosing k: elbow and silhouette")
    h1, l1 = ax_k.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    ax_k.set_ylim(14000, 46000)
    a2.set_ylim(0.15, 0.40)
    a2.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6, loc="upper right")

    # (b) Ward dendrogram (last 12 merges); branches below the cut coloured by Ward cluster
    L = linkage(Z, method="ward")
    n = len(Z)
    rep = np.empty(2 * n - 1, dtype=int)
    rep[:n] = np.arange(n)
    for i, (c1, _, _, _) in enumerate(L):
        rep[n + i] = rep[int(c1)]
    cut = (L[-k_best, 2] + L[-k_best + 1, 2]) / 2
    ward_lab = labels["Agglomerative (Ward)"]

    def link_col(node):
        if node >= n and L[node - n, 2] > cut:
            return "#555555"
        return cl_col[ward_lab[rep[node]]]
    dn = dendrogram(L, truncate_mode="lastp", p=12, ax=ax_d, no_labels=True, link_color_func=link_col)
    for i, leaf in enumerate(dn["leaves"]):  # coloured marker = Ward cluster of each collapsed branch
        ax_d.plot(5 + 10 * i, 0, "o", ms=4, color=cl_col[ward_lab[rep[leaf]]], clip_on=False, zorder=3)
    ax_d.axhline(cut, color="red", lw=0.7, ls=":")
    ax_d.set_ylabel("Merge distance")
    ax_d.set_xlabel("12 largest branches (dot = Ward cluster)")
    ax_d.set_title("(b) Ward dendrogram, cut at k = 3")
    RESULTS["ward_last_merges"] = L[-6:, 2][::-1].round(1).tolist()

    # (c-e) PCA projections
    for c in range(k_best):
        m = labels["K-Means"] == c
        ax_p[0].scatter(P[m, 0], P[m, 1], s=1.5, alpha=0.5, color=cl_col[c], label=names.get(c, f"C{c}"),
                        rasterized=True)
        m2 = ward_lab == c
        ax_p[1].scatter(P[m2, 0], P[m2, 1], s=1.5, alpha=0.5, color=cl_col[c], rasterized=True)
    ax_p[0].legend(frameon=False, markerscale=4, fontsize=6, loc="upper center", bbox_to_anchor=(1.65, -0.13),
                   ncol=3, handletextpad=0.2, columnspacing=1.0)
    sc2 = ax_p[2].scatter(P[:, 0], P[:, 1], s=1.5, alpha=0.6, c=y, cmap=band_cmap, rasterized=True)
    cb = fig.colorbar(sc2, ax=ax_p[2], ticks=[0, 3, 6, 9, 11, 14], fraction=0.06, pad=0.03)
    cb.ax.set_yticklabels(["A1", "B1", "C1", "D1", "E1", "G"], fontsize=6)
    ev = pca.explained_variance_ratio_ * 100
    for a, t in zip(ax_p, ["(c) PCA: K-Means clusters", "(d) PCA: Ward clusters", "(e) PCA: true BER band"]):
        a.set_title(t)
        a.set_xticks([])
        a.set_yticks([])
        a.set_xlabel(f"PC1 ({ev[0]:.0f}% of variance)")
    ax_p[0].set_ylabel(f"PC2 ({ev[1]:.0f}%)")
    fig.savefig(FIG / "clustering.pdf")
    plt.close(fig)

    # Figure 4 (optional sub-task): test-set crosstab + PCA of test homes
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 1.9), gridspec_kw={"width_ratios": [2.0, 1, 1]})
    ctn = ct_te.div(ct_te.sum(axis=0), axis=1)
    sns.heatmap(ctn, annot=ct_te, fmt="d", cmap="Greens", cbar=False, ax=ax[0], annot_kws={"size": 6},
                yticklabels=[names.get(c, c) for c in ct_te.index], linewidths=0.2, linecolor="white")
    ax[0].set_xlabel("True BER band (test)")
    ax[0].set_ylabel("")
    ax[0].set_title("(a) Test: cluster vs BER (colour = column %)")
    for c in range(k_best):
        m = km_te == c
        ax[1].scatter(P_te[m, 0], P_te[m, 1], s=3, alpha=0.7, color=cl_col[c])
    ax[2].scatter(P_te[:, 0], P_te[:, 1], s=3, alpha=0.8, c=y_te, cmap=band_cmap)
    for a, t in zip(ax[1:], ["(b) Test PCA: cluster", "(c) Test PCA: BER band"]):
        a.set_title(t)
        a.set_xticks([])
        a.set_yticks([])
    lim = (np.percentile(P[:, 0], [0.5, 99.5]), np.percentile(P[:, 1], [0.5, 99.5]))
    for a in ax[1:]:
        a.set_xlim(*lim[0])
        a.set_ylim(*lim[1])
    plt.tight_layout(w_pad=0.4)
    fig.savefig(FIG / "clustering_test.pdf")
    plt.close(fig)
    save_json()


# =====================================================================================
def main():
    t0 = time.time()
    train = add_features(load(DATA / "BER_Train.csv"))
    test = add_features(load(DATA / "BER_Test.csv"))
    explore(load(DATA / "BER_Train.csv"), load(DATA / "BER_Test.csv"))
    _, gbr, test_pred = classify(train, test)
    cluster(train, test, test_pred, gbr)
    RESULTS["runtime_seconds"] = time.time() - t0
    save_json()
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
