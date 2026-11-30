from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RATING_COLS = ["Tempo", "AdjTempo", "OE", "AdjOE", "DE", "AdjDE", "AdjEM"]
RANK_COLS = ["RankTempo", "RankAdjTempo", "RankOE", "RankAdjOE", "RankDE", "RankAdjDE", "RankAdjEM"]
# AdjEM is AdjOE - AdjDE and the rank columns repeat the same information, so the
# models use only these three non-redundant adjusted ratings.
FEATURES = ["AdjOE", "AdjDE", "AdjTempo"]

COLUMN_INFO = pd.DataFrame(
    [
        ("Year", "Season year (2026 is the 2025-26 season)"),
        ("TeamName", "Team name"),
        ("Tempo", "Raw possessions per 40 minutes"),
        ("RankTempo", "National rank by raw tempo"),
        ("AdjTempo", "Opponent-adjusted possessions per 40 minutes"),
        ("RankAdjTempo", "National rank by adjusted tempo"),
        ("OE", "Raw points scored per 100 possessions"),
        ("RankOE", "National rank by raw offensive efficiency"),
        ("AdjOE", "Opponent-adjusted points scored per 100 possessions"),
        ("RankAdjOE", "National rank by adjusted offensive efficiency"),
        ("DE", "Raw points allowed per 100 possessions"),
        ("RankDE", "National rank by raw defensive efficiency"),
        ("AdjDE", "Opponent-adjusted points allowed per 100 possessions (lower is better)"),
        ("RankAdjDE", "National rank by adjusted defensive efficiency"),
        ("AdjEM", "AdjOE minus AdjDE (higher is better)"),
        ("RankAdjEM", "National rank by AdjEM (overall KenPom rank)"),
        ("seed", "NCAA Tournament seed (1-16); blank if the team did not make the tournament"),
    ],
    columns=["Column", "Description"],
)


# loading and cleaning
def load_raw(path_or_buffer) -> pd.DataFrame:
    return pd.read_excel(path_or_buffer)


def expected_field_size(year: int) -> int:
    """Number of teams in the NCAA tournament field for a given season."""
    if year <= 2000:
        return 64
    if year <= 2010:
        return 65
    return 68  # First Four era


def clean(raw: pd.DataFrame):
    """Return (clean_df, log). Nothing is dropped without a recorded reason."""
    df = raw.copy()
    log: dict = {"rows_raw": len(df), "cols_raw": df.shape[1]}
    miss = df.isna().sum()
    log["missing_by_column"] = {c: int(n) for c, n in miss[miss > 0].items()}
    log["duplicate_team_seasons"] = int(df.duplicated(["Year", "TeamName"]).sum())

    per_year = df.groupby("Year").agg(teams=("TeamName", "size"), seeded=("seed", lambda s: int(s.notna().sum())))
    per_year["expected_field"] = [expected_field_size(int(y)) for y in per_year.index]
    per_year["complete"] = per_year["seeded"] >= per_year["expected_field"]
    log["per_year"] = per_year.reset_index()

    years_present = sorted(int(y) for y in df["Year"].unique())
    log["years_absent"] = sorted(set(range(years_present[0], years_present[-1] + 1)) - set(years_present))
    dropped = [int(y) for y in per_year.index[~per_year["complete"]]]
    log["years_dropped"] = {
        y: f"{int(per_year.loc[y, 'seeded'])} seeded teams, but the full field is {int(per_year.loc[y, 'expected_field'])}"
        for y in dropped
    }
    df = df[~df["Year"].isin(dropped)].drop_duplicates(["Year", "TeamName"]).copy()
    # Impossible raw values: Tempo = 0, OE = 0 and DE = 200 are placeholders, not real games.
    bad = (df["Tempo"] <= 0) | (df["OE"] <= 0) | (df["DE"] >= 200)
    log["placeholder_rows"] = df.loc[bad, ["Year", "TeamName", "Tempo", "OE", "DE", "AdjTempo", "AdjOE", "AdjDE", "AdjEM", "seed"]]
    df.loc[df["Tempo"] <= 0, "Tempo"] = np.nan
    df.loc[df["OE"] <= 0, "OE"] = np.nan
    df.loc[df["DE"] >= 200, "DE"] = np.nan
    df["made_tournament"] = df["seed"].notna().astype(int)
    log["rows_clean"] = len(df)
    log["tournament_rows"] = int(df["made_tournament"].sum())
    log["years_clean"] = sorted(int(y) for y in df["Year"].unique())
    return df.reset_index(drop=True), log


def iqr_outliers(df: pd.DataFrame, cols=RATING_COLS) -> pd.DataFrame:
    rows = []
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_lo, n_hi = int((df[c] < lo).sum()), int((df[c] > hi).sum())
        rows.append({"column": c, "lower_fence": lo, "upper_fence": hi, "n_below": n_lo, "n_above": n_hi,
                     "share_outliers_%": 100 * (n_lo + n_hi) / len(df)})
    return pd.DataFrame(rows)


def extreme_teams(df: pd.DataFrame, col: str, n: int = 8, highest: bool = True) -> pd.DataFrame:
    cols = ["Year", "TeamName", col, "made_tournament"]
    return df.nlargest(n, col)[cols] if highest else df.nsmallest(n, col)[cols]


# group-by / descriptive stats
def describe_by_status(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("made_tournament")[["AdjEM", "AdjOE", "AdjDE", "AdjTempo"]].agg(["count", "mean", "median", "std"])
    g.index = g.index.map({0: "Missed tournament", 1: "Made tournament"})
    return g


def by_year(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("Year")
        .agg(teams=("TeamName", "size"), tournament_teams=("made_tournament", "sum"),
             mean_AdjEM=("AdjEM", "mean"), mean_AdjTempo=("AdjTempo", "mean"))
        .reset_index()
    )


def by_seed(df: pd.DataFrame) -> pd.DataFrame:
    t = df[df["made_tournament"] == 1]
    return (
        t.groupby("seed")
        .agg(teams=("TeamName", "size"), mean_AdjEM=("AdjEM", "mean"), mean_AdjOE=("AdjOE", "mean"),
             mean_AdjDE=("AdjDE", "mean"), mean_AdjTempo=("AdjTempo", "mean"))
        .reset_index()
    )


# statistical tests
def strength(r: float) -> str:
    a = abs(r)
    return "weak" if a < 0.3 else ("moderate" if a < 0.7 else "strong")


def welch_ttest(df: pd.DataFrame, col: str = "AdjEM") -> dict:
    a = df.loc[df["made_tournament"] == 1, col]
    b = df.loc[df["made_tournament"] == 0, col]
    res = stats.ttest_ind(a, b, equal_var=False)
    out = {"col": col, "n_made": len(a), "n_missed": len(b), "mean_made": a.mean(), "mean_missed": b.mean(),
           "diff": a.mean() - b.mean(), "t": float(res.statistic), "p": float(res.pvalue)}
    try:
        out["df"] = float(res.df)
        ci = res.confidence_interval()
        out["ci_low"], out["ci_high"] = float(ci.low), float(ci.high)
    except Exception:  # older scipy versions
        out["df"], out["ci_low"], out["ci_high"] = np.nan, np.nan, np.nan
    mw = stats.mannwhitneyu(a, b, alternative="two-sided")
    out["mw_p"] = float(mw.pvalue)
    return out


def correlation(df: pd.DataFrame, x: str, y: str, method: str = "pearson") -> dict:
    fn = stats.pearsonr if method == "pearson" else stats.spearmanr
    r, p = fn(df[x], df[y])
    return {"x": x, "y": y, "method": method, "r": float(r), "p": float(p), "n": len(df),
            "strength": strength(r), "direction": "positive" if r > 0 else "negative"}


# machine learning
def split_by_year(df: pd.DataFrame, n_test_years: int = 4):
    years = sorted(df["Year"].unique())
    test_years = [int(y) for y in years[-n_test_years:]]
    return df[~df["Year"].isin(test_years)], df[df["Year"].isin(test_years)], test_years


def build_models(balance: bool = False) -> dict:
    cw = "balanced" if balance else None
    return {
        "Logistic Regression (baseline)": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight=cw)),
        "Random Forest (advanced)": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight=cw, random_state=42, n_jobs=-1),
    }


def topk_hit_rate(test: pd.DataFrame, proba) -> float:
    """For each test year, take the k highest-probability teams (k = real field size)
    and return the average share that really made the tournament."""
    t = test[["Year", "made_tournament"]].copy()
    t["p"] = np.asarray(proba)
    rates = []
    for _, g in t.groupby("Year"):
        k = int(g["made_tournament"].sum())
        if k:
            rates.append(g.nlargest(k, "p")["made_tournament"].sum() / k)
    return float(np.mean(rates)) if rates else float("nan")


def _metrics(y, pred, proba) -> dict:
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, proba),
    }


def train_and_evaluate(df: pd.DataFrame, n_test_years: int = 4, balance: bool = False, features=FEATURES) -> dict:
    train, test, test_years = split_by_year(df, n_test_years)
    Xtr, ytr = train[features], train["made_tournament"]
    Xte, yte = test[features], test["made_tournament"]
    rows, details = [], {}

    # "Always missed" reference so accuracy is not misleading on imbalanced data
    base_pred = np.zeros(len(yte), dtype=int)
    base = _metrics(yte, base_pred, np.zeros(len(yte)))
    rows.append({"Model": "Always predict 'missed' (reference)", **base, "Top-k hit rate": np.nan})

    for name, model in build_models(balance).items():
        model.fit(Xtr, ytr)
        proba = model.predict_proba(Xte)[:, 1]
        pred = (proba >= 0.5).astype(int)
        m = _metrics(yte, pred, proba)
        m["Top-k hit rate"] = topk_hit_rate(test, proba)
        rows.append({"Model": name, **m})
        fpr, tpr, _ = roc_curve(yte, proba)
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=features)
        else:
            imp = pd.Series(np.abs(model[-1].coef_[0]), index=features)
            imp = imp / imp.sum()
        details[name] = {"cm": confusion_matrix(yte, pred, labels=[0, 1]), "fpr": fpr, "tpr": tpr,
                         "importance": imp, "proba": proba}
    return {"table": pd.DataFrame(rows).set_index("Model"), "details": details, "test_years": test_years,
            "n_train": len(train), "n_test": len(test), "train_rate": float(ytr.mean()), "test_rate": float(yte.mean())}


# text for the LLM
def dataset_summary(df: pd.DataFrame, log: dict) -> str:
    desc = df[RATING_COLS + ["seed"]].describe().T.round(2)
    return (
        f"Dataset: KenPom college basketball ratings, one row per team per season.\n"
        f"Raw shape: {log['rows_raw']} rows x {log['cols_raw']} columns. Clean shape: {df.shape[0]} rows.\n"
        f"Seasons kept: {log['years_clean'][0]} to {log['years_clean'][-1]} (absent from file: {log['years_absent']}).\n"
        f"Seasons dropped: {log['years_dropped']}.\n"
        f"Missing values by column (raw): {log['missing_by_column']} (a blank seed means the team missed the tournament).\n"
        f"Tournament teams: {int(df['made_tournament'].sum())} of {len(df)} ({100 * df['made_tournament'].mean():.1f}%).\n"
        f"Column statistics:\n{desc.to_string()}"
    )
