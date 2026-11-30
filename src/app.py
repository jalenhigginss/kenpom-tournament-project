from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ai  # noqa: E402
import analysis as an  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "report"
DEFAULT_DATA = ROOT / "data" / "kenpom_march_madness_2000_2026.xlsx"
SOURCE_URL = "https://betteranalyst.com/datasets/kenpom-march-madness"

st.set_page_config(page_title="KenPom Tournament Project", layout="wide")
sns.set_theme(style="whitegrid")
C_MADE, C_MISSED = "#1f77b4", "#c9c9c9"


# helpers
def show_fig(fig, name: str, caption: str, interpretation: str):
    """Show a figure, save it into figures/, then print the caption and my interpretation."""
    try:
        FIG_DIR.mkdir(exist_ok=True)
        fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    except OSError:
        pass
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"Figure: {caption}")
    st.markdown(f"What I see: {interpretation}")


def show_table(df: pd.DataFrame, hide_index: bool = False):
    """Static HTML table. Unlike st.dataframe it prints fully when saving the page as a PDF."""
    if hide_index:
        try:
            st.table(df.style.hide(axis="index"))
            return
        except Exception:
            df = df.reset_index(drop=True)
    st.table(df)


def p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


@st.cache_data(show_spinner="Loading data...")
def load_and_clean(source):
    raw = an.load_raw(source)
    clean, log = an.clean(raw)
    return raw, clean, log


@st.cache_data(show_spinner="Training models...")
def run_models(df: pd.DataFrame, balance: bool, n_test_years: int):
    return an.train_and_evaluate(df, n_test_years=n_test_years, balance=balance)


# sidebar + data
st.sidebar.title("KenPom project")
st.sidebar.markdown(
    "Sections\n\n1. Dataset overview\n2. Cleaning\n3. EDA\n4. Statistical test\n5. Models\n"
    "6. AI-assisted analysis\n7. Conclusions"
)
n_test_years = st.sidebar.slider("Test years (most recent)", 2, 6, 4)
balance = st.sidebar.checkbox("Balance classes in the models", value=False)

data_path = Path(os.environ.get("KENPOM_PATH", DEFAULT_DATA))
source = data_path if data_path.exists() else None
if source is None:
    st.sidebar.warning("Dataset not found in data/. Upload it below.")
    source = st.sidebar.file_uploader("KenPom .xlsx", type=["xlsx"])
if source is None:
    st.title("KenPom: what separates tournament teams from the rest?")
    st.info(f"Put the dataset in data/ (download: {SOURCE_URL}) or upload it in the sidebar.")
    st.stop()

raw, df, log = load_and_clean(source)
tourney = df[df["made_tournament"] == 1]
missed = df[df["made_tournament"] == 0]

# title
st.title("What separates NCAA tournament teams from everyone else?")
st.markdown("An individual data science project using KenPom college basketball ratings, 2001 to 2025.")

# 1 overview
st.header("1. Dataset overview")
st.markdown(
    f"The data comes from [Better Analyst]({SOURCE_URL}) and has KenPom ratings for every Division I team "
    f"each season, plus the tournament seed if the team made it. The raw file has {log['rows_raw']:,} rows and "
    f"{log['cols_raw']} columns. One row is one team in one season. KenPom's adjusted numbers are "
    "per 100 possessions and adjusted for how good the opponents were, which is why I use those instead of the raw ones."
)
c1, c2 = st.columns([1, 1])
with c1:
    st.markdown("Columns")
    show_table(an.COLUMN_INFO, hide_index=True)
with c2:
    st.markdown("First 4 rows of the raw data (flipped so it fits)")
    show_table(raw.head(4).round(2).T.astype(str))
st.markdown(
    "My question iscan a team's ratings, which include offense, defense, and tempo tell us if they made the NCAA tournament, "
    "and which of those matter most? I also check which one of the two models handles it better."
)

# 2 cleaning
st.header("2. Data cleaning")
st.subheader("Missing values")
miss_tbl = pd.DataFrame({"missing": raw.isna().sum(), "share_%": (100 * raw.isna().mean()).round(2)})
miss_tbl = miss_tbl[miss_tbl["missing"] > 0]
show_table(miss_tbl)
if list(log["missing_by_column"]) == ["seed"]:
    n_seed_na = log["missing_by_column"]["seed"]
    st.markdown(
        f"The only column with missing values is seed ({n_seed_na:,} blanks). That's not a data error. A blank seed "
        "just means the team didn't make the tournament, so I didn't fill it in or drop those rows. I turned it into a "
        "yes/no column called made_tournament instead."
    )
else:
    st.markdown(f"Missing values by column: {log['missing_by_column']}. A blank seed means the team missed the tournament.")

st.subheader("What I dropped and why")
py = log["per_year"].copy()
dropped_txt = "; ".join(f"{y} ({why})" for y, why in log["years_dropped"].items()) or "none"
st.markdown(
    f"Seasons missing from the file entirely: {log['years_absent'] or 'none'}. "
    f"Seasons I excluded: {dropped_txt}. I only dropped a season when the tournament label wasn't complete, because "
    "then a team could look like it missed the tournament when it really didn't, and that would poison the target. "
    f"I also checked for duplicate team-seasons and found {log['duplicate_team_seasons']}."
)
st.markdown(
    f"Before: {log['rows_raw']:,} rows. After: {log['rows_clean']:,} rows from {len(log['years_clean'])} seasons, "
    f"and {log['tournament_rows']:,} of them ({100 * log['tournament_rows'] / log['rows_clean']:.1f}%) made the tournament. "
    "So the classes are imbalanced, which matters for the models later."
)
with st.expander("Teams per season and how many were seeded"):
    show_table(py, hide_index=True)

st.subheader("Impossible values")
ph = log["placeholder_rows"]
st.markdown(
    f"While checking the AI's cleaning answer in section 6 I found something my own first pass missed. {len(ph)} team-seasons "
    "in the cleaned data have Tempo = 0, OE = 0 and DE = 200 all at once. Nobody plays a game with zero possessions, "
    "so these are placeholder values, not real stats. They look like seasons where the team didn't really play (a lot of them "
    "are 2021, but I haven't verified why). None of them made the tournament."
)
show_table(ph[["Year", "TeamName", "Tempo", "OE", "DE", "AdjOE", "AdjDE", "AdjEM"]].round(2).astype({"Year": str}), hide_index=True)
st.markdown(
    "What I did: I set the placeholder Tempo, OE and DE to missing instead of deleting the rows. The models and tests only use "
    "the adjusted columns (AdjOE, AdjDE, AdjTempo, AdjEM), and those have normal-looking values for these rows, so the results don't "
    "change. The catch is that I can't tell if those adjusted ratings are real or just carried over, and it's only a tiny share of the data."
)

st.subheader("Outliers")
out_tbl = an.iqr_outliers(df)
show_table(out_tbl.round(2), hide_index=True)
worst = out_tbl.sort_values("share_outliers_%", ascending=False).iloc[0]
st.markdown(
    f"I used the 1.5 x IQR rule. The column with the most flagged rows is {worst['column']} "
    f"({worst['share_outliers_%']:.1f}% of rows). I kept them. After setting the placeholders above to missing, what's left "
    "are real teams (really great or really bad seasons), so deleting them would remove exactly the teams I'm trying to understand."
)
oc1, oc2 = st.columns(2)
with oc1:
    st.markdown("Highest AdjEM team-seasons")
    show_table(an.extreme_teams(df, "AdjEM", 8, True).round(1).astype({"Year": str}).drop(columns="made_tournament"), hide_index=True)
with oc2:
    st.markdown("Lowest AdjEM team-seasons")
    show_table(an.extreme_teams(df, "AdjEM", 8, False).round(1).astype({"Year": str}).drop(columns="made_tournament"), hide_index=True)

# 3 EDA
st.header("3. Exploratory data analysis")
st.subheader("Descriptive statistics")
show_table(df[an.RATING_COLS].describe().T.round(2))
st.subheader("Group-by: tournament vs not")
_g = df.groupby("made_tournament")
_grp = pd.DataFrame({
    "teams": _g.size(),
    "AdjEM mean": _g["AdjEM"].mean(), "AdjEM median": _g["AdjEM"].median(), "AdjEM std": _g["AdjEM"].std(),
    "AdjOE mean": _g["AdjOE"].mean(), "AdjDE mean": _g["AdjDE"].mean(), "AdjTempo mean": _g["AdjTempo"].mean(),
}).round(2)
_grp.index = _grp.index.map({0: "Missed tournament", 1: "Made tournament"})
show_table(_grp)
gm = df.groupby("made_tournament")[["AdjOE", "AdjDE", "AdjTempo"]].mean()
st.markdown(
    f"On average tournament teams score {gm.loc[1, 'AdjOE']:.1f} points per 100 possessions and give up "
    f"{gm.loc[1, 'AdjDE']:.1f}, compared to {gm.loc[0, 'AdjOE']:.1f} and {gm.loc[0, 'AdjDE']:.1f} for the others. "
    f"Tempo barely changes ({gm.loc[1, 'AdjTempo']:.1f} vs {gm.loc[0, 'AdjTempo']:.1f})."
)

# Fig 1: histogram / KDE of AdjEM
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(data=df.assign(group=df["made_tournament"].map({0: "Missed", 1: "Made"})), x="AdjEM", hue="group",
             stat="density", common_norm=False, element="step", bins=50, palette={"Made": C_MADE, "Missed": "#888"}, ax=ax)
ax.set_xlabel("AdjEM (adjusted efficiency margin)")
ax.set_ylabel("Density")
ax.set_title("AdjEM for tournament vs non-tournament teams")
overlap = float((missed["AdjEM"] > tourney["AdjEM"].quantile(0.25)).mean() * 100)
show_fig(fig, "fig1_adjem_distribution",
         "Distribution of AdjEM, split by whether the team made the tournament (each group scaled to its own size).",
         f"The two groups are shifted apart. The median is {tourney['AdjEM'].median():.1f} for tournament teams and "
         f"{missed['AdjEM'].median():.1f} for the rest. Still, {overlap:.1f}% of non-tournament teams are above the "
         "25th percentile of tournament teams, so the overlap is real and a model won't be perfect.")

# Fig 2: box plot by seed
fig, ax = plt.subplots(figsize=(9, 4))
sns.boxplot(data=tourney, x="seed", y="AdjEM", color=C_MADE, fliersize=2, ax=ax)
ax.set_xlabel("Seed")
ax.set_ylabel("AdjEM")
ax.set_title("AdjEM by tournament seed")
sd = an.by_seed(df).set_index("seed")
show_fig(fig, "fig2_adjem_by_seed", "Box plot of AdjEM for each seed (tournament teams only).",
         f"AdjEM goes down as the seed number goes up. The average 1 seed is at {sd.loc[1, 'mean_AdjEM']:.1f} and the "
         f"average 16 seed is at {sd.loc[16, 'mean_AdjEM']:.1f}. The boxes for neighboring seeds overlap, so seed isn't a perfect sort by this one rating.")

# Fig 3: scatter AdjOE vs AdjDE
sample = df.sample(min(4000, len(df)), random_state=1)
fig, ax = plt.subplots(figsize=(7, 5.5))
ax.scatter(sample.loc[sample.made_tournament == 0, "AdjOE"], sample.loc[sample.made_tournament == 0, "AdjDE"],
           s=8, alpha=0.35, color=C_MISSED, label="Missed")
ax.scatter(sample.loc[sample.made_tournament == 1, "AdjOE"], sample.loc[sample.made_tournament == 1, "AdjDE"],
           s=10, alpha=0.7, color=C_MADE, label="Made")
ax.invert_yaxis()
ax.set_xlabel("AdjOE (higher = better offense)")
ax.set_ylabel("AdjDE (lower = better defense, axis flipped)")
ax.set_title("Offense vs defense")
ax.legend()
r_od = an.correlation(df, "AdjOE", "AdjDE")
show_fig(fig, "fig3_offense_vs_defense", "Each dot is a team-season (random sample of up to 4,000). The y axis is flipped so up and right is better.",
         f"Tournament teams sit in the top right corner. Offense and defense have a {r_od['strength']} {r_od['direction']} "
         f"correlation (r = {r_od['r']:.2f}), so being good at one doesn't guarantee being good at the other.")

# Fig 4: correlation heatmap
fig, ax = plt.subplots(figsize=(6.5, 5))
corr = df[["AdjOE", "AdjDE", "AdjTempo", "AdjEM", "seed"]].corr(numeric_only=True)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, ax=ax)
ax.set_title("Correlation heatmap")
show_fig(fig, "fig4_correlation_heatmap", "Pearson correlations between the adjusted ratings and seed (seed only exists for tournament teams).",
         f"AdjEM is built from AdjOE and AdjDE, so it correlates strongly with both (AdjOE {corr.loc['AdjEM', 'AdjOE']:.2f}, "
         f"AdjDE {corr.loc['AdjEM', 'AdjDE']:.2f}). AdjTempo has almost no relationship with AdjEM ({corr.loc['AdjEM', 'AdjTempo']:.2f}). "
         "Because AdjEM is just AdjOE minus AdjDE, I don't use it as a model feature.")

# Fig 5: tournament rate and tempo by year
yr = an.by_year(df)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(yr["Year"], yr["mean_AdjTempo"], marker="o", color=C_MADE)
ax.set_xlabel("Season")
ax.set_ylabel("Mean AdjTempo (possessions per 40 min)")
ax.set_title("Average tempo over time")
yr_t = yr.set_index("Year")["mean_AdjTempo"]
lo_y, hi_y = int(yr_t.idxmin()), int(yr_t.idxmax())
jump_y = int(yr_t.diff().idxmax())
show_fig(fig, "fig5_tempo_over_time", "Average adjusted tempo of all teams, one point per season (2020 does not exist in the data).",
         f"Tempo isn't a steady trend. It starts at {yr_t.iloc[0]:.1f} in {int(yr_t.index[0])}, drops to its lowest point of "
         f"{yr_t.min():.1f} in {lo_y}, then the biggest one-year jump is in {jump_y} ({yr_t.diff().max():+.1f} possessions). "
         f"The highest season is {hi_y} ({yr_t.max():.1f}) and it ends at {yr_t.iloc[-1]:.1f} in {int(yr_t.index[-1])}. "
         "The gap in the line is the missing 2020 season. If I had to guess the cause of a sudden jump it would be a rule change, "
         "but that's outside knowledge, not something in this dataset.")

# 4 stats
st.header("4. Statistical tests")
tt = an.welch_ttest(df, "AdjEM")
st.subheader("Welch's t-test: AdjEM of tournament teams vs the rest")
st.markdown(
    "Null hypothesis (H0): tournament teams and non-tournament teams have the same mean AdjEM.\n\n"
    "Alternative (H1): the means are different (two-sided).\n\n"
    "Why this test: I'm comparing the mean of one numeric variable between two independent groups, so a two-sample "
    "t-test fits. I use Welch's version because the groups are very different sizes and I can't assume equal variance. "
    "With thousands of rows per group the normality assumption isn't a big worry, and I also ran a Mann-Whitney test as a check."
)
show_table(pd.DataFrame({
    "Group": ["Made tournament", "Missed tournament"],
    "n": [tt["n_made"], tt["n_missed"]],
    "Mean AdjEM": [round(tt["mean_made"], 2), round(tt["mean_missed"], 2)],
}), hide_index=True)
st.markdown(
    f"Test statistic: t = {tt['t']:.1f} (df about {tt['df']:.0f}), {p_text(tt['p'])}. "
    f"Difference in means = {tt['diff']:.1f} points, 95% CI [{tt['ci_low']:.1f}, {tt['ci_high']:.1f}]. "
    f"Mann-Whitney check: {p_text(tt['mw_p'])}."
)
if tt["p"] < 0.05:
    st.markdown(
        f"Interpretation: I reject H0 at the 0.05 level. Tournament teams have a clearly higher AdjEM, by about "
        f"{tt['diff']:.1f} points. With this many rows almost any gap is significant, so the size of the gap is what matters, "
        "and here it's big. This doesn't prove ratings cause a bid. It also isn't about one team, only the group averages."
    )
else:
    st.markdown("Interpretation: I fail to reject H0, so there isn't evidence the means differ.")

st.markdown(
"Limits of this test: the same schools show up in lots of different seasons, so the rows aren't fully "
"independent, and the t-test assumes they are. Also, with thousands of rows almost any difference gives a tiny "
f"p-value, so I care more about the size of the gap ({tt['diff']:.1f} points) than the p-value itself."
    )

st.subheader("Correlations")
cor_rows = [
    an.correlation(df, "AdjOE", "AdjDE", "pearson"),
    an.correlation(df, "AdjTempo", "AdjEM", "pearson"),
    an.correlation(tourney, "AdjEM", "seed", "spearman"),
]
cor_df = pd.DataFrame(cor_rows)[["x", "y", "method", "r", "p", "n", "strength", "direction"]]
show_table(cor_df.round(4), hide_index=True)
sp = cor_rows[2]
st.markdown(
    f"Among tournament teams, AdjEM and seed have a {sp['strength']} {sp['direction']} Spearman correlation "
    f"(rho = {sp['r']:.2f}). Negative is what I'd expect because a better rating goes with a smaller seed number. "
    f"Offense and defense are only {cor_rows[0]['strength']}ly related (r = {cor_rows[0]['r']:.2f}). "
    f"Tempo and AdjEM: r = {cor_rows[1]['r']:.2f}, so playing fast or slow doesn't say much about being good."
)

# 5 models
st.header("5. Machine learning")
res = run_models(df, balance, n_test_years)
st.markdown(
    f"Goal: predict made_tournament from AdjOE, AdjDE and AdjTempo. I left out AdjEM and the rank columns because "
    f"they're just rearrangements of the same ratings. I split by year, not randomly, so the models train on older "
    f"seasons and are tested on the newest ones ({', '.join(map(str, res['test_years']))}). That's closer to real use "
    f"and avoids mixing the same season into both sets. Train rows: {res['n_train']:,}, test rows: {res['n_test']:,}. "
    f"Tournament share: {100 * res['train_rate']:.1f}% in train and {100 * res['test_rate']:.1f}% in test."
)
st.markdown(
    "Baseline: Logistic Regression (simple, easy to read). Advanced: Random Forest (can pick up curved and "
    "interacting patterns). Since only about one in five teams makes the tournament, a model that always says "
    "'missed' already gets a high accuracy, so I include that as a reference line and look at precision, recall, F1 and ROC-AUC too."
)
tbl = res["table"]
show_table(tbl.round(3))
best = tbl.drop(index=tbl.index[0])["ROC-AUC"].idxmax()
lr_row, rf_row = tbl.iloc[1], tbl.iloc[2]
ref_acc = tbl.iloc[0]["Accuracy"]
st.markdown(
    f"The always-missed reference gets {ref_acc:.3f} accuracy and finds none of the tournament teams. "
    f"Logistic Regression: accuracy {lr_row['Accuracy']:.3f}, F1 {lr_row['F1']:.3f}, ROC-AUC {lr_row['ROC-AUC']:.3f}. "
    f"Random Forest: accuracy {rf_row['Accuracy']:.3f}, F1 {rf_row['F1']:.3f}, ROC-AUC {rf_row['ROC-AUC']:.3f}. "
    f"By ROC-AUC the better model is {best}. The 'Top-k hit rate' picks the k most likely teams each season "
    f"(k = real number of tournament teams) and checks what share really made it."
)
if abs(rf_row["ROC-AUC"] - lr_row["ROC-AUC"]) < 0.01:
    st.markdown("The two models are within 0.01 ROC-AUC of each other, so the more complicated model isn't buying much here.")

# Fig 6: confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, name in zip(axes, list(res["details"])):
    sns.heatmap(res["details"][name]["cm"], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Missed", "Made"], yticklabels=["Missed", "Made"])
    ax.set_title(name.split(" (")[0])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
fig.tight_layout()
cm_lr, cm_rf = (res["details"][n]["cm"] for n in res["details"])
_te = an.split_by_year(df, n_test_years)[1].copy()
_te["wrong"] = (res["details"][list(res["details"])[0]]["proba"] >= 0.5).astype(int) != _te["made_tournament"]
_band = _te["RankAdjEM"].between(25, 90)
mid_share, mid_base = float(_band[_te["wrong"]].mean()), float(_band.mean())
show_fig(fig, "fig6_confusion_matrices", "Confusion matrices on the test seasons (threshold 0.5).",
         f"Logistic Regression catches {cm_lr[1, 1]} of {cm_lr[1].sum()} real tournament teams and has {cm_lr[0, 1]} false alarms. "
         f"Random Forest catches {cm_rf[1, 1]} of {cm_rf[1].sum()} with {cm_rf[0, 1]} false alarms. "
         f"The mistakes are mostly middle-ranked teams: {mid_share:.0%} of Logistic Regression's errors are teams ranked 25th to 90th "
         f"by AdjEM that season, even though only {mid_base:.0%} of test rows are in that range.")

# Fig 7: ROC curves
fig, ax = plt.subplots(figsize=(5.5, 5))
for name, d in res["details"].items():
    ax.plot(d["fpr"], d["tpr"], label=f"{name.split(' (')[0]} (AUC {tbl.loc[name, 'ROC-AUC']:.3f})")
ax.plot([0, 1], [0, 1], "--", color="gray", label="Random guess")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curves on test seasons")
ax.legend(loc="lower right")
show_fig(fig, "fig7_roc_curves", "ROC curves for both models on the held-out seasons.",
         "The closer a curve hugs the top left corner, the better. Both curves are far above the random guess line, so "
         "ratings alone carry a lot of information about who makes the tournament.")

# Fig 8: feature importance
fig, ax = plt.subplots(figsize=(7, 3.5))
imp = pd.DataFrame({n.split(" (")[0]: d["importance"] for n, d in res["details"].items()})
imp.plot.barh(ax=ax)
ax.set_xlabel("Relative importance (each model sums to 1)")
ax.set_title("Which ratings matter most")
top_feat = imp["Random Forest"].idxmax()
show_fig(fig, "fig8_feature_importance", "Feature importance: absolute standardized coefficients for Logistic Regression, impurity importance for Random Forest.",
         f"Random Forest leans most on {top_feat} ({imp['Random Forest'].max():.2f} of the total). "
         f"AdjTempo gets {imp.loc['AdjTempo', 'Random Forest']:.2f} there and {imp.loc['AdjTempo', 'Logistic Regression']:.2f} in Logistic Regression, "
         "the least in both, which lines up with the EDA where tempo barely differed between the groups.")

st.markdown(
    "Limits: I don't know for sure whether KenPom's ratings in the file include the tournament games themselves, "
    "which could leak information for teams that played in March. Also the model doesn't know about conference "
    "tournament results, injuries, or the committee's own rules, and the test set is only a few seasons."
)

# 6 AI
st.header("6. AI-assisted analysis (LangChain + Gemini)")
st.markdown(
    "I used Google Gemini through LangChain to get a second "
    "opinion on three decisions. The model only sees a short text summary of the data, never the raw table, because LLMs "
    "are bad at big tables and math. Click a button to run it. Nothing is called until you click, and results are kept in "
    "the session so they don't re-run."
)
summary = an.dataset_summary(df, log)
plans = {
    "cleaning": f"Drop seasons {list(log['years_dropped'])} because the tournament label is incomplete, keep all outliers, "
                "turn blank seed into made_tournament = 0.",
    "stats": f"Welch t-test on AdjEM, tournament vs not: t = {tt['t']:.1f}, {p_text(tt['p'])}, diff = {tt['diff']:.1f}.",
    "models": "; ".join(f"{n}: acc {r['Accuracy']:.3f}, F1 {r['F1']:.3f}, AUC {r['ROC-AUC']:.3f}" for n, r in tbl.iloc[1:].iterrows())
              + f". Always-missed accuracy {ref_acc:.3f}.",
}
st.session_state.setdefault("ai_runs", {})
st.session_state.setdefault("ai_eval", {})
for key, task in ai.TASKS.items():
    st.subheader(task["title"])
    prompt_text = ai.render_prompt(key, summary, plans[key])
    with st.expander("Prompt I sent"):
        st.code(st.session_state.get("ai_prompts", {}).get(key, prompt_text), language="text", wrap_lines=True)
    if st.button(f"Ask Gemini: {task['title']}", key=f"btn_{key}"):
        try:
            llm = ai.get_llm()
            with st.spinner("Asking Gemini..."):
                st.session_state["ai_runs"][key] = ai.run_task(llm, key, summary, plans[key])
                st.session_state.setdefault("ai_prompts", {})[key] = prompt_text
        except Exception as e:  # missing key, network, quota
            st.error(f"Couldn't reach the model: {e}")
    if key in st.session_state["ai_runs"]:
        st.markdown("Gemini's answer")
        st.info(st.session_state["ai_runs"][key])
        ev = st.session_state["ai_eval"].setdefault(key, {"decision": "Accepted", "critique": "", "justification": ""})
        ev["decision"] = st.radio("My decision", ["Accepted", "Modified", "Rejected"], key=f"dec_{key}",
                                  index=["Accepted", "Modified", "Rejected"].index(ev["decision"]), horizontal=True)
        ev["critique"] = st.text_area("My critical evaluation of the answer", ev["critique"], key=f"crit_{key}")
        ev["justification"] = st.text_area("Why I made that decision", ev["justification"], key=f"just_{key}")

if st.session_state["ai_runs"]:
    log_out = [{"task": k, "prompt": st.session_state.get("ai_prompts", {}).get(k, ai.render_prompt(k, summary, plans[k])), "response": r,
                **st.session_state["ai_eval"].get(k, {})} for k, r in st.session_state["ai_runs"].items()]
    st.download_button("Download AI interaction log (JSON)", json.dumps(log_out, indent=2), "ai_interaction_log.json")

# 7 conclusions
st.header("7. Conclusions")
st.markdown(
    f"Tournament teams are clearly better by the numbers. The average AdjEM is {tt['mean_made']:.1f} for teams that made it "
    f"and {tt['mean_missed']:.1f} for teams that didn't ({p_text(tt['p'])}), and the gap comes from both offense and defense, not tempo."
)
st.markdown(
    f"Using only AdjOE, AdjDE and AdjTempo, my best model ({best}) reaches ROC-AUC {tbl.loc[best, 'ROC-AUC']:.3f} on seasons it "
    f"never saw. Accuracy by itself is misleading here since always guessing 'missed' already gets {ref_acc:.3f}. "
    + ("The Random Forest did beat the simple baseline, so the extra complexity paid off a little."
       if rf_row["ROC-AUC"] > lr_row["ROC-AUC"] + 0.005 else
       "The Random Forest did not beat the simple Logistic Regression baseline, so for this problem the simple model is just as good or better.")
)
st.markdown(
    "What I'd do next: add conference and tournament-result info, check whether the ratings include March games, "
    "and try predicting the seed itself."
)
st.caption(f"Data: {SOURCE_URL}. Code: src/analysis.py, src/ai.py, src/app.py.")
