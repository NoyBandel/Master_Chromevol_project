#!/usr/bin/env python3
"""Stage 2: continuous or categorical family characteristics × ChromEvol outcomes.

Run from the repository root (preserves source_code imports):
  python -m source_code.analysis.characteristics_analysis.analyze_characteristic_associations --characteristic-type continuous
  python -m source_code.analysis.characteristics_analysis.analyze_characteristic_associations --characteristic-type categorical

Reads only validated Stage 1 tables; does not regenerate or alter Stage 1.
Continuous primary inference: two-sided label-permutation test of difference in means.
Categorical primary inference: two-sided Fisher exact test of a 2x2 table.
Effect CI: within-group (stratified) bootstrap percentile interval.
Secondary effect: Firth bias-reduced univariate logistic odds ratio (optional).

Continuous all_95 is optional and never pooled with filtered; Ignore is
excluded from H0/H1 comparisons and Q2/Q3 are restricted to H1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import fisher_exact
from scipy.stats.contingency import odds_ratio

from source_code import constants as core
from source_code.logger import log_run

COHORTS = ("filtered", "all_95")
TRANSITIONS = ("dupl", "gain", "loss")
QUESTIONS = {
    "presence": ("dependence", ("H0", "H1")),
    "form": ("function", ("linear", "exponential")),
    "direction": ("direction", ("negative", "positive")),
}
# Add one registry entry when adding another continuous family-level characteristic
# to the Stage 1 characteristics table. No statistical functions need to change.
CHARACTERISTICS = {
    "annuality": {"column": "annuality", "label": "Annual species (%)", "unit": "percentage points", "scale": 10.0},
    "woodiness": {"column": "woodiness", "label": "Woody species (%)", "unit": "percentage points", "scale": 10.0},
}
SPARSE_GROUP_N = 5   # diagnostic flag only, not a test selection threshold


def stable_seed(seed: int, *parts: str) -> int:
    digest = hashlib.sha256((str(seed) + ":" + ":".join(parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def load_unique_csv(path: Path, required: tuple[str, ...]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing Stage 1 file: {path}. Run Stage 1 first.")
    data = pd.read_csv(path)
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    data["family"] = data["family"].astype("string").str.strip().str.casefold()
    if data["family"].isna().any() or data["family"].eq("").any() or data["family"].duplicated().any():
        raise ValueError(f"{path}: invalid or duplicate family identifiers")
    return data


def load_data(stage1: Path, cohort: str, transition: str, traits: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    path = stage1 / "inference_by_cohort" / cohort / f"{transition}_inference.csv"
    inference = load_unique_csv(path, ("family", "dependence", "function", "direction", "cohort", "transition"))
    if not inference["cohort"].astype(str).eq(cohort).all() or not inference["transition"].astype(str).eq(transition).all():
        raise ValueError(f"Cohort/transition mismatch in {path}")
    expected = 95 if cohort == "all_95" else {"dupl": 60, "gain": 29, "loss": 51}[transition]
    if len(inference) != expected:
        raise ValueError(f"Unexpected row count in {path}: {len(inference)} != {expected}")
    if cohort == "filtered" and inference["family"].eq("meliaceae").any():
        raise ValueError("Meliaceae appeared in a filtered Stage 1 inference table")
    # The H1 classification must be consistent with function and direction.
    h1 = inference["dependence"].eq("H1").fillna(False)
    h0 = inference["dependence"].eq("H0").fillna(False)
    if not inference.loc[h1, "function"].isin(QUESTIONS["form"][1]).all():
        raise ValueError(f"Missing/invalid H1 function: {path}")
    if not inference.loc[h1, "direction"].isin(QUESTIONS["direction"][1]).all():
        raise ValueError(f"Missing/invalid H1 direction: {path}")
    if inference.loc[h0, "function"].notna().any() or inference.loc[h0, "direction"].notna().any():
        raise ValueError(f"H0 must not have a dependence form/direction: {path}")
    data = inference.merge(traits[["family", *columns]], on="family", how="left", validate="one_to_one", indicator=True)
    if not data["_merge"].eq("both").all():
        raise ValueError(f"Missing family-level characteristics in {path}: {data.loc[data['_merge'] != 'both', 'family'].tolist()}")
    return data.drop(columns="_merge")


def exact_or_monte_carlo_permutation(x0: np.ndarray, x1: np.ndarray, draws: int, rng: np.random.Generator, exact_limit: int) -> tuple[float, str, int]:
    """Test statistic: mean(group2)-mean(group1); two-sided absolute statistic.

    For exact enumeration, use p = extreme / total.
    For random label permutations, use add-one p = (extreme+1)/(draws+1).
    """
    a, b = len(x0), len(x1)
    combined = np.concatenate([x0, x1])
    observed = float(x1.mean() - x0.mean())
    n_total = len(combined)
    grand_total = float(combined.sum())
    threshold = abs(observed) - (1e-10 * max(1.0, abs(observed)))
    count_combinations = math.comb(n_total, a)
    extreme = 0
    if count_combinations <= exact_limit:
        # Test retains original group sizes; enumerate allocations to group 1.
        for ids in combinations(range(n_total), a):
            first = float(combined[list(ids)].sum())
            difference = (grand_total - first) / b - first / a
            extreme += abs(difference) >= threshold
        return float(extreme / count_combinations), "exact_permutation", count_combinations
    # Chunked permutations avoid extremely large intermediate matrices.
    completed = 0
    while completed < draws:
        batch = min(512, draws - completed)
        # random permutations by ranking independent uniform draws
        ranks = np.argpartition(rng.random((batch, n_total)), kth=a-1, axis=1)[:, :a]
        sums = combined[ranks].sum(axis=1)
        differences = (grand_total - sums) / b - sums / a
        extreme += int(np.count_nonzero(np.abs(differences) >= threshold))
        completed += batch
    return float((extreme + 1) / (draws + 1)), "monte_carlo_permutation", draws


def stratified_bootstrap_ci(x0: np.ndarray, x1: np.ndarray, draws: int, rng: np.random.Generator) -> tuple[float, float]:
    if len(x0) < 2 or len(x1) < 2:
        return np.nan, np.nan
    differences = np.empty(draws)
    for start in range(0, draws, 1024):
        n = min(1024, draws - start)
        samples0 = x0[rng.integers(0, len(x0), size=(n, len(x0)))].mean(axis=1)
        samples1 = x1[rng.integers(0, len(x1), size=(n, len(x1)))].mean(axis=1)
        differences[start:start+n] = samples1 - samples0
    return tuple(map(float, np.quantile(differences, [.025, .975])))


def firth_logistic(x0: np.ndarray, x1: np.ndarray, scale: float) -> dict[str, object]:
    """Jeffreys-prior Firth logistic likelihood; OR per `scale` predictor units.

    Confidence interval is approximate Wald, computed using inverse expected
    information at the Firth estimate; it is *not* a profile-likelihood CI.
    No secondary logistic p-values are reported.
    """
    xx = np.concatenate([x0, x1]) / scale
    yy = np.concatenate([np.zeros(len(x0)), np.ones(len(x1))])
    center = float(xx.mean())
    design = np.column_stack([np.ones(len(xx)), xx - center])
    out = {"firth_or": np.nan, "firth_ci_low": np.nan, "firth_ci_high": np.nan, "firth_status": "not_estimated"}
    if len(x0) < 2 or len(x1) < 2 or not np.isfinite(xx).all() or np.ptp(xx) < 1e-12:
        out["firth_status"] = "insufficient_groups_or_predictor_variation"
        return out

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = design @ beta
        p = expit(eta)
        weight = np.clip(p * (1 - p), 1e-12, None)
        info = design.T @ (weight[:, None] * design)
        sign, logdet = np.linalg.slogdet(info)
        if sign <= 0:
            return 1e100, np.zeros(2)
        ll = float(np.dot(yy, eta) - np.logaddexp(0, eta).sum() + .5 * logdet)
        inverse = np.linalg.inv(info)
        leverage = weight * np.einsum("ij,jk,ik->i", design, inverse, design)
        score = design.T @ (yy - p + leverage * (.5 - p))
        return -ll, -score

    start = np.array([math.log((len(x1) + .5) / (len(x0) + .5)), 0.0])
    try:
        fit = minimize(objective, start, jac=True, method="BFGS", options={"gtol": 1e-8, "maxiter": 1000})
        beta = fit.x
        gradient = objective(beta)[1]
        if not np.all(np.isfinite(beta)) or np.max(np.abs(gradient)) > 1e-5:
            out["firth_status"] = "optimization_not_converged"
            return out
        p = expit(design @ beta)
        info = design.T @ ((p * (1 - p))[:, None] * design)
        se = float(np.sqrt(np.linalg.inv(info)[1, 1]))
        if not np.isfinite(se):
            out["firth_status"] = "invalid_information"
            return out
        out.update({
            "firth_or": float(np.exp(np.clip(beta[1], -700, 700))),
            "firth_ci_low": float(np.exp(np.clip(beta[1] - 1.96 * se, -700, 700))),
            "firth_ci_high": float(np.exp(np.clip(beta[1] + 1.96 * se, -700, 700))),
            "firth_status": "ok_approximate_wald_ci" if fit.success else "ok_gradient_checked_approximate_wald_ci",
        })
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, OverflowError) as exc:
        out["firth_status"] = f"numerical_failure:{type(exc).__name__}"
    return out


def bh_adjust(p_values: pd.Series) -> pd.Series:
    """Benjamini-Hochberg within a prespecified family of nonmissing p-values."""
    valid = p_values.dropna()
    adjusted = pd.Series(np.nan, index=p_values.index, dtype=float)
    if valid.empty:
        return adjusted
    order = np.argsort(valid.to_numpy(), kind="stable")
    sorted_p = valid.to_numpy()[order]
    n = len(sorted_p)
    sorted_q = np.minimum.accumulate((sorted_p * n / np.arange(1, n+1))[::-1])[::-1]
    adjusted.loc[valid.index[order]] = np.clip(sorted_q, 0, 1)
    return adjusted


def analyze_pair(data: pd.DataFrame, cohort: str, transition: str, question: str, char: str, config: dict, permutations: int, bootstraps: int, exact_limit: int, seed: int, do_firth: bool) -> tuple[dict, pd.DataFrame]:
    outcome_col, groups = QUESTIONS[question]
    eligible = data.loc[data[outcome_col].isin(groups), ["family", outcome_col, config["column"]]].copy()
    eligible[config["column"]] = pd.to_numeric(eligible[config["column"]], errors="coerce")
    missing_n = int(eligible[config["column"]].isna().sum())
    complete = eligible.dropna(subset=[config["column"]]).copy()
    x0 = complete.loc[complete[outcome_col].eq(groups[0]), config["column"]].to_numpy(dtype=float)
    x1 = complete.loc[complete[outcome_col].eq(groups[1]), config["column"]].to_numpy(dtype=float)
    if not np.isfinite(complete[config["column"]]).all():
        raise ValueError(f"Nonfinite characteristic values for {cohort}/{transition}/{question}/{char}")
    base = {
        "cohort": cohort, "transition": transition, "question": question,
        "characteristic": char, "group_1": groups[0], "group_2": groups[1],
        "n_outcome_classified": len(eligible), "n_complete": len(complete), "n_missing_characteristic": missing_n,
        "n_group_1": len(x0), "n_group_2": len(x1),
        "mean_group_1": float(np.mean(x0)) if len(x0) else np.nan,
        "mean_group_2": float(np.mean(x1)) if len(x1) else np.nan,
        "median_group_1": float(np.median(x0)) if len(x0) else np.nan,
        "median_group_2": float(np.median(x1)) if len(x1) else np.nan,
        "mean_difference_group_2_minus_1": np.nan,
        "ci_low": np.nan, "ci_high": np.nan,
        "p_permutation": np.nan, "permutation_method": "not_tested", "n_permutations": 0,
        "status": "not_tested", "sparse_group": bool(min(len(x0), len(x1)) < SPARSE_GROUP_N),
        "firth_or": np.nan, "firth_ci_low": np.nan, "firth_ci_high": np.nan,
        "firth_status": "disabled" if not do_firth else "not_estimated",
    }
    complete = complete.rename(columns={outcome_col: "outcome", config["column"]: "value"})
    complete["cohort"] = cohort
    complete["transition"] = transition
    complete["question"] = question
    complete["characteristic"] = char
    complete = complete[["cohort", "transition", "question", "characteristic", "family", "outcome", "value"]]
    if not len(x0) or not len(x1):
        base["status"] = "single_group"
        return base, complete
    if np.ptp(np.concatenate([x0, x1])) < 1e-12:
        base["status"] = "constant_predictor"
        return base, complete
    base["status"] = "sparse_group_caution" if base["sparse_group"] else "estimated"
    base["mean_difference_group_2_minus_1"] = float(x1.mean() - x0.mean())
    p_rng = np.random.default_rng(stable_seed(seed, cohort, transition, question, char, "permutation"))
    b_rng = np.random.default_rng(stable_seed(seed, cohort, transition, question, char, "bootstrap"))
    p, method, used = exact_or_monte_carlo_permutation(x0, x1, permutations, p_rng, exact_limit)
    lo, hi = stratified_bootstrap_ci(x0, x1, bootstraps, b_rng)
    base.update({"p_permutation": p, "permutation_method": method, "n_permutations": used, "ci_low": lo, "ci_high": hi})
    if do_firth:
        base.update(firth_logistic(x0, x1, float(config["scale"])))
    return base, complete


def save_comparison_plots(points: pd.DataFrame, results: pd.DataFrame, destination: Path, characteristics: dict) -> list[Path]:
    files: list[Path] = []
    rng = np.random.default_rng(9345)
    for cohort in [c for c in COHORTS if c in set(results.cohort)]:
        for char, conf in characteristics.items():
            fig, axes = plt.subplots(3, 3, figsize=(14, 12), sharey=False, constrained_layout=True)
            for i, transition in enumerate(TRANSITIONS):
                for j, question in enumerate(QUESTIONS):
                    ax = axes[i, j]
                    summary = results.loc[(results.cohort == cohort) & (results.transition == transition) & (results.question == question) & (results.characteristic == char)].iloc[0]
                    block = points[(points.cohort == cohort) & (points.transition == transition) & (points.question == question) & (points.characteristic == char)]
                    _, groups = QUESTIONS[question]
                    for k, group in enumerate(groups):
                        vals = block.loc[block.outcome == group, "value"].to_numpy(dtype=float)
                        if vals.size:
                            x = k + rng.uniform(-.12, .12, vals.size)
                            ax.scatter(x, vals, color=("#6A6A6A", "#16857C")[k], alpha=.7, s=21, zorder=3)
                            ax.hlines(np.mean(vals), k-.19, k+.19, colors="black", linewidth=2.1, zorder=4)
                        ax.text(k, 1.025, f"n={len(vals)}", transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
                    ax.set_xticks([0, 1], groups)
                    ax.set_xlim(-.45, 1.45)
                    if j == 0:
                        ax.set_ylabel(f"{transition.capitalize()}\n{conf['label']}")
                    if i == 0:
                        ax.set_title(question.capitalize())
                    if np.isfinite(summary.p_permutation):
                        qstr = "NA" if not np.isfinite(summary.q_bh) else f"{summary.q_bh:.3g}"
                        ax.text(.5, .98, f"perm. p={summary.p_permutation:.3g}; BH q={qstr}", transform=ax.transAxes, va="top", ha="center", fontsize=8)
                    ax.grid(axis="y", alpha=.15)
            fig.suptitle(f"{char.capitalize()} by ChromEvol outcome | {cohort} {'(exploratory)' if cohort == 'all_95' else '(primary)'}\nPoints = families; black bars = group means; p = two-sided permutation")
            path = destination / f"{char}_association_{cohort}.png"
            fig.savefig(path, dpi=200)
            plt.close(fig)
            files.append(path)
            # Consistent effect-size summary across the nine comparisons.
            s = results[(results.cohort == cohort) & (results.characteristic == char)].copy()
            s["label"] = s["transition"].str.capitalize() + " — " + s["question"].str.capitalize()
            fig, ax = plt.subplots(figsize=(8.5, 5.3), constrained_layout=True)
            valid = s[s["mean_difference_group_2_minus_1"].notna()]
            y = np.arange(len(valid))
            v = valid["mean_difference_group_2_minus_1"].to_numpy(dtype=float)
            low = valid["ci_low"].to_numpy(dtype=float)
            high = valid["ci_high"].to_numpy(dtype=float)
            ok = np.isfinite(low) & np.isfinite(high)
            ax.scatter(v, y, color="#16857C", zorder=3)
            if ok.any():
                ax.errorbar(v[ok], y[ok], xerr=[v[ok]-low[ok], high[ok]-v[ok]], fmt="none", ecolor="#555555", capsize=3, zorder=2)
            ax.axvline(0, color="#888888", ls="--", lw=1)
            ax.set_yticks(y, valid["label"].tolist())
            ax.invert_yaxis()
            ax.set_xlabel(f"Mean difference (group 2 − group 1), {conf['unit']}\n95% stratified bootstrap percentile intervals")
            ax.set_title(f"{char.capitalize()} associations | {cohort}")
            ax.grid(axis="x", alpha=.16)
            path = destination / f"{char}_mean_differences_{cohort}.png"
            fig.savefig(path, dpi=200)
            plt.close(fig)
            files.append(path)
    return files


def write_report(path: Path, results: pd.DataFrame, seed: int, draws: int, bootstraps: int) -> None:
    lines = ["STAGE 2 — FAMILY CHARACTERISTICS × CHROMEVOL BINARY OUTCOMES", "=" * 74, "",
             "Primary: two-sided difference-in-means label-permutation test.",
             "Effect: group 2 mean minus group 1 mean; 95% stratified bootstrap percentile CI.",
             "Optional secondary: univariate Firth logistic OR with approximate Wald CI.",
             "Filtered is primary; all_95 is exploratory and overlaps with filtered.",
             "Ignore excluded from presence; form/direction assessed only within H1.",
             f"RNG seed={seed}; requested Monte Carlo permutations={draws}; bootstrap draws={bootstraps}.",
             "BH-FDR is applied separately within each cohort across all tested characteristics × transitions × questions.",
             "All p-values are descriptive/exploratory with respect to phylogenetic dependence.",
             "Mean-difference bootstrap intervals can be unreliable with very small groups.", ""]
    for cohort in [c for c in COHORTS if c in set(results.cohort)]:
        lines.extend([f"COHORT: {cohort}", "-" * 74])
        block = results[results.cohort == cohort]
        for transition in TRANSITIONS:
            lines.append(f"  {transition.upper()}")
            for question in QUESTIONS:
                for row in block[(block.transition == transition) & (block.question == question)].itertuples():
                    def val(v):
                        return "NA" if not np.isfinite(v) else f"{v:.4g}"
                    lines.append(f"    {question:9s} {row.characteristic:10s} {row.group_1}={row.n_group_1}, {row.group_2}={row.n_group_2}; "
                                 f"mean difference={val(row.mean_difference_group_2_minus_1)} "
                                 f"[95% CI {val(row.ci_low)}, {val(row.ci_high)}]; "
                                 f"p={val(row.p_permutation)}, q={val(row.q_bh)}; {row.status}; "
                                 f"Firth OR={val(row.firth_or)}")
        lines.append("")
    lines.extend(["INTERPRETATION", "-" * 74,
                  "1. Do not interpret the sign of mean difference without reading group_1/group_2.",
                  "2. Exploratory all_95 and filtered analyses are nonindependent; neither replicates the other.",
                  "3. Label permutations assume exchangeability of families under the null; they do not correct for phylogeny.",
                  "4. Models/classes and informative-filter decisions are outcomes of an inference pipeline, not ground truth.",
                  "5. No adjusted/covariate or continuous-outcome associations are included.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")



def load_categorical_characteristics(path: Path, column: str) -> pd.DataFrame:
    """Load audited family-level categorical labels; no NCBI calls at this stage."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing categorical input: {path}. Run clade assembly first.")
    df = load_unique_csv(path, ("family", column))
    df[column] = df[column].astype("string").str.strip().str.casefold()
    if len(df) != 95:
        raise ValueError(f"Expected 95 master family classifications; found {len(df)}")
    return df


def categorical_pair(data: pd.DataFrame, transition: str, question: str, column: str,
                     categories: tuple[str, str]) -> tuple[dict, pd.DataFrame]:
    outcome_col, groups = QUESTIONS[question]
    eligible = data.loc[data[outcome_col].isin(groups), ["family", outcome_col, column]].copy()
    observed = eligible[column].fillna("unresolved")
    allowed = list(categories)
    table = pd.crosstab(observed, eligible[outcome_col]).reindex(index=allowed, columns=list(groups), fill_value=0)
    # Fisher's OR is: odds of outcome group_2 in category_1 / same odds in category_2.
    a = int(table.loc[categories[0], groups[1]])
    b = int(table.loc[categories[0], groups[0]])
    c = int(table.loc[categories[1], groups[1]])
    d = int(table.loc[categories[1], groups[0]])
    counts = np.array([[a, b], [c, d]], dtype=int)
    n1, n2 = a+b, c+d
    r = dict(cohort="filtered", transition=transition, question=question,
             characteristic=column, category_1=categories[0], category_2=categories[1],
             group_1=groups[0], group_2=groups[1],
             category_1_group_1=b, category_1_group_2=a,
             category_2_group_1=d, category_2_group_2=c,
             n_category_1=n1, n_category_2=n2, n_included=n1+n2,
             n_excluded_nonbinary=int(len(eligible)-n1-n2),
             n_outcome_classified=len(eligible),
             pct_group_2_category_1=100*a/n1 if n1 else np.nan,
             pct_group_2_category_2=100*c/n2 if n2 else np.nan,
             risk_difference_pp=(100*a/n1-100*c/n2) if n1 and n2 else np.nan,
             odds_ratio_conditional=np.nan, or_ci_low=np.nan, or_ci_high=np.nan,
             p_fisher_two_sided=np.nan, q_bh=np.nan, status="not_estimable", sparse_cell=bool((counts < 5).any()))
    if n1 == 0 or n2 == 0 or (a+c)==0 or (b+d)==0:
        r["status"] = "absent_category_or_outcome"
    else:
        r["p_fisher_two_sided"] = float(fisher_exact(counts, alternative="two-sided").pvalue)
        odds = odds_ratio(counts, kind="conditional")
        ci = odds.confidence_interval(confidence_level=.95)
        r.update(odds_ratio_conditional=float(odds.statistic), or_ci_low=float(ci.low),
                 or_ci_high=float(ci.high), status="sparse_cells_caution" if r["sparse_cell"] else "estimated")
    observations = eligible.rename(columns={outcome_col: "outcome", column: "category"})
    observations.insert(0, "question", question)
    observations.insert(0, "transition", transition)
    observations["included_binary"] = observations.category.isin(categories)
    return r, observations


def categorical_figures(results: pd.DataFrame, observations: pd.DataFrame, out: Path,
                        categories: tuple[str, str], column: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    titles = {"presence": "Q1 — Presence", "form": "Q2 — Functional form", "direction": "Q3 — Direction"}
    labels = {"dupl": "Duplication", "gain": "Gain", "loss": "Loss"}
    colors = {categories[0]: "#16857C", categories[1]: "#777777"}
    for question in QUESTIONS:
        sub = results[results.question == question]
        fig, ax = plt.subplots(figsize=(7.6, 4.3), constrained_layout=True)
        x = np.arange(3)
        width = .35
        for j, cat in enumerate(categories):
            key = f"pct_group_2_category_{j+1}"
            vals = [float(sub.loc[sub.transition.eq(t), key].iloc[0]) for t in TRANSITIONS]
            bars = ax.bar(x + (j-.5)*width, vals, width, color=colors[cat], label=cat.capitalize())
            for rect, tr in zip(bars, TRANSITIONS):
                row = sub.loc[sub.transition.eq(tr)].iloc[0]
                n = int(row[f"n_category_{j+1}"])
                if n:
                    ax.text(rect.get_x()+rect.get_width()/2, rect.get_height()+1, f"n={n}", ha="center", fontsize=9)
        ax.set_ylim(0, 112)
        ax.set_xticks(x, [labels[t] for t in TRANSITIONS])
        ax.set_ylabel(f"Families assigned to {QUESTIONS[question][1][1]} (%)")
        ax.set_title(f"{titles[question]} | {categories[0]} vs {categories[1]}")
        ax.legend(frameon=False, ncol=2)
        ax.grid(axis="y", alpha=.15)
        fig.savefig(out/f"{column}_{question}_group2_percentages.png", dpi=200)
        plt.close(fig)

    # Per-question OR forest plots (conditional OR, exact conditional 95% CI).
    for question in QUESTIONS:
        sub = results[results.question.eq(question)].set_index("transition").loc[list(TRANSITIONS)].reset_index()
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        for y, row in enumerate(sub.itertuples(index=False)):
            o, lo, hi = row.odds_ratio_conditional, row.or_ci_low, row.or_ci_high
            if not np.isfinite(o) or o <= 0:
                ax.text(.03, y, "OR not finite; see counts", transform=ax.get_yaxis_transform(), fontsize=9, va="center")
                continue
            ax.scatter(o, y, color="#16857C", zorder=4)
            if np.isfinite(lo) and np.isfinite(hi) and lo > 0 and hi >= o:
                ax.plot([lo, hi], [y, y], color="#555555", lw=1.7)
        ax.axvline(1, ls="--", color="#888888")
        ax.set_xscale("log")
        ax.set_yticks(range(3), [labels[t] for t in TRANSITIONS])
        ax.invert_yaxis()
        ax.set_xlabel(f"Conditional odds ratio: {categories[0]} / {categories[1]}\nExact conditional 95% CI (when finite)")
        ax.set_title(titles[question])
        ax.grid(axis="x", alpha=.13)
        fig.savefig(out/f"{column}_{question}_odds_ratios.png", dpi=200)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True, sharey=True)
    for ax, question in zip(axes, QUESTIONS):
        sub = results[results.question.eq(question)]
        x = np.arange(3)
        for j, cat in enumerate(categories):
            vals = [float(sub.loc[sub.transition.eq(t), f"pct_group_2_category_{j+1}"].iloc[0]) for t in TRANSITIONS]
            ax.bar(x+(j-.5)*.35, vals, width=.35, color=colors[cat], label=cat.capitalize())
        ax.set_xticks(x, [labels[t] for t in TRANSITIONS], rotation=15)
        ax.set_title(titles[question])
        ax.grid(axis="y", alpha=.12)
    axes[0].set_ylabel("Families in outcome group 2 (%)")
    axes[0].legend(frameon=False)
    fig.suptitle(f"{column}: ChromEvol outcome composition among informative families")
    fig.savefig(out/f"{column}_outcomes_integrated.png", dpi=200)
    plt.close(fig)


def run_categorical(args: argparse.Namespace, stage1: Path, output: Path) -> None:
    df = load_categorical_characteristics(args.categorical_file, args.categorical_column)
    # Guard against accidentally reusing an unaudited taxonomy file.
    # Applied only to the dedicated angiosperm-clade analysis; the generic
    # categorical workflow remains available for other predictors.
    if args.categorical_column == "angiosperm_clade" and args.category_1.casefold() == "monocot" and args.category_2.casefold() == "eudicot":
        expect = {"monocot": 12, "eudicot": 74, "other_angiosperm": 5, "gymnosperm": 4, "unresolved": 0}
        got = df[args.categorical_column].value_counts().to_dict()
        if any(int(got.get(k, 0)) != v for k, v in expect.items()):
            raise ValueError(f"The clade-classification CSV is stale or unaudited: {got}; expected {expect}. Rerun the taxonomy assembly script with reviewed overrides.")
    cats = (args.category_1.casefold(), args.category_2.casefold())
    if cats[0] == cats[1]:
        raise ValueError("--category-1 and --category-2 must differ")
    seen = set(df[args.categorical_column].dropna())
    if not set(cats).issubset(seen):
        raise ValueError(f"Requested categories {cats} not both present in {args.categorical_file}. Found {sorted(seen)}")
    results, points = [], []
    for transition in TRANSITIONS:
        data = load_data(stage1, "filtered", transition, df, [args.categorical_column])
        if args.categorical_column == "angiosperm_clade" and args.category_1.casefold() == "monocot" and args.category_2.casefold() == "eudicot":
            target_counts = {"dupl": (7, 52, 1), "gain": (6, 23, 0), "loss": (6, 45, 0)}
            target = target_counts[transition]
            values = data[args.categorical_column].value_counts()
            got = tuple(int(values.get(c, 0)) for c in ("monocot", "eudicot", "other_angiosperm"))
            if got != target or data[args.categorical_column].isin(["gymnosperm", "unresolved"]).any():
                raise ValueError(f"Unexpected {transition} clade counts: {got}; expected {target}. Check family join and taxonomy CSV.")
        for question in QUESTIONS:
            row, obs = categorical_pair(data, transition, question, args.categorical_column, cats)
            results.append(row)
            points.append(obs)
    result = pd.DataFrame(results)
    result["q_bh"] = bh_adjust(result.p_fisher_two_sided)
    points = pd.concat(points, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output/"associations_filtered.csv", index=False)
    points.to_csv(output/"association_observations.csv", index=False)
    lines = ["CATEGORICAL FAMILY CHARACTERISTICS × CHROMEVOL OUTCOMES", "="*70,
             f"Categories: {cats[0]} versus {cats[1]}",
             "Primary: two-sided Fisher exact test; 9 tests total, BH-FDR adjusted across nonmissing p values.",
             "Effect: category 1 / category 2 conditional odds ratio for group 2 versus group 1.",
             "CI: exact conditional 95% CI for conditional odds ratio (not multiple-test adjusted).",
             "Q1: H1 vs H0; Q2: Exponential vs Linear; Q3: Positive vs Negative; Q2/Q3 only H1.",
             "Other angiosperms, gymnosperms, and unresolved labels are excluded from binary analysis; all exclusions counted.",
             "Small cells, zero cells, phylogeny and model informativeness limit interpretation.", ""]
    for row in result.itertuples():
        lines.append(f"{row.transition:5s} {row.question:9s} {cats[0]}: [{row.category_1_group_1},{row.category_1_group_2}], "
                     f"{cats[1]}: [{row.category_2_group_1},{row.category_2_group_2}], "
                     f"OR={row.odds_ratio_conditional:.4g}, p={row.p_fisher_two_sided:.4g}, "
                     f"BH q={row.q_bh:.4g}; {row.status}")
    (output/"statistical_associations_summary.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    (output/"analysis_manifest.json").write_text(json.dumps({
        "characteristic_type": "categorical", "categorical_source": str(args.categorical_file),
        "category_column": args.categorical_column, "categories": cats,
        "stage1": str(stage1), "cohorts": ["filtered"], "n_tests": 9,
        "test": "two-sided fisher exact", "ci": "conditional odds ratio exact conditional CI",
        "multiple_testing": "BH across 9 filtered comparisons, excluding non-estimable tests",
    }, indent=2), encoding="utf-8")
    if not args.no_plots:
        categorical_figures(result, points, output/"figures", cats, args.categorical_column)
    print(f"\nCATEGORICAL Q1–Q3: {len(result)} comparisons (filtered only)")
    print(result[["transition", "question", "n_category_1", "n_category_2", "n_excluded_nonbinary", "odds_ratio_conditional", "p_fisher_two_sided", "q_bh", "status"]].to_string(index=False))
    print(f"\nSaved: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--characteristic-type", choices=("continuous", "categorical"), default="continuous")
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=["filtered"], help="Continuous analyses only; default: filtered primary population")
    parser.add_argument("--categorical-file", type=Path, default=core.ANALYSIS_DIR / "family_characteristics/angiosperm_clades/family_clade_classification.csv")
    parser.add_argument("--categorical-column", default="angiosperm_clade")
    parser.add_argument("--category-1", default="monocot")
    parser.add_argument("--category-2", default="eudicot")
    parser.add_argument("--stage1", type=Path, default=core.ANALYSIS_DIR / "family_characteristics/association_analysis/stage1")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--characteristics", nargs="+", choices=tuple(CHARACTERISTICS), default=list(CHARACTERISTICS))
    parser.add_argument("--permutations", type=int, default=9999)
    parser.add_argument("--bootstraps", type=int, default=2000)
    parser.add_argument("--exact-limit", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--no-firth", action="store_true", help="Skip secondary Firth logistic estimation")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = core.ANALYSIS_DIR / ("family_characteristics/association_analysis/stage2" if args.characteristic_type == "continuous" else "family_characteristics/association_analysis/stage2_categorical_clades")
    if args.characteristic_type == "categorical":
        if args.cohorts != ["filtered"]:
            parser.error("Categorical Q1–Q3 currently supports filtered subsets only")
        run_categorical(args, args.stage1, args.output)
        return
    if args.permutations < 100 or args.bootstraps < 100 or args.exact_limit < 0:
        parser.error("permutations and bootstraps must be >=100; exact-limit >=0")
    selected = {c: CHARACTERISTICS[c] for c in args.characteristics}
    if len(set(selected)) != len(args.characteristics):
        parser.error("Duplicate characteristics requested")
    stage1 = args.stage1
    traits_path = stage1 / "family_characteristics_all_95.csv"
    cols = [meta["column"] for meta in selected.values()]
    traits = load_unique_csv(traits_path, ("family", *cols))
    if len(traits) != 95:
        raise ValueError(f"Stage 1 characteristics should have 95 rows, found {len(traits)}")
    for char, meta in selected.items():
        values = pd.to_numeric(traits[meta["column"]], errors="coerce")
        if np.isinf(values).any():
            raise ValueError(f"Infinite values in characteristic {char}")
        if char in ("annuality", "woodiness") and values.notna().any() and not values.dropna().between(0, 100).all():
            raise ValueError(f"{char} percentage outside 0–100")

    # Cross-check the Stage 1 group counts before performing inferential tests.
    balance_path = stage1 / "outcome_balance.csv"
    if not balance_path.is_file():
        raise FileNotFoundError(f"Missing Stage 1 outcome balance: {balance_path}")
    balance = pd.read_csv(balance_path)
    required_balance = {"cohort", "transition", "question", "group", "n"}
    if not required_balance.issubset(balance.columns):
        raise ValueError(f"Stage 1 outcome balance is missing columns: {sorted(required_balance-set(balance.columns))}")
    results, observations = [], []
    sources = [traits_path, balance_path]
    for cohort in args.cohorts:
        for transition in TRANSITIONS:
            data = load_data(stage1, cohort, transition, traits, cols)
            sources.append(stage1 / "inference_by_cohort" / cohort / f"{transition}_inference.csv")
            for question, (outcome, groups) in QUESTIONS.items():
                for group in groups:
                    observed = int(data[outcome].eq(group).sum())
                    match = balance.loc[(balance.cohort == cohort) & (balance.transition == transition)
                                        & (balance.question == question) & (balance.group == group), "n"]
                    if len(match) != 1 or pd.isna(match.iloc[0]) or int(match.iloc[0]) != observed:
                        raise ValueError(f"Stage 1 balance mismatch: {cohort}/{transition}/{question}/{group}: "
                                         f"inference={observed}, summary={match.tolist()}")
                for char, meta in selected.items():
                    row, points = analyze_pair(data, cohort, transition, question, char, meta,
                                               args.permutations, args.bootstraps, args.exact_limit, args.seed,
                                               do_firth=not args.no_firth)
                    results.append(row)
                    observations.append(points)
    result = pd.DataFrame(results)
    # Scope is cohort-level; all_95 is exploratory, filtered is primary.
    result["q_bh"] = np.nan
    for cohort in args.cohorts:
        ids = result.index[result.cohort.eq(cohort)]
        result.loc[ids, "q_bh"] = bh_adjust(result.loc[ids, "p_permutation"])
    result["population_role"] = result.cohort.map({"filtered": "primary", "all_95": "exploratory"})
    points = pd.concat(observations, ignore_index=True)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    paths = []
    for cohort in args.cohorts:
        path = output / f"associations_{cohort}.csv"
        result[result.cohort.eq(cohort)].to_csv(path, index=False)
        paths.append(path)
    path = output / "associations_all_results.csv"
    result.to_csv(path, index=False)
    paths.append(path)
    path = output / "association_plotting_points.csv"
    points.to_csv(path, index=False)
    paths.append(path)
    if not args.no_plots:
        paths.extend(save_comparison_plots(points, result, figures, selected))
    report = output / "statistical_associations_summary.txt"
    write_report(report, result, args.seed, args.permutations, args.bootstraps)
    paths.append(report)
    manifest = output / "analysis_manifest.json"
    manifest.write_text(json.dumps({
        "stage1": str(stage1), "characteristics": selected, "questions": QUESTIONS,
        "cohorts": {c: ("primary" if c == "filtered" else "exploratory") for c in args.cohorts},
        "permutations_requested": args.permutations, "bootstrap_draws": args.bootstraps,
        "exact_permutation_limit": args.exact_limit, "seed": args.seed,
        "firth_enabled": not args.no_firth, "n_comparisons": len(result),
        "n_tested": int(result.p_permutation.notna().sum()),
        "n_sparse": int(result.sparse_group.sum()),
        "multiple_testing": "BH separately within each requested cohort, among nonmissing tests",
        "note": "Univariate association; no phylogenetic or sampling/confounder adjustment.",
        "source_files": [str(p) for p in sources],
    }, indent=2), encoding="utf-8")
    paths.append(manifest)
    log_run(
        step="analysis", script=Path(__file__),
        params={"run": "characteristics_associations_stage2", "cohorts": ",".join(args.cohorts),
                "characteristics": ",".join(selected), "permutations": args.permutations,
                "bootstraps": args.bootstraps, "seed": args.seed, "firth": not args.no_firth},
        outputs=[str(p) for p in paths],
        description="Test family-level characteristics against three ChromEvol binary outcomes, separately by cohort and transition.",
        notes="Filtered primary; optional all_95 exploratory. Ignore excluded; no phylogenetic correction. BH-FDR separately per cohort.",
        log_relative_path=Path("family_characteristics") / "association_stage2.log",
    )
    print(f"Completed {len(result)} comparisons ({int(result.p_permutation.notna().sum())} tested; {int(result.sparse_group.sum())} sparse).")
    print(f"Stage 2 outputs: {output}")
    print(f"Statistical report: {report}")
    print("Primary filtered results (group 2 minus group 1):")
    print(result.loc[result.cohort.eq("filtered"), ["transition", "question", "characteristic", "n_group_1", "n_group_2", "mean_difference_group_2_minus_1", "p_permutation", "q_bh", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()
