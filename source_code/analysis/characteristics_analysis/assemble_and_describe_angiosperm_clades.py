#!/usr/bin/env python3
"""Assemble and describe major angiosperm clades for ChromEvol families.

From project root:
  python -m source_code.analysis.characteristics_analysis.assemble_and_describe_angiosperm_clades

Uses only the original 95-family list and the three transition-informative
family lists, NOT the Poppenwimer species-level trait database.

NCBI Taxonomy provides an automated annotation, supplemented by a versioned
botanical review file stored alongside this script. The review corrects basal
eudicots that are not tagged with the NCBI eudicot ancestor, handles Viburnaceae,
and distinguishes gymnosperms from unclassified angiosperms.
Strict cohort-level composition checks prevent stale classifications from
being used in downstream Q1–Q3 association analyses.

Install on HPC: conda install -c conda-forge ete4 pandas matplotlib
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# NCBI Taxonomy taxids (checked against NCBI Taxonomy).
ANGIOSPERMS_TAXID = 3398           # Magnoliopsida, flowering plants
MONOCOTS_TAXID = 4447              # Liliopsida, monocots
EUDICOTS_TAXID = 71240             # eudicotyledons
CLADE_ORDER = ["monocot", "eudicot", "other_angiosperm", "gymnosperm", "unresolved"]
COHORT_ORDER = ["all_95", "duplication", "gain", "loss"]
TRANSITIONS = ["dupl", "gain", "loss"]
DISPLAY = {"all_95": "All 95", "duplication": "Duplication", "gain": "Gain", "loss": "Loss"}
COLORS = {"monocot": "#377d8a", "eudicot": "#c7a16a", "other_angiosperm": "#8c82ab", "gymnosperm": "#b78474", "unresolved": "#a0a0a0"}
DEFAULT_FILTER = "range25_events15_size50"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", type=Path, default=Path.cwd(), help="Master_ChromEvol_project root; default: current directory")
    ap.add_argument("--all-list", type=Path, default=None, help="Override input_data/families_for_analysis.txt")
    ap.add_argument("--filtered-dir", type=Path, default=None, help="Override input_data/filtered_families/<filter-tag>")
    ap.add_argument("--filter-tag", default=DEFAULT_FILTER)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--reviewed-overrides", type=Path, default=Path(__file__).with_name("angiosperm_clade_reviewed_overrides.csv"),
                    help="Reviewed CSV: family,angiosperm_clade,source,notes (defaults to curated file alongside script)")
    ap.add_argument("--allow-nonstandard-sizes", action="store_true", help="Only for testing or nonstandard datasets")
    return ap.parse_args()


def read_families(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Family list not found: {path}")
    families: dict[str, str] = {}
    for no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        name = line.strip()
        if not name or name.startswith("#"):
            continue
        key = name.casefold()
        if key in families:
            raise ValueError(f"Duplicate family in {path}:{no}: {name}")
        families[key] = name
    return families


def load_cohorts(args):
    root = args.project_root.resolve()
    all_list = args.all_list or root / "input_data" / "families_for_analysis.txt"
    filtered_dir = args.filtered_dir or root / "input_data" / "filtered_families" / args.filter_tag
    original = read_families(all_list)
    subsets = {tr: read_families(filtered_dir / f"{tr}_families.txt") for tr in TRANSITIONS}
    expected = {"all_95": 95, "dupl": 60, "gain": 29, "loss": 51}
    if not args.allow_nonstandard_sizes:
        for label, collection in [("all_95", original), *subsets.items()]:
            if len(collection) != expected[label]:
                raise ValueError(f"{label}: expected {expected[label]} families, got {len(collection)}; check list paths")
    for tr, coll in subsets.items():
        extra = set(coll) - set(original)
        if extra:
            raise ValueError(f"{tr} contains families absent from original cohort: {sorted(extra)}")
        if "meliaceae" in coll:
            raise ValueError(f"{tr} informative subset unexpectedly contains Meliaceae")
    paths = {"original": str(all_list), **{tr: str(filtered_dir / f"{tr}_families.txt") for tr in TRANSITIONS}}
    return original, subsets, paths


def make_lookup_candidates(name: str) -> list[str]:
    # Project family lists may be lowercase. NCBI stores typical botanical
    # family names with a leading capital (e.g. 'Poaceae').
    value = name.strip()
    candidates = [value, value[:1].upper() + value[1:].lower()]
    return list(dict.fromkeys(candidates))


def classify_family(ncbi, family: str) -> dict:
    searches = make_lookup_candidates(family)
    raw = ncbi.get_name_translator(searches)
    ids = sorted({int(tid) for ids_for_name in raw.values() for tid in ids_for_name})
    valid = []
    excluded = []
    for taxid in ids:
        try:
            ranks = ncbi.get_rank([taxid])
            if ranks.get(taxid) != "family":
                excluded.append(f"{taxid}:not_family({ranks.get(taxid)})")
                continue
            lineage = ncbi.get_lineage(taxid)
            if ANGIOSPERMS_TAXID not in lineage:
                excluded.append(f"{taxid}:not_angiosperm")
                continue
            if MONOCOTS_TAXID in lineage:
                clade = "monocot"
            elif EUDICOTS_TAXID in lineage:
                clade = "eudicot"
            else:
                clade = "other_angiosperm"
            full_names = ncbi.get_taxid_translator(lineage)
            accepted = ncbi.get_taxid_translator([taxid]).get(taxid, "")
            valid.append((taxid, clade, accepted, " > ".join(full_names.get(t, str(t)) for t in lineage)))
        except Exception as e:
            excluded.append(f"{taxid}:lookup_error({type(e).__name__})")
    common = {"family": family, "lookup_names": " | ".join(searches),
              "matched_taxids": " | ".join(map(str, ids)), "excluded_candidates": " | ".join(excluded)}
    if len(valid) == 1:
        taxid, clade, accepted, lineage = valid[0]
        return {**common, "angiosperm_clade": clade, "taxonomy_status": "matched",
                "ncbi_taxid": taxid, "ncbi_accepted_name": accepted,
                "ncbi_lineage": lineage, "review_source": "", "review_notes": ""}
    return {**common, "angiosperm_clade": "unresolved",
            "taxonomy_status": "ambiguous_family_taxids" if len(valid) > 1 else
                ("no_matching_family" if not ids else "no_valid_angiosperm_family"),
            "ncbi_taxid": "", "ncbi_accepted_name": "", "ncbi_lineage": "",
            "review_source": "", "review_notes": ""}


def apply_reviewed_overrides(df: pd.DataFrame, path: Path | None) -> pd.DataFrame:
    if path is None:
        raise ValueError("A reviewed taxonomic overrides CSV is required for this dataset")
    if not path.is_file():
        raise FileNotFoundError(f"Reviewed taxonomy file missing: {path}. Copy angiosperm_clade_reviewed_overrides.csv alongside this script.")
    overrides = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"family", "angiosperm_clade", "source", "notes"}
    if not required.issubset(overrides.columns):
        raise ValueError(f"Manual reviewed file must have columns {sorted(required)}")
    overrides["key"] = overrides.family.str.strip().str.casefold()
    if overrides.key.duplicated().any():
        raise ValueError("Duplicate family in reviewed overrides")
    missing = set(overrides.key) - set(df.family.str.casefold())
    if missing:
        raise ValueError(f"Reviewed overrides contain unknown families: {sorted(missing)}")
    for row in overrides.itertuples(index=False):
        clade = row.angiosperm_clade.strip()
        if clade not in CLADE_ORDER or clade == "unresolved":
            raise ValueError(f"Invalid manual clade for {row.family}: {clade}")
        if not row.source.strip():
            raise ValueError(f"Reviewed override must cite source: {row.family}")
        idx = df.index[df.family.str.casefold() == row.key][0]
        df.at[idx, "angiosperm_clade"] = clade
        df.at[idx, "taxonomy_status"] = "manual_reviewed"
        df.at[idx, "review_source"] = row.source.strip()
        df.at[idx, "review_notes"] = row.notes.strip()
    return df


def summarize_by_cohort(families: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Family lists overlap. Every percentage is within its own cohort;
    # cohort totals MUST NOT be added across rows.
    records = []
    for cohort in COHORT_ORDER:
        sub = families.loc[families["cohort_" + cohort]]
        counts = sub.angiosperm_clade.value_counts()
        for clade in CLADE_ORDER:
            n = int(counts.get(clade, 0))
            records.append({"cohort": cohort, "clade": clade, "n_families": n,
                            "n_cohort": len(sub), "percent_of_cohort": 100*n/len(sub) if len(sub) else np.nan})
    summary = pd.DataFrame(records)
    original = summary[summary.cohort == "all_95"].set_index("clade")["percent_of_cohort"]
    contrast = summary.loc[summary.cohort.ne("all_95")].copy()
    contrast["all_95_percent"] = contrast.clade.map(original)
    contrast["difference_vs_all_95_pp"] = contrast.percent_of_cohort - contrast.all_95_percent
    return summary, contrast


def plot_stacked(summary: pd.DataFrame, out: Path, percent: bool) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(COHORT_ORDER))
    bottom = np.zeros(len(x), dtype=float)
    for clade in CLADE_ORDER:
        chunk = summary[summary.clade.eq(clade)].set_index("cohort").reindex(COHORT_ORDER)
        values = chunk["percent_of_cohort" if percent else "n_families"].to_numpy(dtype=float)
        counts = chunk.n_families.to_numpy(dtype=int)
        ax.bar(x, values, bottom=bottom, color=COLORS[clade], edgecolor="white", linewidth=0.8,
               label=clade.replace("_", " ").title(), width=.7)
        for i, (count, val) in enumerate(zip(counts, values)):
            if count and val > (6 if percent else 3):
                ax.text(x[i], bottom[i]+val/2, str(count) if percent else str(count),
                        ha="center", va="center", fontsize=10, fontweight="bold")
        bottom += values
    totals = summary.groupby("cohort").n_cohort.first()
    for i, cohort in enumerate(COHORT_ORDER):
        ax.text(x[i], bottom[i]+(2 if percent else 1), f"n={totals[cohort]}", ha="center", fontsize=10)
    ax.set_xticks(x, [DISPLAY[c] for c in COHORT_ORDER])
    ax.set_ylim(0, max(bottom)*1.13 if len(bottom) else 1)
    ax.set_ylabel("Families (%)" if percent else "Number of families")
    ax.set_title("Major angiosperm lineages across ChromEvol cohorts")
    ax.grid(axis="y", color="#dddddd", linewidth=.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_membership_matrix(families: pd.DataFrame, out: Path) -> None:
    # Overlap is substantively relevant: a family can be informative for more
    # than one transition, so these are not independent samples.
    membership = np.stack([families[f"cohort_{c}"].to_numpy(dtype=bool) for c in COHORT_ORDER[1:]], axis=1)
    combos = Counter(tuple(map(int, row)) for row in membership)
    keys = [tuple(map(int, f"{i:03b}")) for i in range(1, 8)]
    labels = [" + ".join(TRANSITIONS[i].title() for i, v in enumerate(k) if v) for k in keys]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    vals = [combos.get(k, 0) for k in keys]
    bars = ax.barh(labels, vals, color="#377d8a")
    for b, val in zip(bars, vals):
        ax.text(val + .2, b.get_y()+b.get_height()/2, str(val), va="center")
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals+[1])*1.16)
    ax.set_xlabel("Number of original families (exact membership pattern)")
    ax.set_title("Overlap of informative transition subsets")
    ax.grid(axis="x", color="#dddddd")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)


def exact_hypergeom_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Fisher exact two-sided p-value, probability-ordering definition, no scipy dependency.

    Table: [[a, b], [c, d]]; fixed row and column margins.
    """
    n = a + b + c + d
    selected = a + b
    total_clade = a + c
    lower = max(0, selected - (n - total_clade))
    upper = min(selected, total_clade)
    denominator = math.comb(n, selected)
    def prob(x):
        return math.comb(total_clade, x) * math.comb(n - total_clade, selected - x) / denominator
    p_obs = prob(a)
    return min(1.0, sum(prob(x) for x in range(lower, upper + 1) if prob(x) <= p_obs * (1 + 1e-10)))


def bh_correction(pvalues: list[float]) -> np.ndarray:
    """Benjamini-Hochberg adjustment, with NaN for inapplicable tests."""
    p = np.asarray(pvalues, dtype=float)
    result = np.full(len(p), np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    if len(idx) == 0:
        return result
    order = idx[np.argsort(p[idx])]
    ranked = p[order] * len(order) / np.arange(1, len(order) + 1)
    result[order] = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
    return result


def clade_informativeness(families: pd.DataFrame) -> pd.DataFrame:
    """Fraction informative per transition *within each clade* (overlapping transitions)."""
    records = []
    for clade in CLADE_ORDER:
        sub = families.loc[families.angiosperm_clade.eq(clade)]
        for transition in COHORT_ORDER[1:]:
            n = len(sub)
            selected = int(sub['cohort_' + transition].sum())
            records.append({'clade': clade, 'transition': transition,
                            'n_original_in_clade': n, 'n_informative_in_clade': selected,
                            'n_not_informative_in_clade': n-selected,
                            'pct_of_clade_informative': (100*selected/n if n else np.nan)})
    return pd.DataFrame(records)


def enrichment_vs_complement(families: pd.DataFrame) -> pd.DataFrame:
    """Disjoint 2x2 comparisons: informative vs *noninformative* angiosperms.

    Excludes gymnosperms and unresolved assignments, rather than mislabeling them as nonclade.
    The primary purpose is an exploratory selection diagnostic, NOT H0/H1 association.
    """
    # Selection tests for angiosperm lineages exclude gymnosperms entirely.
    resolved = families.loc[families.angiosperm_clade.isin(["monocot", "eudicot", "other_angiosperm"])].copy()
    records = []
    for transition in COHORT_ORDER[1:]:
        informative = resolved['cohort_' + transition].astype(bool)
        for clade in ["monocot", "eudicot", "other_angiosperm"]:
            is_clade = resolved.angiosperm_clade.eq(clade)
            a = int((informative & is_clade).sum())
            b = int((informative & ~is_clade).sum())
            c = int((~informative & is_clade).sum())
            d = int((~informative & ~is_clade).sum())
            if a+c == 0 or b+d == 0 or a+b == 0 or c+d == 0:
                p = np.nan
                odds = np.nan
            else:
                p = exact_hypergeom_two_sided(a,b,c,d)
                odds = (a*d)/(b*c) if b*c else (np.inf if a*d else np.nan)
            # Haldane-Anscombe correction supports finite descriptive OR even with zeros.
            odds_corrected = (a+.5)*(d+.5)/((b+.5)*(c+.5))
            records.append({'transition':transition, 'clade':clade,
                            'informative_clade':a, 'informative_other_resolved':b,
                            'noninformative_clade':c, 'noninformative_other_resolved':d,
                            'pct_informative':100*a/(a+b) if (a+b) else np.nan,
                            'pct_noninformative':100*c/(c+d) if (c+d) else np.nan,
                            'difference_pp':100*(a/(a+b)-c/(c+d)) if (a+b)*(c+d) else np.nan,
                            'odds_ratio':odds, 'odds_ratio_haldane':odds_corrected,
                            'p_fisher_two_sided':p})
    results = pd.DataFrame(records)
    results['q_bh_across_9'] = bh_correction(results.p_fisher_two_sided.tolist())
    return results


def monocot_vs_eudicot(families: pd.DataFrame) -> pd.DataFrame:
    """Direct two-clade contrasts. Other/unresolved families explicitly excluded."""
    relevant=families.loc[families.angiosperm_clade.isin(['monocot','eudicot'])].copy()
    is_mono=relevant.angiosperm_clade.eq('monocot')
    records=[]
    for transition in COHORT_ORDER[1:]:
        selected=relevant['cohort_'+transition].astype(bool)
        a=int((selected & is_mono).sum())
        b=int((selected & ~is_mono).sum())
        c=int((~selected & is_mono).sum())
        d=int((~selected & ~is_mono).sum())
        testable=all(v>0 for v in (a+b,c+d,a+c,b+d))
        records.append({'transition':transition,
                        'informative_monocots':a,'informative_eudicots':b,
                        'noninformative_monocots':c,'noninformative_eudicots':d,
                        'pct_monocot_among_informative_mono_eudi':100*a/(a+b) if a+b else np.nan,
                        'pct_monocot_among_noninformative_mono_eudi':100*c/(c+d) if c+d else np.nan,
                        'p_fisher_two_sided':exact_hypergeom_two_sided(a,b,c,d) if testable else np.nan,
                        'odds_ratio_haldane':(a+.5)*(d+.5)/((b+.5)*(c+.5))})
    results=pd.DataFrame(records)
    results['q_bh_across_3']=bh_correction(results.p_fisher_two_sided.tolist())
    return results


def clade_diversity(summary: pd.DataFrame) -> pd.DataFrame:
    """Descriptive Shannon entropy and effective number of classified clades."""
    records=[]
    for cohort in COHORT_ORDER:
        s=summary[summary.cohort.eq(cohort)]
        resolved=s.loc[s.clade.isin(["monocot", "eudicot", "other_angiosperm"]), 'n_families'].to_numpy(dtype=float)
        count=int(sum(resolved))
        unres=int(s.loc[s.clade.eq('unresolved'),'n_families'].sum())
        p=resolved/resolved.sum() if count else np.array([])
        nz=p[p>0]
        entropy=-float(np.sum(nz*np.log(nz))) if len(nz) else np.nan
        simpson=1-float(np.sum(p*p)) if len(nz) else np.nan
        records.append({'cohort':cohort, 'resolved_families':count,
                        'unresolved_families':unres,
                        'shannon_entropy':entropy,
                        'effective_n_clades_exp_shannon':math.exp(entropy) if np.isfinite(entropy) else np.nan,
                        'simpson_diversity':simpson})
    return pd.DataFrame(records)


def plot_clade_heatmap(summary: pd.DataFrame, out: Path) -> None:
    clades=CLADE_ORDER
    matrix=(summary.pivot(index='clade',columns='cohort',values='percent_of_cohort')
            .reindex(index=clades,columns=COHORT_ORDER))
    counts=(summary.pivot(index='clade',columns='cohort',values='n_families')
            .reindex(index=clades,columns=COHORT_ORDER))
    fig,ax=plt.subplots(figsize=(9,4.7))
    im=ax.imshow(matrix.values, cmap='YlGnBu', vmin=0, vmax=max(70,float(np.nanmax(matrix.values))))
    for i in range(len(clades)):
        for j in range(len(COHORT_ORDER)):
            v=matrix.iloc[i,j]
            ax.text(j,i,f'{v:.1f}%\n(n={int(counts.iloc[i,j])})',
                    color='white' if v>55 else 'black',ha='center',va='center',fontsize=10)
    ax.set_xticks(range(len(COHORT_ORDER)),[DISPLAY[c] for c in COHORT_ORDER])
    ax.set_yticks(range(len(clades)),[x.replace('_',' ').title() for x in clades])
    ax.set_title('Clade representation within each cohort')
    cbar=fig.colorbar(im,ax=ax,pad=.02); cbar.set_label('Percent of cohort')
    fig.tight_layout(); fig.savefig(out,dpi=220,bbox_inches='tight'); plt.close(fig)


def plot_informativeness_rate(rates: pd.DataFrame, out: Path) -> None:
    clades=[c for c in CLADE_ORDER if int(rates.loc[rates.clade.eq(c),'n_original_in_clade'].max())>0]
    x=np.arange(len(clades)); width=.24
    fig,ax=plt.subplots(figsize=(10,5.4))
    for i,transition in enumerate(COHORT_ORDER[1:]):
        data=rates[rates.transition.eq(transition)].set_index('clade').reindex(clades)
        v=data.pct_of_clade_informative.to_numpy(dtype=float)
        bars=ax.bar(x+(i-1)*width,v,width,label=DISPLAY[transition])
        for b,num,den in zip(bars,data.n_informative_in_clade,data.n_original_in_clade):
            ax.annotate(f'{int(num)}/{int(den)}',(b.get_x()+b.get_width()/2,b.get_height()),
                        ha='center',va='bottom',fontsize=8,xytext=(0,3),textcoords='offset points')
    ax.set_xticks(x,[c.replace('_',' ').title() for c in clades]); ax.set_ylim(0,110)
    ax.set_ylabel('Percent of original families in clade retained (%)')
    ax.set_title('Transition informativeness within each angiosperm clade')
    ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True);ax.legend(frameon=False)
    fig.tight_layout();fig.savefig(out,dpi=220,bbox_inches='tight');plt.close(fig)


def plot_selection_differences(enrichment: pd.DataFrame, out: Path) -> None:
    clades=[c for c in ["monocot", "eudicot", "other_angiosperm"] if enrichment.loc[enrichment.clade.eq(c),'informative_clade'].sum()+
            enrichment.loc[enrichment.clade.eq(c),'noninformative_clade'].sum()>0]
    fig,ax=plt.subplots(figsize=(9.5,5))
    x=np.arange(len(COHORT_ORDER)-1); w=.8/max(1,len(clades))
    for i,clade in enumerate(clades):
        s=enrichment[enrichment.clade.eq(clade)].set_index('transition').reindex(COHORT_ORDER[1:])
        y=s.difference_pp.values
        ax.bar(x+ (i-(len(clades)-1)/2)*w,y,width=w*.92,
               label=clade.replace('_',' ').title(),color=COLORS[clade])
    ax.axhline(0,color='black',lw=.85);ax.set_xticks(x,[DISPLAY[c] for c in COHORT_ORDER[1:]])
    ax.set_ylabel('Informative minus noninformative clade share (pp)')
    ax.set_title('Selection difference: informative vs noninformative families')
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.legend(frameon=False)
    fig.tight_layout();fig.savefig(out,dpi=220,bbox_inches='tight');plt.close(fig)


def summarize_overlap(families: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for clade in CLADE_ORDER:
        sub=families[families.angiosperm_clade.eq(clade)]
        for a in range(2):
            for b in range(2):
                for c in range(2):
                    n=int(((sub.cohort_duplication==bool(a)) & (sub.cohort_gain==bool(b)) &
                           (sub.cohort_loss==bool(c))).sum())
                    rows.append({'clade':clade,'duplication':a,'gain':b,'loss':c,
                                 'membership_pattern':f'{a}{b}{c}', 'n_families':n})
    return pd.DataFrame(rows)


def build_report(families: pd.DataFrame, summary: pd.DataFrame, contrasts: pd.DataFrame,
                 rates:pd.DataFrame, enrich:pd.DataFrame, diversity:pd.DataFrame, direct:pd.DataFrame) -> str:
    lines=['ANGIOSPERM CLADE ASSEMBLY — DESCRIPTIVE AND EXPLORATORY STATISTICAL SUMMARY',
           '='*76, 'Unit of analysis: family. Subset memberships overlap; totals are not additive.',
           'Clade composition includes original gymnosperms and unresolved families,',
           'but Fisher enrichment tests compare angiosperms only (excluding gymnosperms and unresolved).',
           '']
    lines+=['1. CLADE COUNTS (n families)']
    counts=summary.pivot(index='cohort',columns='clade',values='n_families').reindex(COHORT_ORDER)
    lines += [counts.to_string(), '', '2. CLADE COMPOSITION (%)']
    pcts=summary.pivot(index='cohort',columns='clade',values='percent_of_cohort').reindex(COHORT_ORDER)
    lines += [pcts.round(2).to_string(), '', '3. CHANGE RELATIVE TO ORIGINAL 95 (percentage points)',
              'These are overlapping comparisons; changes are descriptive, not independent two-sample tests.']
    delta=contrasts.pivot(index='cohort',columns='clade',values='difference_vs_all_95_pp')
    lines +=[delta.round(2).to_string(), '', '4. INFORMATIVE RATE WITHIN EACH CLADE (%)',
             'Denominator is the number of original-95 families in the given clade.']
    rate=rates.pivot(index='clade',columns='transition',values='pct_of_clade_informative')
    lines +=[rate.round(2).to_string(), '', '5. EXPLORATORY SELECTION-ENRICHMENT TESTS',
             'Fisher exact two-sided test contrasts informative vs NONinformative families',
             'within each transition. These groups are disjoint.',
             'BH adjustment is across all applicable transition × clade tests (up to 9).',
             'Uncorrected p-values are descriptive/exploratory and assume family independence.',
             'They do not control for angiosperm phylogenetic relatedness.',
             enrich[['transition','clade','informative_clade','noninformative_clade',
                     'difference_pp','odds_ratio_haldane','p_fisher_two_sided','q_bh_across_9']].round(4).to_string(index=False),
             '', '6. DIRECT MONOCOT VS EUDICOT COMPARISON',
             'Other angiosperms/gymnosperms/unresolved excluded; Fisher test informative vs complement.',
             'BH across the three transition-specific direct contrasts.',
             direct.round(4).to_string(index=False),
             '', '7. CLADE-DIVERSITY METRICS (angiosperms only)',
             diversity.round(3).to_string(index=False),
             '', '8. DATA-QUALITY CHECKS',
             f'Original families: {len(families)}',
             f'Unresolved family assignments: {sum(families.angiosperm_clade.eq("unresolved"))}',
             'NOTE: Taxonomy lineage assignments must be reviewed against a botanical source.',
             'NOTE: This script does NOT test association with ChromEvol H0/H1, form, or direction.',
             'NOTE: The three clade indicator tests within a transition are not independent.',
             'NOTE: Other angiosperms and gymnosperms are never pooled with eudicots.']
    return '\n'.join(lines)+'\n'


def main():
    args = parse_args()
    root = args.project_root.resolve()
    output = args.output_dir or (root / "analysis" / "family_characteristics" / "angiosperm_clades")
    original, subsets, sources = load_cohorts(args)
    output.mkdir(parents=True, exist_ok=True)

    from ete4 import NCBITaxa   # import after input checks, to avoid unnecessary DB setup
    ncbi = NCBITaxa()
    records = []
    for key, family in sorted(original.items()):
        records.append(classify_family(ncbi, family))
    df = pd.DataFrame(records)
    df = apply_reviewed_overrides(df, args.reviewed_overrides)
    # Fail closed if the automated taxonomy assigns unexpected families to
    # "other_angiosperm" or leaves names unresolved. This particular dataset
    # was reviewed against botanical phylogeny and has a versioned audit file.
    if not args.allow_nonstandard_sizes:
        known_other = {"annonaceae", "aristolochiaceae", "lauraceae", "magnoliaceae", "piperaceae"}
        seen_other = set(df.loc[df.angiosperm_clade.eq("other_angiosperm"), "family"].str.casefold())
        if seen_other != known_other:
            raise ValueError(f"Unexpected other_angiosperm assignments; missing={sorted(known_other-seen_other)}, extra={sorted(seen_other-known_other)}")
        expected_clade_counts = {"eudicot": 74, "monocot": 12, "other_angiosperm": 5, "gymnosperm": 4, "unresolved": 0}
        actual_clade_counts = {clade: int(df.angiosperm_clade.eq(clade).sum()) for clade in CLADE_ORDER}
        if actual_clade_counts != expected_clade_counts:
            raise ValueError(f"Taxonomic audit failed: {actual_clade_counts}, expected {expected_clade_counts}")
    df.insert(1, "cohort_all_95", True)
    for label, tr in [("duplication", "dupl"), ("gain", "gain"), ("loss", "loss")]:
        df[f"cohort_{label}"] = df.family.str.casefold().isin(subsets[tr])

    for tr, label in [("dupl", "duplication"), ("gain", "gain"), ("loss", "loss")]:
        observed = set(df.loc[df[f"cohort_{label}"], "family"].str.casefold())
        assert observed == set(subsets[tr]), f"Membership mismatch: {tr}"
    assert df.family.nunique() == len(original)
    if not args.allow_nonstandard_sizes:
        expected_by_subset = {
            "duplication": {"eudicot": 52, "monocot": 7, "other_angiosperm": 1, "gymnosperm": 0, "unresolved": 0},
            "gain": {"eudicot": 23, "monocot": 6, "other_angiosperm": 0, "gymnosperm": 0, "unresolved": 0},
            "loss": {"eudicot": 45, "monocot": 6, "other_angiosperm": 0, "gymnosperm": 0, "unresolved": 0},
        }
        for cohort, expected in expected_by_subset.items():
            actual = df.loc[df[f"cohort_{cohort}"], "angiosperm_clade"].value_counts().to_dict()
            if any(actual.get(key, 0) != n for key, n in expected.items()):
                raise ValueError(f"Taxonomy/subset audit failed for {cohort}: {actual}; expected {expected}")
    df.to_csv(output / "family_clade_classification.csv", index=False)
    review = df.loc[df.angiosperm_clade.eq("unresolved")].copy()
    review.to_csv(output / "taxonomy_review_required.csv", index=False)
    pd.DataFrame(columns=["family", "angiosperm_clade", "source", "notes"]).to_csv(
        output / "reviewed_overrides_template.csv", index=False)

    summary, contrasts = summarize_by_cohort(df)
    summary.to_csv(output / "clade_composition_by_cohort.csv", index=False, float_format="%.5f")
    contrasts.to_csv(output / "clade_composition_vs_original.csv", index=False, float_format="%.5f")
    counts = pd.crosstab(df.angiosperm_clade, df.cohort_duplication.astype(int).astype(str) +
                         df.cohort_gain.astype(int).astype(str) + df.cohort_loss.astype(int).astype(str))
    counts.to_csv(output / "clade_by_informativeness_pattern.csv")
    figdir = output / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plot_stacked(summary, figdir / "clade_composition_counts.png", percent=False)
    plot_stacked(summary, figdir / "clade_composition_percent.png", percent=True)
    plot_membership_matrix(df, figdir / "informative_subsets_overlap.png")

    # Additional descriptive and exploratory statistics (no ChromEvol H0/H1 tests).
    rates = clade_informativeness(df)
    rates.to_csv(output / "clade_informativeness_rates.csv", index=False, float_format="%.6f")
    enrichment = enrichment_vs_complement(df)
    enrichment.to_csv(output / "clade_enrichment_vs_noninformative.csv", index=False, float_format="%.6f")
    direct = monocot_vs_eudicot(df)
    direct.to_csv(output / "monocot_vs_eudicot_selection.csv", index=False, float_format="%.6f")
    diversity = clade_diversity(summary)
    diversity.to_csv(output / "clade_diversity_statistics.csv", index=False, float_format="%.6f")
    overlap_by_clade = summarize_overlap(df)
    overlap_by_clade.to_csv(output / "clade_by_membership_pattern_long.csv", index=False)
    plot_clade_heatmap(summary, figdir / "clade_composition_heatmap.png")
    plot_informativeness_rate(rates, figdir / "clade_informativeness_rates.png")
    plot_selection_differences(enrichment, figdir / "clade_selection_difference_pp.png")
    report = build_report(df, summary, contrasts, rates, enrichment, diversity, direct)
    (output / "descriptive_statistics_summary.txt").write_text(report, encoding="utf-8")

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "taxonomy_database": "NCBI Taxonomy via ete4 NCBITaxa local snapshot",
        "ncbi_taxonomy_db": str(Path.home() / ".local/share/ete/taxa.sqlite"),
        "taxonomy_taxids": {"angiosperms": ANGIOSPERMS_TAXID, "monocots": MONOCOTS_TAXID, "eudicots": EUDICOTS_TAXID},
        "input_paths": sources,
        "reviewed_overrides": str(args.reviewed_overrides) if args.reviewed_overrides else None,
        "expected_counts": {"all_95": 95, "duplication": 60, "gain": 29, "loss": 51},
        "actual_counts": {c: int(df[f"cohort_{c}"].sum()) for c in COHORT_ORDER},
        "unresolved_families": review.family.tolist(),
        "methods_note": "Family-level classifications audited against botanical sources; original cohort includes gymnosperms, excluded from angiosperm-only selection tests. Informative cohorts overlap. No Q1-Q3 association tests performed."
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\n=== MAJOR ANGIOSPERM LINEAGE COMPOSITION ===")
    print(summary.pivot(index="cohort", columns="clade", values="n_families").reindex(COHORT_ORDER).to_string())
    print("\nTotal unresolved:", len(review), "—", ", ".join(review.family) if len(review) else "none")
    print("\n=== INFORMATIVE RATE WITHIN CLADE (%) ===")
    print(rates.pivot(index="clade", columns="transition", values="pct_of_clade_informative").round(1).to_string())
    print("\n=== EXPLORATORY SELECTION TESTS (FISHER, BH) ===")
    print(enrichment[["transition", "clade", "difference_pp", "p_fisher_two_sided", "q_bh_across_9"]].round(4).to_string(index=False))
    print("\n=== DIRECT MONOCOT VS EUDICOT SELECTION ===")
    print(direct.round(4).to_string(index=False))
    print("\nSaved outputs to:", output)
    if len(review):
        print("REVIEW REQUIRED: taxonomy_review_required.csv (do not interpret unresolved as other_angiosperm)")
    print("Note: Informative cohorts overlap; counts across subsets are not additive.")


if __name__ == "__main__":
    main()
