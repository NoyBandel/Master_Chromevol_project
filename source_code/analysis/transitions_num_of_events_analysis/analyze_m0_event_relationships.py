#!/usr/bin/env python3
"""Explore and correlate ChromEvol M0 expected event counts across family subsets.

Run from the Master_ChromEvol_project root:
 python /path/to/analyze_m0_event_relationships.py
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from source_code.logger import log_run

DATA = Path('analysis/traits_analysis/transition_event_relationships/all_models_event_counts_long.csv')
METADATA = Path('analysis/integrated_model_features/baseline/family_feature_matrix.csv')
OUTPUT = Path('analysis/traits_analysis/transition_event_relationships/m0_baseline')
EVENTS = ['dupl', 'gain', 'loss']
ALL_EVENTS = EVENTS + ['demi', 'base_num']
PAIRS = [('dupl', 'gain'), ('dupl', 'loss'), ('gain', 'loss')]
SAMPLES = [('original', None), ('filtered_dupl', 'in_filtered_dupl'),
           ('filtered_gain', 'in_filtered_gain'), ('filtered_loss', 'in_filtered_loss')]
N_BOOT = 2000
SEED = 20261117


def bh_fdr(values):
    """BH-adjusted p values in original order; missing values preserved."""
    vals = np.asarray(values, dtype=float)
    out = np.full(len(vals), np.nan)
    valid = np.flatnonzero(np.isfinite(vals))
    if not len(valid):
        return out
    order = valid[np.argsort(vals[valid])]
    m = len(order)
    adjusted = vals[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out[order] = np.minimum(1.0, adjusted)
    return out


def bootstrap_spearman(x, y, rng):
    n = len(x)
    samples = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', stats.ConstantInputWarning)
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, size=n)
            if np.unique(x[idx]).size < 2 or np.unique(y[idx]).size < 2:
                continue
            value = stats.spearmanr(x[idx], y[idx]).statistic
            if np.isfinite(value):
                samples.append(float(value))
    if not samples:
        return np.nan, np.nan, 0
    return *np.percentile(samples, [2.5, 97.5]), len(samples)


def partial_spearman(x, y, z):
    """Correlation of rank residuals; approximate p with n-3 df."""
    if len(x) < 5:
        return np.nan, np.nan
    rx, ry, rz = (stats.rankdata(a) for a in (x, y, z))
    design = np.column_stack([np.ones(len(z)), rz])
    ex = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    ey = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    if np.std(ex) == 0 or np.std(ey) == 0:
        return np.nan, np.nan
    r = float(np.corrcoef(ex, ey)[0, 1])
    df = len(x) - 3
    t = r * np.sqrt(df / max(1e-14, 1 - r * r))
    return r, float(2 * stats.t.sf(abs(t), df))



# Presentation figures: keep all inference and numerical calculations above unchanged.
FIGURE_DIR = OUTPUT / 'figures'
EVENT_LABELS = {
    'dupl': 'Duplication', 'gain': 'Gain', 'loss': 'Loss',
    'demi': 'Demiduplication', 'base_num': 'Base-number change',
}
SAMPLE_LABELS = {
    'original': 'Original',
    'filtered_dupl': 'Duplication subset',
    'filtered_gain': 'Gain subset',
    'filtered_loss': 'Loss subset',
}
PAIR_COLORS = {
    ('dupl', 'gain'): '#287b8e',
    ('dupl', 'loss'): '#b46a35',
    ('gain', 'loss'): '#7255a1',
}


def save_presentation_figure(fig, stem):
    """Save vector and slide-ready raster files without modifying the statistics."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    for extension in ('pdf', 'png'):
        path = FIGURE_DIR / f'{stem}.{extension}'
        fig.savefig(path, dpi=240, bbox_inches='tight', facecolor='white')
        saved.append(path)
    plt.close(fig)
    return saved


def draw_boxplot(ax, groups, labels, title, rng, colors=None, jitter=True):
    """Plot log1p expected events; original values remain in underlying CSVs."""
    transformed = [np.log1p(np.asarray(g, dtype=float)) for g in groups]
    bp = ax.boxplot(transformed, tick_labels=labels, patch_artist=True,
                    showfliers=False, widths=.56, medianprops={'color': '#172b3a', 'linewidth': 1.7})
    for i, box in enumerate(bp['boxes']):
        box.set_facecolor(colors[i] if colors is not None else '#94b8c6')
        box.set_alpha(.75)
        box.set_edgecolor('#536876')
    for key in ('whiskers', 'caps'):
        for line in bp[key]:
            line.set_color('#536876')
    if jitter:
        for i, vals in enumerate(transformed, start=1):
            ax.scatter(i + rng.uniform(-.16, .16, size=len(vals)), vals,
                       s=10, color='#263c49', alpha=.32, linewidths=0, zorder=3)
    ax.set_title(title, loc='left', fontsize=11, fontweight='bold')
    ax.set_ylabel('log(1 + expected events)')
    ax.tick_params(axis='x', labelrotation=25, labelsize=8)
    ax.grid(axis='y', alpha=.17)
    ax.spines[['top', 'right']].set_visible(False)


def plot_distributions(sample_frames):
    paths = []
    plot_rng = np.random.default_rng(SEED + 1)  # Separate from inferential bootstrap RNG.
    original = sample_frames[0][1]
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    groups = [original[f'exp_events_{e}'].to_numpy(dtype=float) for e in ALL_EVENTS]
    draw_boxplot(ax, groups, [EVENT_LABELS[e] for e in ALL_EVENTS],
                 'M0 expected event counts across 95 families', plot_rng)
    fig.tight_layout()
    paths.extend(save_presentation_figure(fig, 'm0_event_distributions'))

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9), sharey=True)
    for ax, (sample_name, subset) in zip(axes.flat, sample_frames):
        groups = [subset[f'exp_events_{e}'].to_numpy(dtype=float) for e in ALL_EVENTS]
        draw_boxplot(ax, groups, [EVENT_LABELS[e] for e in ALL_EVENTS],
                     f'{SAMPLE_LABELS[sample_name]} (n={len(subset)})', plot_rng, jitter=True)
    fig.suptitle('M0 event-count distributions by family subset', fontsize=15, fontweight='bold')
    fig.tight_layout()
    paths.extend(save_presentation_figure(fig, 'm0_event_distributions_by_sample'))
    return paths


def plot_original_correlations(sample_frames, corr):
    paths = []
    original = sample_frames[0][1]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True)
    for ax, (a, b) in zip(axes, PAIRS):
        x = original[f'exp_events_{a}'].to_numpy(dtype=float)
        y = original[f'exp_events_{b}'].to_numpy(dtype=float)
        ax.scatter(np.log1p(x), np.log1p(y), s=26, alpha=.72,
                   color=PAIR_COLORS[(a, b)], edgecolor='white', linewidth=.25)
        row = corr.loc[(corr['sample'] == 'original') &
                       (corr['transition_a'] == a) &
                       (corr['transition_b'] == b)].iloc[0]
        ax.set_title(f'{EVENT_LABELS[a]} vs. {EVENT_LABELS[b]}', fontsize=12, fontweight='bold')
        p = row['spearman_p_bh_within_sample']
        p_text = 'p(BH) < 0.001' if np.isfinite(p) and p < .001 else f'p(BH) = {p:.3g}'
        ax.text(.04, .96, f"Spearman ρ = {row['spearman_rho']:.3f}\n{p_text} | n = {int(row['n'])}",
                transform=ax.transAxes, va='top', fontsize=9,
                bbox=dict(facecolor='white', edgecolor='#d6dee2', alpha=.93, boxstyle='round,pad=.45'))
        ax.set_xlabel(f'log(1 + {EVENT_LABELS[a].lower()} events)')
        ax.set_ylabel(f'log(1 + {EVENT_LABELS[b].lower()} events)')
        ax.grid(alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
    paths.extend(save_presentation_figure(fig, 'm0_event_correlations_original'))
    return paths


def plot_correlation_forest(corr):
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    spacing = .22
    base_y = np.arange(len(SAMPLES))[::-1] * 1.05
    for j, (a, b) in enumerate(PAIRS):
        rows = [corr.loc[(corr['sample'] == sample_name) &
                         (corr['transition_a'] == a) &
                         (corr['transition_b'] == b)].iloc[0] for sample_name, _ in SAMPLES]
        est = np.array([row['spearman_rho'] for row in rows], dtype=float)
        low = np.array([row['spearman_boot_ci_low'] for row in rows], dtype=float)
        high = np.array([row['spearman_boot_ci_high'] for row in rows], dtype=float)
        yy = base_y + (j - 1) * spacing
        valid = np.isfinite(est) & np.isfinite(low) & np.isfinite(high)
        ax.errorbar(est[valid], yy[valid], xerr=np.vstack((est[valid]-low[valid], high[valid]-est[valid])),
                    fmt='o', markersize=6, linewidth=1.6, capsize=3,
                    color=PAIR_COLORS[(a,b)], label=f'{EVENT_LABELS[a]}–{EVENT_LABELS[b]}')
    ax.axvline(0, color='#62727a', linestyle='--', linewidth=1)
    ax.set_yticks(base_y, [f'{SAMPLE_LABELS[name]} (n={int(corr.loc[corr["sample"] == name, "n"].iloc[0])})'
                           for name, _ in SAMPLES])
    ax.set_xlabel("Spearman's ρ (bootstrap 95% confidence interval)")
    ax.set_title('Event-count associations across family subsets', fontsize=14, fontweight='bold', loc='left')
    ax.grid(axis='x', alpha=.16)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower right', frameon=False, fontsize=9)
    fig.text(.13, .025, 'Subsets overlap and were selected partly using M0 event counts; differences are not formal between-sample tests.',
             fontsize=8, color='#56636a')
    fig.tight_layout(rect=[0, .045, 1, 1])
    return save_presentation_figure(fig, 'm0_correlations_across_samples')


def plot_raw_vs_partial(corr):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    x = np.arange(3)
    names = [f'{EVENT_LABELS[a]}–{EVENT_LABELS[b]}' for a,b in PAIRS]
    for ax, (sample_name, _) in zip(axes.flat, SAMPLES):
        rows = corr.loc[corr['sample'] == sample_name].set_index(['transition_a', 'transition_b'])
        raw = [rows.loc[pair, 'spearman_rho'] for pair in PAIRS]
        adjusted = [rows.loc[pair, 'partial_spearman_rho_family_size'] for pair in PAIRS]
        ax.bar(x-.18, raw, .36, color='#287b8e', label='Raw Spearman ρ')
        ax.bar(x+.18, adjusted, .36, color='#b46a35', label='Partial ρ (family size)')
        ax.axhline(0, color='#5a6269', linewidth=.75)
        ax.set_xticks(x, names, rotation=17, ha='right', fontsize=8)
        ax.set_title(SAMPLE_LABELS[sample_name], loc='left', fontweight='bold')
        ax.set_ylim(min(-.1, np.nanmin(raw+adjusted)-.1), 1)
        ax.grid(axis='y', alpha=.15)
        ax.spines[['top','right']].set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False)
    fig.suptitle('Raw and family-size-adjusted M0 event correlations', fontsize=14, fontweight='bold', y=1.06)
    fig.text(.08, .008, 'Partial coefficients shown as point estimates; no confidence intervals for partial correlations are plotted.',
             fontsize=8, color='#56636a')
    fig.tight_layout(rect=[0, .03, 1, .99])
    return save_presentation_figure(fig, 'm0_raw_vs_partial_correlations')


def plot_ternary_composition(df):
    # Barycentric vertices: Duplication at top; Gain bottom-left; Loss bottom-right.
    verts = np.array([[.5, np.sqrt(3)/2], [0, 0], [1, 0]])
    props = df[['fraction_dupl', 'fraction_gain', 'fraction_loss']].to_numpy(dtype=float)
    valid = np.isfinite(props).all(axis=1)
    positions = props[valid] @ verts
    totals = df.loc[valid, 'focal_total_events'].to_numpy(dtype=float)
    # Marker area indicates total inferred focal-event accumulation, capped for legibility.
    sizes = 24 + 65 * np.sqrt(totals / max(float(np.max(totals)), 1))
    fig, ax = plt.subplots(figsize=(8, 7.3))
    border = np.vstack([verts, verts[:1]])
    ax.plot(border[:, 0], border[:, 1], color='#3c5059', linewidth=1.25)
    for frac in [.25,.5,.75]:
        for index in range(3):
            q1 = verts[index]*frac + verts[(index+1)%3]*(1-frac)
            q2 = verts[index]*frac + verts[(index+2)%3]*(1-frac)
            ax.plot([q1[0],q2[0]], [q1[1],q2[1]], linestyle=':', color='#c8d0d4', linewidth=.7)
    ax.scatter(positions[:, 0], positions[:, 1], s=sizes, color='#287b8e', alpha=.65,
               edgecolor='white', linewidth=.35)
    ax.text(.5, np.sqrt(3)/2+.055, 'Duplication', ha='center', va='bottom', fontsize=11)
    ax.text(-.04,-.037,'Gain', ha='right', va='top', fontsize=11)
    ax.text(1.04,-.037,'Loss', ha='left', va='top', fontsize=11)
    ax.set_xlim(-.13,1.13)
    ax.set_ylim(-.09,1.01)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('M0 event composition across 95 families', fontsize=14, fontweight='bold', pad=18)
    ax.text(.5,-.075, 'Position: share of three focal events  |  Point size: total focal events',
            ha='center', fontsize=9, color='#56636a')
    if (~valid).any():
        ax.text(.5,-.11,f'{(~valid).sum()} families with undefined proportions (zero total) omitted',
                ha='center', fontsize=8)
    fig.tight_layout()
    return save_presentation_figure(fig, 'm0_family_event_composition')


def plot_presentation_figures(df, sample_frames, corr):
    """Create slide-ready figures solely from existing M0 data and results."""
    files = []
    files.extend(plot_distributions(sample_frames))
    files.extend(plot_original_correlations(sample_frames, corr))
    files.extend(plot_correlation_forest(corr))
    files.extend(plot_raw_vs_partial(corr))
    files.extend(plot_ternary_composition(df))
    return files

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not DATA.exists():
        raise FileNotFoundError(f'Missing unified file: {DATA}')
    if not METADATA.exists():
        raise FileNotFoundError(f'Missing family-size metadata: {METADATA}')

    raw = pd.read_csv(DATA)
    required = {'family_name', 'configuration', *('exp_events_' + x for x in ALL_EVENTS),
                *[flag for _, flag in SAMPLES if flag]}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f'Unified file missing columns: {sorted(missing)}')

    df = raw.loc[raw['configuration'].eq('M0_all_const')].copy()
    df['family_name'] = df['family_name'].astype(str).str.strip().str.lower()
    if len(df) != 95 or df['family_name'].nunique() != 95:
        raise ValueError(f'Expected 95 unique M0 families, found {len(df)} rows and '
                         f'{df.family_name.nunique()} unique families')
    if df[['exp_events_' + x for x in ALL_EVENTS]].isna().any().any():
        raise ValueError('M0 contains missing expected event counts')
    for _, flag in SAMPLES:
        if flag:
            df[flag] = df[flag].astype('boolean').fillna(False).astype(bool)

    metadata = pd.read_csv(METADATA)
    if not {'family_name', 'family_size'}.issubset(metadata.columns):
        raise ValueError('Metadata must have family_name and family_size columns')
    metadata = metadata[['family_name', 'family_size']].copy()
    metadata['family_name'] = metadata['family_name'].astype(str).str.strip().str.lower()
    if metadata['family_name'].duplicated().any():
        raise ValueError('Duplicate family names in metadata')
    df = df.merge(metadata, on='family_name', how='left', validate='one_to_one', suffixes=('', '_metadata'))
    if 'family_size_metadata' in df.columns:
        df['family_size'] = df['family_size_metadata']
        df = df.drop(columns=['family_size_metadata'])
    df['family_size'] = pd.to_numeric(df['family_size'], errors='coerce')
    if df['family_size'].isna().any():
        raise ValueError(f'Family size missing for: {df.loc[df.family_size.isna(), "family_name"].tolist()}')

    # Family-level event profiles: focal events only, not demi or base-number events.
    focal_cols = ['exp_events_' + event for event in EVENTS]
    df['focal_total_events'] = df[focal_cols].sum(axis=1)
    for event in EVENTS:
        df[f'fraction_{event}'] = np.where(df.focal_total_events > 0,
                 df[f'exp_events_{event}'] / df.focal_total_events, np.nan)
    df.to_csv(OUTPUT / 'm0_family_event_profiles.csv', index=False)

    rng = np.random.default_rng(SEED)
    descriptive = []
    results = []
    sample_frames = []
    for sample_name, flag in SAMPLES:
        subset = df if flag is None else df.loc[df[flag]]
        sample_frames.append((sample_name, subset))
        for event in ALL_EVENTS:
            v = subset[f'exp_events_{event}'].to_numpy(dtype=float)
            descriptive.append({
                'sample': sample_name, 'event': event, 'n': len(v),
                'mean': np.mean(v), 'median': np.median(v),
                'sd': np.std(v, ddof=1), 'q1': np.percentile(v, 25),
                'q3': np.percentile(v, 75), 'min': np.min(v), 'max': np.max(v),
                'n_zero': int(np.sum(v == 0))})
        for a, b in PAIRS:
            x = subset[f'exp_events_{a}'].to_numpy(dtype=float)
            y = subset[f'exp_events_{b}'].to_numpy(dtype=float)
            z = subset['family_size'].to_numpy(dtype=float)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', stats.ConstantInputWarning)
                sr = stats.spearmanr(x, y)
                pr = stats.pearsonr(x, y)
            ci_lo, ci_hi, n_valid = bootstrap_spearman(x, y, rng)
            partial_rho, partial_p = partial_spearman(x, y, z)
            results.append({
                'sample': sample_name, 'transition_a': a, 'transition_b': b,
                'n': len(subset), 'spearman_rho': sr.statistic,
                'spearman_p': sr.pvalue, 'spearman_boot_ci_low': ci_lo,
                'spearman_boot_ci_high': ci_hi, 'n_valid_boot': n_valid,
                'pearson_r': pr.statistic, 'pearson_p': pr.pvalue,
                'partial_spearman_rho_family_size': partial_rho,
                'partial_spearman_p_approx': partial_p})

    summary = pd.DataFrame(descriptive)
    summary.to_csv(OUTPUT / 'm0_event_distribution_summary.csv', index=False)
    corr = pd.DataFrame(results)
    # FDR is calculated separately within each of the four explicitly defined samples.
    for name, _ in SAMPLES:
        mask = corr['sample'].eq(name)
        corr.loc[mask, 'spearman_p_bh_within_sample'] = bh_fdr(corr.loc[mask, 'spearman_p'])
        corr.loc[mask, 'partial_p_bh_within_sample'] = bh_fdr(corr.loc[mask, 'partial_spearman_p_approx'])
    corr.to_csv(OUTPUT / 'm0_event_pair_correlations.csv', index=False)

    fig, axes = plt.subplots(4, 3, figsize=(13, 14), constrained_layout=True)
    for i, (sample_name, subset) in enumerate(sample_frames):
        for j, (a, b) in enumerate(PAIRS):
            ax = axes[i, j]
            x = subset[f'exp_events_{a}'].to_numpy(dtype=float)
            y = subset[f'exp_events_{b}'].to_numpy(dtype=float)
            ax.scatter(np.log1p(x), np.log1p(y), s=20, alpha=.7)
            rho = corr.loc[(corr['sample'] == sample_name) &
                          (corr['transition_a'] == a) &
                          (corr['transition_b'] == b), 'spearman_rho'].iloc[0]
            ax.set_title(f'{sample_name} (n={len(subset)}), Spearman rho={rho:.2f}', fontsize=9)
            ax.set_xlabel(f'log(1 + {a} events)')
            ax.set_ylabel(f'log(1 + {b} events)')
    fig.savefig(OUTPUT / 'm0_pairwise_event_scatterplots.png', dpi=200)
    fig.savefig(OUTPUT / 'm0_pairwise_event_scatterplots.pdf')
    plt.close(fig)

    presentation_files = plot_presentation_figures(df, sample_frames, corr)

    # Record a successful analysis run in the project's central and step logs.
    output_files = [
        OUTPUT / 'm0_family_event_profiles.csv',
        OUTPUT / 'm0_event_distribution_summary.csv',
        OUTPUT / 'm0_event_pair_correlations.csv',
        OUTPUT / 'm0_pairwise_event_scatterplots.png',
        OUTPUT / 'm0_pairwise_event_scatterplots.pdf',
        *presentation_files,
    ]
    log_run(
        step='transition_event_relationships',
        script=Path(__file__).resolve(),
        params={
            'run': 'm0_baseline',
            'data_file': str(DATA),
            'metadata_file': str(METADATA),
            'configuration': 'M0_all_const',
            'families': len(df),
            'sample_sizes': {name: len(subset) for name, subset in sample_frames},
            'event_types': ALL_EVENTS,
            'correlation_pairs': PAIRS,
            'n_bootstrap': N_BOOT,
            'random_seed': SEED,
            'fdr_scope': 'three event pairs, separately within each sample',
        },
        outputs=[str(path) for path in output_files],
        description='Explored M0 expected chromosome-number event counts and tested pairwise event-count associations across original and transition-specific family sets.',
        notes='Spearman, Pearson, family-size-adjusted partial Spearman, bootstrap 95% CIs, and BH-FDR. Filtered samples overlap and were selected partly by M0 event counts.',
        log_relative_path=Path('m0_baseline.log'),
    )

    print(f'\n[✓] M0 analysis saved to {OUTPUT}')
    print(f'[✓] Families: {len(df)}; bootstrap resamples: {N_BOOT}')
    for name, subset in sample_frames:
        print(f'  {name}: {len(subset)} families')
    print('\nPairwise correlations:')
    print(corr[['sample','transition_a','transition_b','n',
                'spearman_rho','spearman_p_bh_within_sample',
                'partial_spearman_rho_family_size']].round(4).to_string(index=False))
    print('\nSaved: m0_family_event_profiles.csv, m0_event_distribution_summary.csv, '
          'm0_event_pair_correlations.csv, m0_pairwise_event_scatterplots.png/.pdf')
    print(f'\nPresentation figures: {len(presentation_files)} files saved to {FIGURE_DIR}')
    print('\nNote: Filtered subsets were selected partly by M0 event counts; '
          'their correlations are conditional on that selection.')

if __name__ == '__main__':
    main()
