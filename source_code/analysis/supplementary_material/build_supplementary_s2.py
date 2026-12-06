"""Build S2: exploratory transition frequencies (no informativeness filtering).

Run from project root:
    python -m source_code.analysis.supplementary_material.build_supplementary_s2
Dependencies: numpy, pandas, matplotlib, openpyxl.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[3]
TRANSITIONS = {
    'exp_events_loss': 'Descending dysploidy',
    'exp_events_dupl': 'Chromosome duplication',
    'exp_events_gain': 'Ascending dysploidy',
    'exp_events_demi': 'Demi-polyploidy',
    'exp_events_base_num': 'Base-number transitions',
}
EVENTS = list(TRANSITIONS)
FOCAL = EVENTS[:3]
SHORT = ['Descending\ndysploidy', 'Chromosome\nduplication',
         'Ascending\ndysploidy', 'Demi-\npolyploidy', 'Base-number\ntransitions']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_data(root):
    paths = [root / 'input_data/families_for_analysis.txt',
             root / 'input_data/families_for_analysis_metadata.csv',
             root / 'chromevol_parsed_results/parsed_results_M0_all_const.csv']
    families = paths[0].read_text().split()
    require(len(families) == len(set(families)) == 90, 'Expected 90 unique families')
    metadata, m0 = map(pd.read_csv, paths[1:])
    for name, table in [('Metadata', metadata), ('M0', m0)]:
        require(len(table) == 90 and table.family_name.is_unique and
                set(table.family_name) == set(families), f'{name}: cohort mismatch')
    require(set(m0.configuration) == {'M0_all_const'}, 'Wrong model configuration')
    require(set(m0.func_type_label) == {'constant'}, 'Wrong model function')
    m0[EVENTS] = m0[EVENTS].apply(pd.to_numeric, errors='raise')
    require(np.isfinite(m0[EVENTS].to_numpy()).all() and
            (m0[EVENTS] >= 0).all().all(), 'Invalid expected events')
    df = m0[['family_name'] + EVENTS].merge(metadata[['family_name', 'family_size']],
                                           on='family_name', validate='one_to_one')
    sizes = pd.to_numeric(df.family_size, errors='raise').to_numpy()
    require(np.isfinite(sizes).all() and (sizes == np.floor(sizes)).all() and
            (sizes > 0).all() and sizes.sum() == 20276, 'Invalid species counts')
    df['family_size'] = sizes.astype(int)
    for tr in ['loss', 'dupl', 'gain']:
        path = root / f'analysis/baseline_models/{tr}/{tr}_constant_features_summary.csv'
        baseline = pd.read_csv(path)
        require(len(baseline) == 90 and baseline.family_name.is_unique and
                set(baseline.family_name) == set(families), f'{tr}: baseline cohort mismatch')
        joined = df[['family_name', f'exp_events_{tr}']].merge(
            baseline[['family_name', 'tested_transition_num_of_events']],
            on='family_name', validate='one_to_one')
        require(np.allclose(joined[f'exp_events_{tr}'], joined.tested_transition_num_of_events,
                            rtol=1e-8, atol=1e-8), f'{tr}: baseline mismatch')
        paths.append(path)
        print(f'PASS: {tr} baseline agreement (90/90)')
    df['total'] = df[EVENTS].sum(axis=1)
    df['focal'] = df[FOCAL].sum(axis=1)
    require((df.total > 0).all(), 'Unexpected zero family total')
    df['focal_pct'] = 100 * df.focal / df.total
    return df.sort_values('family_name').reset_index(drop=True), paths


def make_tables(df):
    total = df.total.sum()
    focal = df.focal.sum()
    rows = []
    for col, name in TRANSITIONS.items():
        x = df[col]
        q1, q3 = x.quantile([.25, .75])
        rows.append({'Transition': name, 'Number of families': len(x),
                     'Total expected events': x.sum(),
                     'Percentage of all events': 100*x.sum()/total,
                     'Mean': x.mean(), 'Median': x.median(), 'SD': x.std(ddof=1),
                     'Q1': q1, 'Q3': q3, 'IQR': q3-q1,
                     'Minimum': x.min(), 'Maximum': x.max()})
    summary = pd.DataFrame(rows)
    family = df[['family_name','family_size'] + EVENTS + ['total','focal','focal_pct']].copy()
    family['family_name'] = family.family_name.str.capitalize()
    family = family.rename(columns={'family_name':'Family','family_size':'Number of species',
        **TRANSITIONS, 'total':'Total expected events', 'focal':'Focal expected events',
        'focal_pct':'Within-family focal percentage'})
    definitions = pd.DataFrame([
        ('Dataset', '90 angiosperm families; 20,276 sampled species.'),
        ('Model', 'M0_all_const: family-specific ChromEvol constant-rate model, with all five transition types.'),
        ('Family', 'Angiosperm family included in the analyzed dataset.'),
        ('Number of species', 'Number of sampled species in the corresponding family phylogeny.'),
        *[(name, f'Expected number of events across the family phylogeny; parsed column: {col}.') for col,name in TRANSITIONS.items()],
        ('Total expected events', 'Sum across all five transition types for a family, or sum across families for a transition in the summary.'),
        ('Focal expected events', 'Sum of expected descending dysploidy, chromosome duplication and ascending dysploidy events.'),
        ('Within-family focal percentage', '100 times the focal expected events divided by the total expected events within that family.'),
        ('Percentage of all events', '100 times the total for a transition divided by the combined total for all five transitions across all families.'),
        ('Number of families', 'Number of family-specific event estimates used to summarize each transition.'),
        ('Mean and median', 'Descriptive statistics of expected counts across families; each family receives equal weight.'),
        ('SD', 'Sample standard deviation across families (N-1 denominator).'),
        ('Q1, Q3, IQR', '25th and 75th percentiles (linear interpolation); IQR = Q3 minus Q1.'),
        ('Minimum and maximum', 'Smallest and largest family-level expected event count.'),
        ('Expected event counts', 'Model-inferred expectations, not directly observed event counts or evolutionary rates; fractional values are expected.'),
        ('Source data', 'chromevol_parsed_results/parsed_results_M0_all_const.csv; input_data/families_for_analysis_metadata.csv; input_data/families_for_analysis.txt.')
    ], columns=['Variable','Definition'])
    require(np.isclose(summary['Percentage of all events'].sum(), 100), 'Percentages do not sum to 100')
    require(set(summary.nlargest(3, 'Total expected events').Transition) == {TRANSITIONS[c] for c in FOCAL}, 'Unexpected transition ranking')
    # Compare against the previously verified values (rounded to 3 decimals).
    expected = [5336.788, 4030.278, 2406.905, 1805.467, 461.529]
    require(np.allclose(summary['Total expected events'], expected, rtol=0, atol=.00051), 'Transition totals differ from verified manuscript values')
    for actual, target, label in [(total,14040.967,'All events'),(focal,11773.971,'Focal events'),(100*focal/total,83.854,'Focal percentage'),(df.focal_pct.median(),83.122,'Median within-family focal percentage')]:
        require(np.isclose(actual,target,rtol=0,atol=.00051), f'{label}: expected {target}, found {actual}')
        print(f'PASS: {label}: {actual:.3f}')
    return family, summary, definitions


def export_workbook(out, tables):
    path = out / 'Supplementary_Material_S2.xlsx'
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = 'B2'
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color='FFFFFF')
                cell.fill = PatternFill('solid', fgColor='274C65')
                cell.alignment = Alignment(wrap_text=True, vertical='center')
            ws.row_dimensions[1].height = 44
            for i, col in enumerate(table.columns, 1):
                width = max(len(col)+2, int(table[col].astype(str).str.len().max())+2)
                ws.column_dimensions[get_column_letter(i)].width = min(34, max(12,width))
            if name == 'Definitions':
                ws.column_dimensions['A'].width = 39
                ws.column_dimensions['B'].width = 100
                for row in ws.iter_rows(min_row=2):
                    for cell in row:
                        cell.alignment = Alignment(wrap_text=True, vertical='center')
                    ws.row_dimensions[row[0].row].height = 42
            else:
                ws.column_dimensions['A'].width = 29
                for row in ws.iter_rows(min_row=2):
                    for cell in row:
                        if isinstance(cell.value, float):
                            cell.number_format = '0.000'
    # Read back every sheet and check exported values, not only dimensions.
    actual = pd.read_excel(path, sheet_name=None)
    require(list(actual) == list(tables), 'Workbook sheet mismatch')
    for name, table in tables.items():
        pd.testing.assert_frame_equal(actual[name], table, check_dtype=False, rtol=1e-12, atol=1e-12)
    print('PASS: Workbook read-back validation')


def plot(df, summary, out, grayscale=False):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    colors = (['#444444']*3 + ['#C5C5C5']*2 if grayscale else
              ['#367B91']*3 + ['#B9B9B9']*2)
    pos = np.arange(5)
    fig, (a,b) = plt.subplots(2,1, figsize=(7.2,6.4), constrained_layout=True,
                              gridspec_kw={'height_ratios':[1,1.25]})
    percentages = summary['Percentage of all events'].to_numpy()
    bars = a.barh(pos, percentages, color=colors, edgecolor='0.25', linewidth=.6)
    a.set_yticks(pos, list(TRANSITIONS.values()))
    a.invert_yaxis()
    a.set_xlim(0, max(percentages)*1.27)
    a.set_xlabel('Percentage of all expected events (%)')
    a.set_title('A   Overall transition frequencies', loc='left', fontweight='bold')
    for bar,pct in zip(bars,percentages):
        a.text(pct+.55,bar.get_y()+bar.get_height()/2,f'{pct:.1f}%',va='center')
    # Compute boxplot statistics in original units, then transform for display.
    boxes = []
    for col in EVENTS:
        x = df[col].to_numpy()
        q1,med,q3 = np.quantile(x,[.25,.5,.75]); iqr=q3-q1
        lo=x[x>=q1-1.5*iqr].min(); hi=x[x<=q3+1.5*iqr].max()
        boxes.append(dict(q1=np.log1p(q1), med=np.log1p(med),q3=np.log1p(q3),
                          whislo=np.log1p(lo),whishi=np.log1p(hi),fliers=[]))
    bp=b.bxp(boxes,positions=pos,widths=.52,patch_artist=True,showfliers=False,
             medianprops={'color':'black','linewidth':1.4})
    for patch,c in zip(bp['boxes'],colors):
        patch.set_facecolor(c); patch.set_alpha(.65)
    rng=np.random.default_rng(42)
    for i,col in enumerate(EVENTS):
        b.scatter(i+rng.uniform(-.17,.17,len(df)),np.log1p(df[col]),s=10,
                  color='0.18',alpha=.38,linewidths=0)
    ticks=np.array([0,1,5,10,25,50,100,250,500])
    b.set_yticks(np.log1p(ticks),[str(t) for t in ticks])
    b.set_ylim(-.12,np.log1p(df[EVENTS].max().max())+.23)
    b.set_xticks(pos,SHORT)
    b.set_ylabel('Expected events per family\n(log(1 + x) scale)')
    b.set_title('B   Distribution across families',loc='left',fontweight='bold')
    suffix='grayscale' if grayscale else 'color'
    for ext in ['pdf','svg','png']:
        fig.savefig(out/f'Figure_S2_{suffix}.{ext}',dpi=600,facecolor='white')
    plt.close(fig)


def write_text(df, summary, out, paths, root):
    total=df.total.sum(); focal=df.focal.sum()
    frequencies=', '.join(f'{r["Transition"].lower()} ({r["Percentage of all events"]:.1f}%)' for _,r in summary.iterrows())
    text=("# Supplementary Material S2. Exploratory analysis of chromosome-number transition frequencies\n\n"
          "## Methods\n\n"
          "We examined the expected numbers of events inferred under the family-specific Constant model for each of the 90 angiosperm families. For each of the five transition types, we summed expected event counts across families, calculated its percentage of the combined expected event count across all five types, and summarized the distribution of expected counts among families.\n\n"
          "## Results\n\n"
          f"In descending order of total expected event counts, the transition types were {frequencies}. Collectively, chromosome duplication, ascending dysploidy and descending dysploidy accounted for {100*focal/total:.1f}% of all expected events. These three transition types were selected for the subsequent investigation of chromosome-number dependence based on their overall inferred frequencies.\n\n"
          "**Figure S2. Relative frequencies of chromosome-number transitions.** Expected event counts were inferred under the Constant model across 90 angiosperm families. (A) Percentage of the combined expected event count across all five transition types attributable to each transition type. (B) Distribution of expected event counts across families. Points represent individual families; boxes span the interquartile range, lines indicate medians, and whiskers extend to the most extreme observations within 1.5 times the interquartile range. Counts are displayed on a log(1 + x) scale, with tick labels in original units. Dark shading denotes the three focal transitions; light shading denotes the remaining two.\n\n"
          "**Supplementary workbook S2.** Family-specific expected event counts, transition-level descriptive statistics and variable definitions.\n")
    (out/'S2_supplementary_text.md').write_text(text,encoding='utf-8')
    report=[f'Families: {len(df)}',f'Species: {df.family_size.sum()}', 'Model: M0_all_const',
            f'All expected events: {total:.9f}', f'Focal expected events: {focal:.9f}',
            f'Focal percentage: {100*focal/total:.9f}',f'Median within-family focal percentage: {df.focal_pct.median():.9f}',
            '',summary.to_string(index=False),'', 'Focal-only percentages (for main Results; not the S2 denominator):']
    report += [f'{TRANSITIONS[c]}: {100*df[c].sum()/focal:.6f}%' for c in FOCAL]
    report += ['', 'Input SHA-256 checksums:']
    report += [f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}' for p in paths]
    (out/'S2_analysis_report.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=ROOT)
    parser.add_argument('--output-dir',type=Path,default=None)
    args=parser.parse_args()
    root=args.project_root.resolve()
    out=args.output_dir or root/'analysis/supplementary_material/S2'
    df,paths=load_data(root)
    family,summary,definitions=make_tables(df)
    out.mkdir(parents=True,exist_ok=True)
    tables={'Family expected events':family,'Transition summary':summary,'Definitions':definitions}
    for table,name in zip(tables.values(),['S2_family_expected_events.csv','S2_transition_summary.csv','S2_definitions.csv']):
        table.to_csv(out/name,index=False)
    export_workbook(out,tables)
    for grayscale in [False,True]:
        plot(df,summary,out,grayscale)
    write_text(df,summary,out,paths,root)
    print(f'SUCCESS: Supplementary Material S2 generated in {out.resolve()}')


if __name__=='__main__':
    main()
