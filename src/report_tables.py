"""Prints the test results with 95% bootstrap intervals from runs\final_test_results.csv."""
import pandas as pd

r = pd.read_csv('runs/final_test_results.csv')
r['AUROC'] = [f'{a:.2f} ({b:.2f}-{c:.2f})' for a, b, c in zip(r.auroc, r.auroc_lo, r.auroc_hi)]
r['flagged %'] = [f'{100*a:.0f} ({100*b:.0f}-{100*c:.0f})' for a, b, c in zip(r.flagged, r.flagged_lo, r.flagged_hi)]
r['false alarms %'] = [f'{100*a:.1f} ({100*b:.1f}-{100*c:.1f})' for a, b, c in zip(r.far, r.far_lo, r.far_hi)]
for g in sorted(r.group.unique()):
    s = r[r.group == g]
    print('\n=====', g, '=====')
    for col in ['AUROC', 'flagged %', 'false alarms %']:
        print('\n' + col)
        print(s.pivot(index='method', columns='period', values=col).to_string())