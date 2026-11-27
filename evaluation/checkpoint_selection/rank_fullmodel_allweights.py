""""
读取所有 checkpoint 的 RRSHID/LHID PSNR、SSIM、FSIM，
按论文的 subset-average 方式算平均并排序，主要用于挑选 checkpoint。
"""
from pathlib import Path
import csv
import math

ROOT = Path('.').resolve()
SUMMARY = ROOT / 'examples/output/FullModel_AllWeights_RRSHID_LHID_3metrics/metrics/summary_metrics.csv'
OUT = SUMMARY.parent / 'paper_style_checkpoint_comparison.csv'

if not SUMMARY.is_file():
    raise FileNotFoundError(f'Summary file not found: {SUMMARY}')

with SUMMARY.open('r', encoding='utf-8', newline='') as f:
    rows = list(csv.DictReader(f))

# Keep dataset-level means only; paper averages are equal-weight averages of subsets.
rows = [r for r in rows if r.get('scope') == 'dataset']

metric_alias = {
    'psnr': ('psnr',),
    'ssim': ('ssim',),
    'fsim': ('fsim',),
}

def canonical_metric(name):
    low = (name or '').lower()
    # Avoid matching ms_ssim as ssim.
    if low.endswith('psnr'):
        return 'psnr'
    if low.endswith('fsim') and not low.endswith('frfsim'):
        return 'fsim'
    if low.endswith('ssim') and not low.endswith('ms_ssim'):
        return 'ssim'
    return None

vals = {}
for r in rows:
    metric = canonical_metric(r.get('metric'))
    if metric is None:
        continue
    ckpt = r['checkpoint']
    ds = r['name']
    try:
        mean = float(r['mean'])
    except Exception:
        continue
    vals.setdefault(ckpt, {}).setdefault(ds, {})[metric] = mean

rr_sets = ['RRSHID_thin', 'RRSHID_moderate', 'RRSHID_thick']
lh_sets = ['LHID_TestA', 'LHID_TestB']

def avg_for(ckpt, datasets, metric):
    xs = []
    for ds in datasets:
        v = vals.get(ckpt, {}).get(ds, {}).get(metric)
        if v is None or not math.isfinite(v):
            return None
        xs.append(v)
    return sum(xs) / len(xs)

records = []
for ckpt in sorted(vals):
    rec = {'checkpoint': ckpt}
    for metric in ('psnr', 'ssim', 'fsim'):
        rec[f'RRSHID_{metric}'] = avg_for(ckpt, rr_sets, metric)
        rec[f'LHID_{metric}'] = avg_for(ckpt, lh_sets, metric)
    records.append(rec)

baseline_name = 'full_gen_best_val_psnr'
baseline = next((r for r in records if r['checkpoint'] == baseline_name), None)
for rec in records:
    for dataset in ('RRSHID', 'LHID'):
        for metric in ('psnr', 'ssim', 'fsim'):
            key = f'{dataset}_{metric}'
            dkey = f'delta_vs_bestpsnr_{key}'
            if baseline and rec[key] is not None and baseline[key] is not None:
                rec[dkey] = rec[key] - baseline[key]
            else:
                rec[dkey] = None

# Sort by RRSHID PSNR first, then LHID PSNR.
def sort_key(r):
    a = r['RRSHID_psnr'] if r['RRSHID_psnr'] is not None else float('-inf')
    b = r['LHID_psnr'] if r['LHID_psnr'] is not None else float('-inf')
    return (a, b)
records.sort(key=sort_key, reverse=True)

fields = ['checkpoint']
for dataset in ('RRSHID', 'LHID'):
    for metric in ('psnr', 'ssim', 'fsim'):
        fields.append(f'{dataset}_{metric}')
for dataset in ('RRSHID', 'LHID'):
    for metric in ('psnr', 'ssim', 'fsim'):
        fields.append(f'delta_vs_bestpsnr_{dataset}_{metric}')

with OUT.open('w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for r in records:
        out = dict(r)
        for k, v in list(out.items()):
            if isinstance(v, float):
                out[k] = f'{v:.6f}'
        w.writerow(out)

print(f'Saved: {OUT}')
print('\nTop checkpoints by paper-style equal-subset averages:')
for dataset in ('RRSHID', 'LHID'):
    for metric in ('psnr', 'ssim', 'fsim'):
        key = f'{dataset}_{metric}'
        valid = [r for r in records if r[key] is not None]
        if not valid:
            continue
        best = max(valid, key=lambda r: r[key])
        print(f'  {key}: {best["checkpoint"]} = {best[key]:.6f}')

if baseline:
    print('\nBaseline full_gen_best_val_psnr:')
    print('  RRSHID:', baseline['RRSHID_psnr'], baseline['RRSHID_ssim'], baseline['RRSHID_fsim'])
    print('  LHID  :', baseline['LHID_psnr'], baseline['LHID_ssim'], baseline['LHID_fsim'])
else:
    print('\nWarning: baseline full_gen_best_val_psnr not found in results.')
