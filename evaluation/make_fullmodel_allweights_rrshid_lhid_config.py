from pathlib import Path
import json
import re

ROOT = Path('.').resolve()
BASE_CFG = ROOT / 'SSID_csam-complete_benchmark' / 'dehaze_benchmark_config.json'
CKPT_DIR = ROOT / 'examples/output/training_runs/checkpoints/SSID_CAB_CSAM_h24_g005/checkpoints'
OUT_CFG = ROOT / 'SSID_csam-complete_benchmark' / 'fullmodel_allweights_rrshid_lhid_3metrics.json'

if not BASE_CFG.is_file():
    raise FileNotFoundError(f'Base config not found: {BASE_CFG}')
if not CKPT_DIR.is_dir():
    raise FileNotFoundError(f'Checkpoint directory not found: {CKPT_DIR}')

with BASE_CFG.open('r', encoding='utf-8') as f:
    cfg = json.load(f)

model = cfg['models']['ssid_cab_csam']
model['module_file'] = 'model_cab_csam_l1_evalfix.py'
model.setdefault('config_overrides', {})
model['config_overrides'].update({
    'use_csam': True,
    'csam_hidden_channels': 24,
    'csam_gamma_init': 0.005,
    'csam_gamma_max': 0.08,
    'csam_aux_w': 0.5,
    'csam_color_w': 0.5,
    'csam_luma_w': 0.25,
    'inference_only': True,
})
model['inference_method'] = 'sample'
model['output_range'] = 'minus1_1'
model['checkpoint_target'] = 'generator'
model['generator_attribute'] = 'gen'
model['strict_load'] = False

gen_files = list(CKPT_DIR.glob('gen_*.pt'))

def sort_key(p: Path):
    stem = p.stem
    if stem == 'gen_best_val_psnr':
        return (0, 0, stem)
    if stem == 'gen_best_val_ssim':
        return (0, 1, stem)
    m = re.fullmatch(r'gen_(\d+)', stem)
    if m:
        return (1, int(m.group(1)), stem)
    return (2, 0, stem)

gen_files = sorted(gen_files, key=sort_key)
if not gen_files:
    raise RuntimeError(f'No gen_*.pt files found in {CKPT_DIR}')

checkpoints = []
for p in gen_files:
    rel = p.relative_to(ROOT).as_posix()
    label = 'full_' + re.sub(r'[^A-Za-z0-9_.-]+', '_', p.stem)
    checkpoints.append({
        'label': label,
        'model': 'ssid_cab_csam',
        'path': rel,
        'enabled': True,
    })

cfg['checkpoints'] = checkpoints
cfg['paths']['output_root'] = 'examples/output/FullModel_AllWeights_RRSHID_LHID_3metrics'

cfg.setdefault('metrics', {})
cfg['metrics']['fr_metrics'] = ['psnr', 'ssim', 'fsim']
cfg['metrics']['nr_metrics'] = []
cfg['metrics']['include_exact_paper_metrics_when_available'] = False
cfg['metrics']['enable_fid'] = False
cfg['metrics'].setdefault('image_rankings', {})
cfg['metrics']['image_rankings']['enabled'] = False

with OUT_CFG.open('w', encoding='utf-8') as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
    f.write('\n')

print(f'Generated: {OUT_CFG}')
print(f'Generator checkpoints found: {len(checkpoints)}')
for item in checkpoints:
    print(f"  {item['label']}: {item['path']}")
