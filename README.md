# SSID-BCSAM

Research code for image dehazing based on the SSID model with a **B-CSAM**
color-calibration head.

The B-CSAM branch combines color-guided channel self-attention, local
depthwise convolution, and a bounded residual correction. The repository also
contains the corresponding no-bounds ablation, training scripts, multi-style
haze synthesis tools, style banks, and benchmark/evaluation code.

> **Repository scope:** this Git repository contains source code, configuration,
> style parameters, and documentation only. It does **not** include datasets,
> generated images, training outputs, checkpoints, or model weights.

## Highlights

- SSID backbone with an optional B-CSAM color-calibration residual head.
- Bounded residual control with learnable gamma and a configurable maximum.
- No-bounds B-CSAM ablation for controlled comparison.
- JSON-driven multi-style haze synthesis.
- Benchmark scripts for RRSHID, LHID, RICE1, RSID, DHID, and Haze1k.
- PyIQA-based PSNR, SSIM, FSIM, LPIPS, DISTS, NIQE, and related metrics.
- Standalone complexity and checkpoint-selection utilities.

## Repository layout

| Path | Purpose |
| --- | --- |
| `models/` | SSID and SSID-BCSAM model definitions |
| `training/` | Training and validation scripts, including no-bounds ablation |
| `data/` | Dataset loaders and a native evaluation bundle |
| `gcl/` | GAN, discriminator, and utility code used by SSID |
| `data_generation/` | Offline and mixed-style synthetic dataset generation |
| `tools/` | Haze parameter fitting and visualization tools |
| `style_bank_*/` | JSON haze-style parameter banks |
| `SSID_csam-complete_benchmark/` | Unified full-model evaluation scripts |
| `SSID_CAB_CSAM_*_benchmark/` | SSID-BCSAM benchmark configurations and runners |
| `SSID_CAB_ablation_*` | CAB/CSAM ablation configurations |
| `controlled_haze_branch_experiments/` | Controlled haze appearance experiments |
| `woHARM_experiment/` | Haze-generation experiment workflow |
| `evaluation/` | Metrics, FID preparation, and checkpoint ranking |
| `unified_eval_tools/` | Reusable evaluation helpers |
| `docs/` | Upstream project documentation |

## Installation

The code is written for Python and PyTorch. Install the Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

Install a PyTorch build appropriate for your CUDA version if the generic
dependency resolver does not select the correct one.

For the unified benchmark scripts, clone PyIQA into:

```text
external/IQA-PyTorch/
```

The relative paths in the JSON configurations assume this layout. If PyIQA is
already installed as a package, adjust `iqa_pytorch_root` in the relevant JSON
configuration or install the repository there.

## Expected local data layout

Datasets and weights are intentionally excluded from Git. A typical local
workspace looks like:

```text
SSID-BCSAM/
├── examples/
│   ├── input/
│   └── output/
├── pretrained/
│   └── SSID.pt
└── external/
    └── IQA-PyTorch/
```

The benchmark configurations use test-only directories where applicable. See
the individual `README_使用说明.md` files in each benchmark directory for the
expected dataset names and folder structure.

## Quick checks

Compile every Python file:

```bash
python -m compileall .
```

Validate all JSON configurations:

```bash
find . -name '*.json' -print0 | xargs -0 -n1 python -m json.tool >/dev/null
```

List the main training options:

```bash
python training/train_cab_csam_l1_monitor.py --help
```

List the B-CSAM benchmark options:

```bash
python SSID_CAB_CSAM_bs32_RRSHID_LHID_eval/evaluate_bs32_rrshid_lhid.py --help
```

## Training

A representative training invocation is:

```bash
python -u training/train_cab_csam_l1_monitor.py   --config configs/latest.yaml   --dataroot /path/to/paired_dataset   --output_path runs   --name ssid_bcsam   --epochs 300
```

Use `--help` to inspect the validation, checkpoint, CSAM-monitoring, and
resume-related options. The no-bounds ablation is launched from
`training/ablations/train_cab_csam_l1_nobounds.py`.

## Evaluation

The primary RRSHID/LHID evaluator is:

```bash
python -u SSID_CAB_CSAM_bs32_RRSHID_LHID_eval/evaluate_bs32_rrshid_lhid.py   --weights full_model=/path/to/gen_best_val_psnr.pt   --only-datasets RRSHID_thin RRSHID_moderate RRSHID_thick LHID_TestA LHID_TestB
```

For the config-driven unified benchmark:

```bash
python -u SSID_csam-complete_benchmark/evaluate_dehazing_benchmarks.py   --config SSID_csam-complete_benchmark/ssid_benchmark_config.json   --stage all
```

## Haze synthesis

The style banks contain JSON parameters used by the synthesis tools. Example
tools include:

```bash
python tools/haze_fitting/fit_params_and_generate_variants.py --help
python data_generation/make_realstyle_mixed_dataset_from_json.py --help
python data_generation/make_lhid_v24_multidomain_dataset_final.py --help
```

Generated images, style-fit diagnostics, and datasets should be written outside
Git-tracked paths such as `examples/output/`.

## Data and weights

The following files are intentionally not tracked:

- source and target datasets;
- generated hazy images and visualization maps;
- training checkpoints and pretrained weights;
- benchmark CSV/JSON results and logs;
- archives of previous experiment runs.

Publish weights through GitHub Releases or an external download location, and
document the checksum and model configuration used for each release.

## License and third-party notices

See `LICENSE`, `NOTICE.md`, and `docs/UPSTREAM_SSID_README.md`.

This project builds on the SSID codebase. Some source files retain their
original copyright and license headers, including third-party non-commercial
license notices. Those notices continue to apply to the corresponding files.
Do not assume that the repository-level license overrides third-party terms.

## Upstream project

- SSID: <https://github.com/CVhnu/SSID>
- Paper: *You Only Need Clear Images: Self-supervised Single Image Dehazing*
