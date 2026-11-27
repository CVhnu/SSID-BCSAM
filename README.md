# SSID-BCSAM

Core research code for **SSID-BCSAM**, an image-dehazing model that combines the
SSID backbone with a **B-CSAM** color-calibration head.

This repository intentionally keeps only:

- the main SSID-BCSAM network;
- the haze synthesizer and style-fitting tool;
- the final validation-selected main-model weight;
- PSNR / SSIM / FSIM evaluation;
- JSON style parameters and evaluation config;
- training and one-file test code.

Datasets, generated images, logs, benchmark outputs, additional weights,
ablation models, and unrelated experiments are not included.

## Repository structure

```text
SSID-BCSAM/
├── configs/latest.yaml
├── data/
├── data_generation/
├── gcl/
├── models/model_cab_csam_l1.py
├── style_banks/
├── test/
│   ├── evaluate.py
│   ├── eval_config.json
│   └── README.md
├── tools/haze_fitting/
├── training/train_cab_csam_l1_monitor.py
└── weights/
    ├── ssid_bcsam_bs32_gen_best_psnr.pt
    ├── ssid_bcsam_bs32_gen_best_psnr.json
    ├── README.md
    └── SHA256SUMS
```

## Included weight

Only this checkpoint is included:

```text
weights/ssid_bcsam_bs32_gen_best_psnr.pt
```

It is the final weight selected by validation PSNR for the main BS32 run:

```text
epoch:        16
iteration:    2720
average PSNR: 20.41495278
average SSIM: 0.54885433
images:       308
```

These values are validation metrics, not test-set results. The last-iteration
checkpoint and the separate best-SSIM checkpoint are not included.

## Installation

```bash
python -m pip install -r requirements.txt
```

Training requires a CUDA GPU because the original VGG perceptual loss is
initialized on CUDA. Inference and testing can run on CPU, although CUDA is
recommended.

For testing, clone IQA-PyTorch to:

```text
external/IQA-PyTorch/
```

or pass `--iqa-root /path/to/IQA-PyTorch`.

## Expected test data layout

```text
examples/input/
├── RRSHID/
│   ├── thin_fog/test/{hazy,GT|gt|clear}
│   ├── moderate_fog/test/{hazy,GT|gt|clear}
│   └── thick_fog/test/{hazy,GT|gt|clear}
└── LHID_paired_same_name/TestingSet/
    ├── TestA/{hazy,clear}
    └── TestB/{hazy,clear}
```

## Test: PSNR / SSIM / FSIM

The test code is now a single file:

```text
test/evaluate.py
```

Check the final weight without datasets:

```bash
python -u test/evaluate.py --check-only --device cpu
```

Run a five-image smoke test:

```bash
CUDA_VISIBLE_DEVICES=0 python -u test/evaluate.py \
  --max-images 5 \
  --output-root outputs/smoke_psnr_ssim_fsim
```

Run the complete evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 python -u test/evaluate.py --resume
```

Only `psnr`, `ssim`, and `fsim` are enabled. Results are written to:

```text
outputs/SSID_CAB_CSAM_bs32_RRSHID_LHID_PSNR_SSIM_FSIM/
├── run_config.json
├── inference_manifest.csv
├── dehazed/
└── metrics/
    ├── per_image_metrics.csv
    └── summary_metrics.csv
```

See `test/README.md` for details.

## Training

```bash
python training/train_cab_csam_l1_monitor.py --help
```

Representative command:

```bash
python -u training/train_cab_csam_l1_monitor.py \
  --config configs/latest.yaml \
  --dataroot /path/to/paired_training_dataset \
  --output_path runs \
  --name ssid_bcsam \
  --epochs 300
```

The main model also supports `inference_only=True`, which skips the
discriminator, VGG loss, optimizers, and schedulers for evaluation.

## Haze synthesis

```bash
python data_generation/make_realstyle_mixed_dataset_from_json.py --help
python data_generation/make_lhid_v24_multidomain_dataset_final.py --help
python data_generation/make_ssid_offline_dataset.py --help
python tools/haze_fitting/fit_params_and_generate_variants.py --help
```

The JSON files in `style_banks/` are haze-style parameters. For example:

```bash
python data_generation/make_realstyle_mixed_dataset_from_json.py \
  --style_bank_rrshid_thin style_banks/rrshid_thin \
  --style_bank_rrshid_moderate style_banks/rrshid_moderate \
  --style_bank_rrshid_thick style_banks/rrshid_thick \
  --style_json_uav style_banks/uav/lhid_0002083_from_uav_sam1_uniform_v2.json \
  --style_json_rssd300 style_banks/rssd300/rssd300_005_grayblue_uniform_v2.json \
  --help
```

Remove the trailing `--help` and provide the required input/output arguments
shown by the help message.

## JSON files

- `style_banks/**/*.json`: haze synthesis parameters.
- `weights/ssid_bcsam_bs32_gen_best_psnr.json`: selected-weight metadata.
- `test/eval_config.json`: dataset, weight, and PSNR/SSIM/FSIM configuration.

## License

See `LICENSE` and `NOTICE.md`. Some source files retain third-party
non-commercial license notices, including NVIDIA-derived SSID code.

## Upstream project

- SSID: <https://github.com/CVhnu/SSID>
- Paper: *You Only Need Clear Images: Self-supervised Single Image Dehazing*
