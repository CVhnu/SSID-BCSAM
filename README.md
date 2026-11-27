# SSID-BCSAM

Core research code for **SSID-BCSAM**, an image-dehazing model combining the
SSID backbone with a **B-CSAM** color-calibration head.

The repository keeps the main network, haze synthesizer, training code, the
final selected model weight, and one PSNR/SSIM/FSIM test script.

## Structure

```text
SSID-BCSAM/
├── configs/latest.yaml
├── data/
├── data_generation/
├── gcl/
├── models/model_cab_csam_l1.py
├── style_banks/
├── test/evaluate.py
├── tools/haze_fitting/
├── training/train_cab_csam_l1_monitor.py
└── weights/ssid_bcsam_final.pt
```

`test/` contains exactly one file: the test code. `weights/` contains exactly
one file: the actual model weight.

## Final weight

```text
weights/ssid_bcsam_final.pt
```

This is the main BS32 checkpoint selected by validation PSNR:

```text
source:       gen_best_val_psnr.pt
epoch:        16
iteration:    2720
average PSNR: 20.41495278
average SSIM: 0.54885433
images:       308
```

The validation metrics are not test-set results.

## Installation

```bash
python -m pip install -r requirements.txt
```

Training requires a CUDA GPU. Inference can run on CPU, although CUDA is
recommended.

For testing, clone IQA-PyTorch to `external/IQA-PyTorch/`, or pass
`--iqa-root /path/to/IQA-PyTorch`.

## Test data layout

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

## PSNR / SSIM / FSIM

Check the final weight without datasets:

```bash
python -u test/evaluate.py --check-only --device cpu
```

Five-image smoke test:

```bash
CUDA_VISIBLE_DEVICES=0 python -u test/evaluate.py \
  --max-images 5 \
  --output-root outputs/smoke_psnr_ssim_fsim
```

Full test:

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

The main model supports `inference_only=True`, which skips the discriminator,
VGG loss, optimizers, and schedulers during testing.

## Haze synthesis

```bash
python data_generation/make_realstyle_mixed_dataset_from_json.py --help
python data_generation/make_lhid_v24_multidomain_dataset_final.py --help
python data_generation/make_ssid_offline_dataset.py --help
python tools/haze_fitting/fit_params_and_generate_variants.py --help
```

The JSON files in `style_banks/` are haze synthesis parameters.

## License

See `LICENSE` and `NOTICE.md`. Some source files retain third-party
non-commercial license notices, including NVIDIA-derived SSID code.

## Upstream project

- SSID: <https://github.com/CVhnu/SSID>
- Paper: *You Only Need Clear Images: Self-supervised Single Image Dehazing*
