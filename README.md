# SSID-BCSAM

Core research code for **SSID-BCSAM**, an image-dehazing model that combines the
SSID backbone with a **B-CSAM** color-calibration head.

This repository is intentionally limited to the components needed to understand,
train, synthesize data for, and test the main model:

- main SSID-BCSAM network;
- JSON-driven haze synthesizer and style-fitting tool;
- main-model generator weights;
- PSNR / SSIM / FSIM evaluation;
- JSON style parameters and weight metadata;
- training and test code.

Datasets, generated images, benchmark outputs, logs, additional baselines, and
ablation models are not included.

## Repository structure

```text
SSID-BCSAM/
├── configs/
│   └── latest.yaml                 # main training/model configuration
├── data/
│   ├── aligned_dataset.py
│   ├── aligned_dataset_rs_airlight_v23_graydark.py
│   ├── base_dataset.py
│   └── image_folder.py
├── data_generation/
│   ├── make_lhid_v24_multidomain_dataset_final.py
│   ├── make_realstyle_mixed_dataset_from_json.py
│   └── make_ssid_offline_dataset.py
├── gcl/                            # GAN/model utilities required by SSID
├── models/
│   └── model_cab_csam_l1.py        # main SSID-BCSAM network
├── style_banks/
│   ├── rrshid_thin/
│   ├── rrshid_moderate/
│   ├── rrshid_thick/
│   ├── rssd300/
│   └── uav/
├── test/
│   ├── evaluate_bs32_rrshid_lhid.py
│   ├── evaluate_csam_benchmarks.py
│   ├── model_cab_csam_l1_evalfix.py
│   ├── check_csam_checkpoints.py
│   └── eval_config.json
├── tools/
│   └── haze_fitting/
├── training/
│   └── train_cab_csam_l1_monitor.py
└── weights/
    ├── ssid_bcsam_bs32_gen_best_psnr.pt
    ├── ssid_bcsam_bs32_gen_best_ssim.pt
    └── ssid_bcsam_bs32_gen_final_00012160.pt
```

## Included weights

| File | Purpose |
| --- | --- |
| `weights/ssid_bcsam_bs32_gen_best_psnr.pt` | Main checkpoint selected by validation PSNR; default test weight |
| `weights/ssid_bcsam_bs32_gen_best_ssim.pt` | Main checkpoint selected by validation SSIM |
| `weights/ssid_bcsam_bs32_gen_final_00012160.pt` | Final generator checkpoint of the BS32 run |

The best checkpoints were selected at epoch 16 / iteration 2720 on the local
RRSHID validation split. Their metadata is stored in the matching `.json` files.
The validation numbers are not test-set results.

Checksums are provided in `weights/SHA256SUMS`.

## Installation

```bash
python -m pip install -r requirements.txt
```

Install the PyTorch build appropriate for your CUDA version. Training requires a
CUDA GPU because the original VGG perceptual loss is initialized on CUDA.

For the test pipeline, clone IQA-PyTorch to the expected location:

```text
external/IQA-PyTorch/
```

Alternatively, pass `--iqa-root /path/to/IQA-PyTorch` to the evaluator.

## Expected data layout

Datasets are not tracked. The test script expects:

```text
examples/input/
├── RRSHID/
│   ├── thin_fog/test/{hazy,GT}
│   ├── moderate_fog/test/{hazy,clear}
│   └── thick_fog/test/{hazy,GT}
└── LHID_paired_same_name/TestingSet/
    ├── TestA/{hazy,clear}
    └── TestB/{hazy,clear}
```

GT directory candidates include `GT`, `gt`, and `clear` for RRSHID, matching the
original evaluation code.

## Training

Inspect the options:

```bash
python training/train_cab_csam_l1_monitor.py --help
```

Representative command:

```bash
python -u training/train_cab_csam_l1_monitor.py   --config configs/latest.yaml   --dataroot /path/to/paired_training_dataset   --output_path runs   --name ssid_bcsam   --epochs 300
```

## Haze synthesis

The JSON files under `style_banks/` are haze-style parameter banks, not training
configuration. List the tool options with:

```bash
python data_generation/make_realstyle_mixed_dataset_from_json.py --help
python data_generation/make_lhid_v24_multidomain_dataset_final.py --help
python data_generation/make_ssid_offline_dataset.py --help
python tools/haze_fitting/fit_params_and_generate_variants.py --help
```

The mixed-style generator requires paths for the five style sources, for example:

```bash
python data_generation/make_realstyle_mixed_dataset_from_json.py   --style_bank_rrshid_thin style_banks/rrshid_thin   --style_bank_rrshid_moderate style_banks/rrshid_moderate   --style_bank_rrshid_thick style_banks/rrshid_thick   --style_json_uav style_banks/uav/lhid_0002083_from_uav_sam1_uniform_v2.json   --style_json_rssd300 style_banks/rssd300/rssd300_005_grayblue_uniform_v2.json   --help
```

Remove the trailing `--help` and supply the dataset/output arguments shown by the
help message when running the full synthesis.

## PSNR / SSIM / FSIM testing

The main entrypoint enables exactly these three metrics:

```bash
python -u test/evaluate_bs32_rrshid_lhid.py --check-only
```

Run a five-image smoke test:

```bash
CUDA_VISIBLE_DEVICES=0 python -u test/evaluate_bs32_rrshid_lhid.py   --max-images 5   --output-root outputs/smoke_psnr_ssim_fsim
```

Run the full default evaluation:

```bash
CUDA_VISIBLE_DEVICES=0 python -u test/evaluate_bs32_rrshid_lhid.py --resume
```

Run all three included weights:

```bash
CUDA_VISIBLE_DEVICES=0 python -u test/evaluate_bs32_rrshid_lhid.py   --weights     best_psnr=weights/ssid_bcsam_bs32_gen_best_psnr.pt     best_ssim=weights/ssid_bcsam_bs32_gen_best_ssim.pt     final=weights/ssid_bcsam_bs32_gen_final_00012160.pt   --resume
```

Results are written under `outputs/` and are ignored by Git. See `test/README.md`
for details.

## JSON files

- `style_banks/**/*.json`: haze synthesis parameters.
- `weights/*.json`: checkpoint selection/validation metadata.
- `test/eval_config.json`: reference evaluation configuration with PSNR, SSIM,
  and FSIM only.

## License and third-party notices

See `LICENSE` and `NOTICE.md`. Some source files retain third-party
non-commercial license headers, including NVIDIA-derived SSID code. Those
file-level terms continue to apply.

## Upstream project

- SSID: <https://github.com/CVhnu/SSID>
- Paper: *You Only Need Clear Images: Self-supervised Single Image Dehazing*
