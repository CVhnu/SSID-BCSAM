# PSNR / SSIM / FSIM 测试

测试目录现在只保留一个 Python 入口：`evaluate.py`。它复用主模型
`models/model_cab_csam_l1.py` 的 `inference_only=True` 分支，不需要额外的
推理模型副本、旧评估核心或权重检查脚本。

## 文件

```text
test/
├── evaluate.py       # 唯一测试代码
├── eval_config.json  # 数据集、权重和指标配置
└── README.md
```

## 权重

只使用：

```text
weights/ssid_bcsam_bs32_gen_best_psnr.pt
```

该权重是主实验按验证集 PSNR 选出的最终权重（epoch 16 / iteration 2720）。

## 权重检查

```bash
cd /path/to/SSID-BCSAM
python -u test/evaluate.py --check-only --device cpu
```

## 少量图片测试

```bash
CUDA_VISIBLE_DEVICES=0 python -u test/evaluate.py   --max-images 5   --output-root outputs/smoke_psnr_ssim_fsim
```

## 完整测试

```bash
CUDA_VISIBLE_DEVICES=0 python -u test/evaluate.py --resume
```

## 只做推理或只算指标

```bash
CUDA_VISIBLE_DEVICES=0 python -u test/evaluate.py --stage inference --resume
CUDA_VISIBLE_DEVICES=0 python -u test/evaluate.py --stage metrics
```

## 配置

`eval_config.json` 默认包含：

- 权重：`weights/ssid_bcsam_bs32_gen_best_psnr.pt`
- 指标：`psnr`、`ssim`、`fsim`
- 数据集：RRSHID thin/moderate/thick、LHID TestA/TestB

测试数据放在：

```text
examples/input/RRSHID/...
examples/input/LHID_paired_same_name/...
```

PyIQA 默认从 `external/IQA-PyTorch/` 导入，也可通过 `--iqa-root` 指定。

## 输出

```text
outputs/SSID_CAB_CSAM_bs32_RRSHID_LHID_PSNR_SSIM_FSIM/
├── run_config.json
├── inference_manifest.csv
├── dehazed/<dataset>/*.png
└── metrics/
    ├── per_image_metrics.csv
    └── summary_metrics.csv
```

只计算 PSNR、SSIM、FSIM，不计算其他指标。
