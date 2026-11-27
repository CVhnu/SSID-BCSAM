# SSID + CAB（关闭 CSAM）完整去雾与 PyIQA 评估

本评估包加载：

```text
examples/output/training_runs/checkpoints/
SSID_original_CAB_ablation/checkpoints/gen_00002381.pt
```

该文件对应第 14 个 epoch，训练日志 iterations=2380；文件名由保存函数使用
`iterations + 1` 得到。推理时明确绕过 CSAM，仅执行：

```text
Hazy -> Encoder -> Decoder -> Coarse RGB
      -> Concat(Hazy, Coarse) -> CAB -> Refine -> Dehazed RGB
```

## 放置位置

将整个目录放到：

```text
/path/to/SSID-BCSAM/
SSID_CAB_ablation_complete_benchmark
```

最终结构：

```text
SSID/Code/
├── configs/latest.yaml
├── gcl/
├── examples/
│   ├── input/
│   └── output/training_runs/checkpoints/
│       └── SSID_original_CAB_ablation/checkpoints/gen_00002381.pt
└── SSID_CAB_ablation_complete_benchmark/
    ├── ssid_cab_ablation_adapter.py
    ├── check_ssid_cab_ablation_setup.py
    ├── evaluate_ssid_cab_ablation_benchmarks.py
    ├── ssid_cab_ablation_benchmark_config.json
    ├── run_ssid_cab_ablation_benchmark.sh
    └── README_使用说明.md
```

## 评估口径

与 D4 完整评估包保持一致：

- 保持输入原始尺寸；
- 大图自动重叠分块并羽化融合；
- 有 GT 数据计算 PSNR、SSIM、MS-SSIM、LPIPS、DISTS、FSIM、VIF、GMSD；
- 所有适用数据计算 NIQE、BRISQUE、MUSIQ、CLIPIQA、TOPIQ-NR；
- 不计算 FID；
- 不生成网络或图片排名。

输入转换为 `[-1,1]`，模型输出按 `[-1,1]` 转回 `[0,1]` 后保存 PNG 和计算指标。

## 1. 安装本地 PyIQA

```bash
cd /path/to/IQA-PyTorch
python -m pip install -e .
```

## 2. 检查权重并做 256×256 前向测试

```bash
cd /path/to/SSID-BCSAM

CUDA_VISIBLE_DEVICES=0 python -u \
  SSID_CAB_ablation_complete_benchmark/check_ssid_cab_ablation_setup.py \
  --checkpoint ./examples/output/training_runs/checkpoints/SSID_original_CAB_ablation/checkpoints/gen_00002381.pt \
  --config ./configs/latest.yaml \
  --device cuda \
  --smoke-test
```

正常应看到：

```text
Strict generator load passed.
Missing keys: 0
Unexpected keys: 0
CSAM forward enabled: False
SSID CAB-ablation smoke test passed.
```

## 3. 干跑检查全部路径

```bash
cd /path/to/SSID-BCSAM

python -u \
  SSID_CAB_ablation_complete_benchmark/evaluate_ssid_cab_ablation_benchmarks.py \
  --config SSID_CAB_ablation_complete_benchmark/ssid_cab_ablation_benchmark_config.json \
  --stage all \
  --dry-run
```

## 4. 先测试 RRSHID 薄雾 10 张

```bash
cd /path/to/SSID-BCSAM

CUDA_VISIBLE_DEVICES=0 python -u \
  SSID_CAB_ablation_complete_benchmark/evaluate_ssid_cab_ablation_benchmarks.py \
  --config SSID_CAB_ablation_complete_benchmark/ssid_cab_ablation_benchmark_config.json \
  --stage all \
  --only-checkpoints ssid-cab-ablation-e14-i2380 \
  --only-datasets RRSHID_thin \
  --max-images 10 \
  --overwrite
```

## 5. 完整一键运行

```bash
cd /path/to/SSID-BCSAM
chmod +x SSID_CAB_ablation_complete_benchmark/run_ssid_cab_ablation_benchmark.sh

CUDA_DEVICE=0 bash \
  SSID_CAB_ablation_complete_benchmark/run_ssid_cab_ablation_benchmark.sh
```

## 6. 分阶段运行

只生成去雾图：

```bash
CUDA_VISIBLE_DEVICES=0 python -u \
  SSID_CAB_ablation_complete_benchmark/evaluate_ssid_cab_ablation_benchmarks.py \
  --config SSID_CAB_ablation_complete_benchmark/ssid_cab_ablation_benchmark_config.json \
  --stage inference \
  --resume
```

只计算指标：

```bash
CUDA_VISIBLE_DEVICES=0 python -u \
  SSID_CAB_ablation_complete_benchmark/evaluate_ssid_cab_ablation_benchmarks.py \
  --config SSID_CAB_ablation_complete_benchmark/ssid_cab_ablation_benchmark_config.json \
  --stage metrics \
  --resume
```

## 7. 输出目录

```text
examples/output/SSID_CAB_ablation_gen2381_complete_benchmark_no_fid/
├── dehazed/
│   └── ssid-cab-ablation-e14-i2380/
├── manifests/
│   └── inference_manifest.csv
├── metrics/
│   ├── per_image_metrics.csv
│   ├── summary_metrics.csv
│   ├── metric_directions.csv
│   ├── paper_metric_availability.csv
│   └── skipped_or_failed_metrics.txt
├── logs/
└── run_config_resolved.json
```

## 说明

这个完整评估采用与 D4 相同的原尺寸测试口径，因此结果不一定与训练日志中
`val_loadSize=256` 的第 14 轮验证数字完全相同。若要精确复现训练日志，应单独按
256×256 resize 在 RRSHID 的三个 val 子集上测试。
