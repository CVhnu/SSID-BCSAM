# SSID 完整去雾评估（不计算 FID）

## 文件

- `evaluate_dehazing_benchmarks.py`：统一推理和 PyIQA 指标评估
- `dehaze_benchmark_config.json`：模型、权重、数据集、指标和输出路径配置
- `model_cab_csam_l1_evalfix.py`：SSID + CSAM 的纯推理兼容模型
- `run_complete_benchmark.sh`：运行全部启用权重和全部启用数据集

## 数据集

成对数据集：

- RRSHID：thin / moderate / thick
- RICE1
- RSID
- LHID：TestA / TestB
- DHID
- Haze1k：thin / moderate / thick

无 GT 数据集：

- RSSD300
- Real-outdoor-UAV-remote-sensing-hazy-dataset

Haze1k 使用规范化文件名配对，例如：

- `356-inputs.png`
- `356-targets.png`

## 指标

全参考指标（只在有 GT 的数据集计算）：

- PSNR
- SSIM
- MS-SSIM
- LPIPS
- DISTS
- FSIM
- VIF
- GMSD

无参考指标：

- NIQE
- BRISQUE
- MUSIQ
- CLIPIQA
- TOPIQ-NR

本版本不计算 FID，也不计算 CIEDE2000、SAM、MSE。

## 输入输出尺寸

配置为：

```json
"inference_size": 0,
"preserve_input_size": true,
"pad_multiple": 8
```

模型推理前只做临时补边，保存前裁剪/恢复，因此输出宽高与输入宽高一致。

## 放置位置

把整个文件夹放到：

```text
/path/to/SSID-BCSAM/SSID_complete_benchmark
```

## 干跑检查

```bash
cd /path/to/SSID-BCSAM

python SSID_csam-complete_benchmark/evaluate_dehazing_benchmarks.py \
  --config SSID_csam-complete_benchmark/dehaze_benchmark_config.json \
  --stage all \
  --dry-run
```

## 完整运行

物理 GPU 1：

```bash
cd /path/to/SSID-BCSAM
chmod +x SSID_csam-complete_benchmark/run_complete_benchmark.sh
CUDA_DEVICE=1 bash SSID_csam-complete_benchmark/run_complete_benchmark.sh
```

不要用 `python run_complete_benchmark.sh`，因为它是 Bash 脚本。

## 只测试一个权重

```bash
CUDA_VISIBLE_DEVICES=1 python -u \
  SSID_csam-complete_benchmark/evaluate_dehazing_benchmarks.py \
  --config SSID_csam-complete_benchmark/dehaze_benchmark_config.json \
  --stage all \
  --only-checkpoints best_psnr \
  --resume
```

## 只测试指定数据集

```bash
CUDA_VISIBLE_DEVICES=1 python -u \
  SSID_csam-complete_benchmark/evaluate_dehazing_benchmarks.py \
  --config SSID_csam-complete_benchmark/dehaze_benchmark_config.json \
  --stage all \
  --only-datasets RSID RICE1 Haze1k_thin \
  --resume
```

## 添加更多权重

在 `dehaze_benchmark_config.json` 的 `checkpoints` 数组中复制一项：

```json
{
  "label": "my_weight",
  "model": "ssid_cab_csam",
  "path": "你的权重相对 SSID/Code 的路径.pt",
  "enabled": true
}
```

程序会依次加载所有 `enabled: true` 的权重进行推理和评估。

## 替换模型

在 `models` 中新增模型项，并设置：

- `module_file`
- `class_name`
- `constructor`
- `config_path`
- `inference_method`
- `checkpoint_target`

然后让某个 checkpoint 的 `model` 指向该模型项。

## 输出

默认目录：

```text
examples/output/dehazing_complete_benchmark_no_fid
```

主要文件：

```text
dehazed/<checkpoint>/<dataset>/
manifests/inference_manifest.csv
metrics/per_image_metrics.csv
metrics/summary_metrics.csv
metrics/checkpoint_ranking.csv
metrics/metric_directions.csv
metrics/skipped_or_failed_metrics.txt
logs/
```

`--resume` 会复用已生成的图片和已完成的指标。`--overwrite` 会强制覆盖。


## 每个数据集的逐图指标排名

完整评估结束后会生成：

```text
examples/output/dehazing_complete_benchmark_no_fid/metrics/
├── image_rankings.csv
└── rankings/
    └── <checkpoint>/
        └── <dataset>/
            ├── psnr_ranking.csv
            ├── ssim_ranking.csv
            ├── lpips_ranking.csv
            ├── fsim_ranking.csv
            ├── niqe_ranking.csv
            ├── brisque_ranking.csv
            └── musiq_ranking.csv
```

每个数据集、每个权重、每个指标单独排名。排名始终是“质量最好为第 1 名”：

- PSNR、SSIM、FSIM、MUSIQ：数值从高到低。
- LPIPS、NIQE、BRISQUE：数值从低到高。

按要求不生成 RRSHID 和 Haze1k 的逐图排名。其他数据集会生成：

- RICE1
- RSID
- RSSD300
- RealOutdoorUAV
- LHID_TestA
- LHID_TestB
- DHID_Test

其中 RSSD300 和 RealOutdoorUAV 没有 GT，只能生成 NIQE、BRISQUE、MUSIQ 排名。

## 根据排名选取新数据集

脚本：

```text
select_top_ranked_images.py
```

### 按一个指标选前 50 张

例如从 RICE1 的 best_psnr 结果中按 FSIM 选前 50 张：

```bash
python SSID_csam-complete_benchmark/select_top_ranked_images.py \
  --rankings examples/output/dehazing_complete_benchmark_no_fid/metrics/image_rankings.csv \
  --checkpoint best_psnr \
  --dataset RICE1 \
  --metrics fsim \
  --top-k 50 \
  --output-dir examples/output/selected_datasets/RICE1_best_psnr_fsim_top50
```

### 按两个指标的平均排名选前 100 张

例如用 PSNR 与 SSIM 的名次均值：

```bash
python SSID_csam-complete_benchmark/select_top_ranked_images.py \
  --rankings examples/output/dehazing_complete_benchmark_no_fid/metrics/image_rankings.csv \
  --checkpoint best_psnr \
  --dataset RSID \
  --metrics psnr ssim \
  --top-k 100 \
  --output-dir examples/output/selected_datasets/RSID_best_psnr_psnr_ssim_top100
```

两个指标可以任意组合，但无 GT 数据集只能使用 NIQE、BRISQUE、MUSIQ。

输出的新数据集结构：

```text
新数据集/
├── hazy/
├── dehazed/
├── gt/                 # 有 GT 时生成
└── selection_manifest.csv
```

默认复制文件。使用符号链接节省磁盘：

```bash
... --copy-mode symlink
```

输出目录已经存在时，添加：

```bash
... --overwrite
```
