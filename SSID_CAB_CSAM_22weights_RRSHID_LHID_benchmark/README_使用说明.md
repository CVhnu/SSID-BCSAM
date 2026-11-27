# SSID + CSAM：22 个权重，仅 RRSHID 与 LHID 去雾评估

本包是一个干净、独立的批量评估目录，避免与原始 SSID 评估文件混用。

## 包含文件

- `model_cab_csam_l1_evalfix.py`：SSID + CSAM 推理模型。
- `evaluate_csam_benchmarks.py`：原尺寸去雾与 PyIQA 评估器，支持断点续跑和大图分块。
- `ssid_cab_csam_22weights_rrshid_lhid_config.json`：22 个权重、5 个数据子集及指标配置。
- `check_csam_checkpoints.py`：正式运行前严格检查全部权重能否加载到 SSID + CSAM 生成器。
- `run_22weights_rrshid_lhid.sh`：逐个权重运行并分别保存日志。

## 测试数据

- RRSHID_thin
- RRSHID_moderate
- RRSHID_thick
- LHID_TestA
- LHID_TestB

## 指标

全参考：PSNR、SSIM、MS-SSIM、LPIPS、DISTS、FSIM、VIF、GMSD。

无参考（只对去雾图）：NIQE、BRISQUE、MUSIQ。

CLIPIQA 和 TOPIQ-NR 未启用，因为当前环境此前分别出现缺少 `clip` 和 `CFANet` 未注册的问题。FID 未启用。

## 放置目录

把整个文件夹放到：

```text
/path/to/SSID-BCSAM/SSID_CAB_CSAM_22weights_RRSHID_LHID_benchmark
```

## 权重严格检查

```bash
cd ~/PycharmProjects/PythonProject/SSID/Code
unset PYTORCH_CUDA_ALLOC_CONF
python -u \
  SSID_CAB_CSAM_22weights_RRSHID_LHID_benchmark/check_csam_checkpoints.py \
  --benchmark-config \
  SSID_CAB_CSAM_22weights_RRSHID_LHID_benchmark/ssid_cab_csam_22weights_rrshid_lhid_config.json
```

所有权重都应显示 `PASS`。若出现 missing/unexpected 或尺寸不匹配，请先确认 `configs/latest.yaml` 是这批权重训练时使用的网络配置。

## 干跑

```bash
cd ~/PycharmProjects/PythonProject/SSID/Code
python -u \
  SSID_CAB_CSAM_22weights_RRSHID_LHID_benchmark/evaluate_csam_benchmarks.py \
  --config SSID_CAB_CSAM_22weights_RRSHID_LHID_benchmark/ssid_cab_csam_22weights_rrshid_lhid_config.json \
  --stage all \
  --dry-run
```

## 先测试第一个权重、每个数据集最多 10 张

```bash
cd ~/PycharmProjects/PythonProject/SSID/Code
unset PYTORCH_CUDA_ALLOC_CONF
CUDA_VISIBLE_DEVICES=0 python -u \
  SSID_CAB_CSAM_22weights_RRSHID_LHID_benchmark/evaluate_csam_benchmarks.py \
  --config SSID_CAB_CSAM_22weights_RRSHID_LHID_benchmark/ssid_cab_csam_22weights_rrshid_lhid_config.json \
  --stage all \
  --only-checkpoints gen_00002471 \
  --only-datasets RRSHID_thin RRSHID_moderate RRSHID_thick LHID_TestA LHID_TestB \
  --max-images 10 \
  --overwrite
```

小规模测试会写入正式输出目录。确认后删除测试输出，再启动完整任务：

```bash
rm -rf examples/output/SSID_CAB_CSAM_h24_g005_22weights_RRSHID_LHID_no_fid
```

## 完整运行

```bash
cd ~/PycharmProjects/PythonProject/SSID/Code
chmod +x SSID_CAB_CSAM_22weights_RRSHID_LHID_benchmark/run_22weights_rrshid_lhid.sh
CUDA_DEVICE=0 bash \
  SSID_CAB_CSAM_22weights_RRSHID_LHID_benchmark/run_22weights_rrshid_lhid.sh
```

脚本默认使用 `--resume`，中断后执行同一条命令即可继续。脚本按权重逐个运行，因此某个权重完成后，其去雾图和指标都会落盘。

跳过重复的严格检查：

```bash
RUN_CHECK=0 CUDA_DEVICE=0 bash \
  SSID_CAB_CSAM_22weights_RRSHID_LHID_benchmark/run_22weights_rrshid_lhid.sh
```

## 输出

```text
examples/output/SSID_CAB_CSAM_h24_g005_22weights_RRSHID_LHID_no_fid/
├── dehazed/<checkpoint>/<dataset>/
├── manifests/inference_manifest.csv
├── metrics/per_image_metrics.csv
├── metrics/summary_metrics.csv
├── metrics/metric_directions.csv
├── metrics/paper_metric_availability.csv
├── metrics/skipped_or_failed_metrics.txt
└── logs/<checkpoint>.log
```

汇总结果：

```bash
column -s, -t < \
  examples/output/SSID_CAB_CSAM_h24_g005_22weights_RRSHID_LHID_no_fid/metrics/summary_metrics.csv \
  | less -S
```
