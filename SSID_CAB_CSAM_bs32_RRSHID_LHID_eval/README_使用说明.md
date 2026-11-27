# SSID + CAB + CSAM：batchSize=32 模型，RRSHID / LHID 成对测试

本文件夹以用户上传的旧版 22 权重评估代码为基础。**保留旧评估器及 evalfix 推理模型的原有方法**，只新增一个简洁的执行入口 `evaluate_bs32_rrshid_lhid.py`：可以评估一个或多个 checkpoint，使用同一套 PyIQA PSNR、SSIM、FSIM。没有 NIQE、BRISQUE、MUSIQ、FID 或其他 IQA 指标。

## 放置位置

将整个 `SSID_CAB_CSAM_bs32_RRSHID_LHID_eval` 文件夹解压到：

```text
/path/to/SSID-BCSAM/
```

文件夹包含：

```text
SSID_CAB_CSAM_bs32_RRSHID_LHID_eval/
├── evaluate_bs32_rrshid_lhid.py    # 唯一需要运行的入口（可指定1个/多个权重）
├── evaluate_csam_benchmarks.py      # 你上传的旧版评估核心（未改）
├── model_cab_csam_l1_evalfix.py    # 你上传的旧版 evalfix 推理模型（未改）
├── check_csam_checkpoints.py       # 你上传的旧版 checkpoint 严格检查器（未改）
└── README_使用说明.md
```

`SSID/Code/configs/latest.yaml` 和 `SSID/Code/gcl/` 仍由你现有项目提供。PyIQA 按你之前的环境使用 `/path/to/IQA-PyTorch`。此包**不含实际训练权重和原始测试图像**。

## 1. 评估 BS32 Full Model 最优权重（默认）

```bash
cd /path/to/SSID-BCSAM

CUDA_VISIBLE_DEVICES=0 python -u \
  SSID_CAB_CSAM_bs32_RRSHID_LHID_eval/evaluate_bs32_rrshid_lhid.py
```

默认选中的权重为：

```text
examples/output/training_runs/checkpoints/SSID_CAB_CSAM_h24_g005_bs32/checkpoints/gen_best_val_psnr.pt
```

## 2. 一次测试多个权重

```bash
cd /path/to/SSID-BCSAM

CUDA_VISIBLE_DEVICES=0 python -u \
  SSID_CAB_CSAM_bs32_RRSHID_LHID_eval/evaluate_bs32_rrshid_lhid.py \
  --weights \
    full_bs32=examples/output/training_runs/checkpoints/SSID_CAB_CSAM_h24_g005_bs32/checkpoints/gen_best_val_psnr.pt \
    full_bs22=examples/output/training_runs/checkpoints/SSID_CAB_CSAM_h24_g005/checkpoints/gen_best_val_psnr.pt \
  --resume
```

上例第二个权重路径**仅为格式示例**，请改为服务器上实际存在的旧权重；也可以换成任意与这个 CSAM 架构严格匹配的 `.pt` 权重。支持绝对路径。

每个权重使用独立的标签、去雾图像输出目录、逐图指标记录，避免混用。

## 3. 先做少量样本测试（建议）

```bash
CUDA_VISIBLE_DEVICES=0 python -u \
  SSID_CAB_CSAM_bs32_RRSHID_LHID_eval/evaluate_bs32_rrshid_lhid.py \
  --max-images 5 \
  --output-root examples/output/SSID_CAB_CSAM_bs32_PSSF_smoke
```

这里每个子集最多抽前5张测试图片。小样本结果只是连通性测试，不用于论文。正式测试**不传** `--max-images`，默认评估所有图像。

## 4. 严格检查权重是否与模型结构一致

```bash
python -u \
  SSID_CAB_CSAM_bs32_RRSHID_LHID_eval/evaluate_bs32_rrshid_lhid.py \
  --check-only
```

权重加载严格模式为 `strict=True`，不会忽略 missing 或 unexpected 参数。如报错，请先确认模型结构与训练版本一致；不要盲目设置 `strict=False`。

## 5. 中断后继续 / 仅重新计算指标

```bash
# 断点续跑
CUDA_VISIBLE_DEVICES=0 python -u \
  SSID_CAB_CSAM_bs32_RRSHID_LHID_eval/evaluate_bs32_rrshid_lhid.py \
  --resume

# 只计算已经生成的去雾图像的三项指标
CUDA_VISIBLE_DEVICES=0 python -u \
  SSID_CAB_CSAM_bs32_RRSHID_LHID_eval/evaluate_bs32_rrshid_lhid.py \
  --stage metrics --resume

# 只生成去雾图像，不计算指标
CUDA_VISIBLE_DEVICES=0 python -u \
  SSID_CAB_CSAM_bs32_RRSHID_LHID_eval/evaluate_bs32_rrshid_lhid.py \
  --stage inference --resume
```

## 6. 评估数据集（只允许 test，不回退到 val）

| 子集 | 有雾图像 | GT 目录候选 |
|---|---|---|
| RRSHID_thin | `examples/input/RRSHID/thin_fog/test/hazy` | `test/GT`、`test/gt`、`test/clear` |
| RRSHID_moderate | `examples/input/RRSHID/moderate_fog/test/hazy` | `test/GT`、`test/gt`、`test/clear` |
| RRSHID_thick | `examples/input/RRSHID/thick_fog/test/hazy` | `test/GT`、`test/gt`、`test/clear` |
| LHID_TestA | `examples/input/LHID_paired_same_name/TestingSet/TestA/hazy` | `TestA/clear` |
| LHID_TestB | `examples/input/LHID_paired_same_name/TestingSet/TestB/hazy` | `TestB/clear` |

支持 `--only-datasets RRSHID_thin LHID_TestA` 仅评估其中指定子集。匹配失败直接报错，防止静默丢图。

## 7. 推理和指标方法（保持与旧版一致）

- 模型：上传的 `model_cab_csam_l1_evalfix.py`，`DehazeNet.sample()`，CSAM 开启，hidden=24，gamma_init=0.005，gamma_max=0.08，`inference_only=True`。
- 权重：加载 `gen` 的 `state_dict`，严格加载 (`strict=True`)。
- 输入：RGB，`[0,1]` 线性映射为 `[-1,1]`。
- 输出：`[-1,1]` 映射回 `[0,1]`，保持输入原尺寸，保存为无损 PNG。
- 推理：原尺寸，pad 到8的整数倍；大图沿用旧版 512 tile、64 overlap、CPU blend、CUDA OOM fallback，默认关闭 AMP。
- 指标：**使用同一个 PyIQA 库的 `psnr`、`ssim`、`fsim`**，计算去雾 PNG 与对应 GT 的全参考指标；结果为逐图算术平均，和旧版算法一致。
- 不计算其他指标，也不混合来自不同 checkpoint 的不同指标值。
- 请注意：论文测试集的 PSNR/SSIM 与训练日志验证集 PSNR/SSIM 不应当直接比较，因为子集与实现协议可能不同。

## 8. 输出

默认输出：

```text
SSID/Code/examples/output/SSID_CAB_CSAM_bs32_RRSHID_LHID_PSNR_SSIM_FSIM/
├── benchmark_config_psnr_ssim_fsim.json
├── run_config_resolved.json
├── dehazed/<权重标签>/<子集名>/*.png
├── manifests/inference_manifest.csv
└── metrics/
    ├── per_image_metrics.csv           # 每一张的 PyIQA PSNR/SSIM/FSIM
    ├── summary_metrics.csv             # 继承旧评估代码的长表汇总
    ├── PSNR_SSIM_FSIM_summary.csv       # 新增易读宽表，最推荐看
    └── skipped_or_failed_metrics.txt   # 指标失败日志
```

`PSNR_SSIM_FSIM_summary.csv` 包含每个 checkpoint 下5个子集各自的结果，RRSHID/LHID 的**按图像数加权平均**，以及 RRSHID Thin/Moderate/Thick 的**三个子集等权平均**（`scope=equal_subset_mean`，适合论文消融表格中的三等级平均口径）。

**真实性检查：** 本包通过 Python 语法检查，以及使用模拟 SSID/Code、模拟 checkpoint 和模拟 PyIQA 的10张图像端到端通路测试。**尚未使用你的真实权重与真实 PyIQA 跑过完整 RRSHID/LHID 数据**；最终结果必须在你的服务器上执行并检查。
