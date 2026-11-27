# PSNR / SSIM / FSIM 测试

本目录只保留主模型的 PSNR、SSIM、FSIM 三项评估。

## 文件

```text
test/
├── evaluate_bs32_rrshid_lhid.py    # 主测试入口
├── evaluate_csam_benchmarks.py      # 推理与指标评估核心
├── model_cab_csam_l1_evalfix.py     # 仅推理版主模型
├── check_csam_checkpoints.py        # 权重严格加载检查
├── eval_config.json                 # 三指标参考配置
└── README.md
```

## 默认权重

```text
weights/ssid_bcsam_bs32_gen_best_psnr.pt
```

## 先检查三个权重

```bash
cd /path/to/SSID-BCSAM

python -u test/evaluate_bs32_rrshid_lhid.py   --weights     best_psnr=weights/ssid_bcsam_bs32_gen_best_psnr.pt     best_ssim=weights/ssid_bcsam_bs32_gen_best_ssim.pt     final=weights/ssid_bcsam_bs32_gen_final_00012160.pt   --check-only
```

该命令不计算指标，只验证模型结构和权重是否严格匹配。

## 少量图片测试

```bash
CUDA_VISIBLE_DEVICES=0 python -u test/evaluate_bs32_rrshid_lhid.py   --max-images 5   --output-root outputs/smoke_psnr_ssim_fsim
```

## 完整测试

```bash
CUDA_VISIBLE_DEVICES=0 python -u test/evaluate_bs32_rrshid_lhid.py   --weights     best_psnr=weights/ssid_bcsam_bs32_gen_best_psnr.pt     best_ssim=weights/ssid_bcsam_bs32_gen_best_ssim.pt     final=weights/ssid_bcsam_bs32_gen_final_00012160.pt   --resume
```

默认输出目录：

```text
outputs/SSID_CAB_CSAM_bs32_RRSHID_LHID_PSNR_SSIM_FSIM/
```

## 测试数据目录

```text
examples/input/RRSHID/thin_fog/test/{hazy,GT|gt|clear}
examples/input/RRSHID/moderate_fog/test/{hazy,GT|gt|clear}
examples/input/RRSHID/thick_fog/test/{hazy,GT|gt|clear}
examples/input/LHID_paired_same_name/TestingSet/TestA/{hazy,clear}
examples/input/LHID_paired_same_name/TestingSet/TestB/{hazy,clear}
```

只允许测试集，不回退到验证集。

## PyIQA

默认路径：

```text
external/IQA-PyTorch/
```

也可以显式指定：

```bash
python -u test/evaluate_bs32_rrshid_lhid.py   --iqa-root /path/to/IQA-PyTorch
```

## 指标

仅使用 PyIQA 的：

```text
psnr
ssim
fsim
```

不计算 NIQE、BRISQUE、MUSIQ、LPIPS、DISTS、FID 或其他指标。
