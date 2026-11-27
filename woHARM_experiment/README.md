# SSID w/o HARM 消融：同一个文件夹

本包包含你提供的三个数据生成源文件（放在 `generator_sources/`），以及生成、核验、训练、一键串行的 Python 入口。

> **范围说明**：你没有上传当前服务器实际使用的 `training/train_cab_csam_l1_monitor.py` 和 `models/model_cab_csam_l1.py`，因此本包**包含完整的训练启动参数和启动程序，但不包含这两个真实训练/模型实现**。它们仍应在你自己的 `SSID/Code/` 下。不是一个独立于 SSID 的全套工程。

## 放置方法

ZIP 里有唯一顶级文件夹 `woHARM_experiment`。在 `SSID/Code/` 下解压，保持为：

```text
SSID/Code/
  woHARM_experiment/
    generate.py              # 生成 5441 对 w/o HARM
    verify.py                # 核验与原 Full 的样本/物理图一致
    train.py                 # 调用已有 training/ 下的 CSAM 训练脚本
    run_all.py               # 按 生成→核验→训练 顺序运行
    workflow.py              # 公用实现（生成+核验+训练指令）
    generator_sources/
      make_realstyle_mixed_dataset_from_json.py
      make_lhid_v24_multidomain_dataset_final.py
      aligned_dataset_rs_airlight_v23_graydark.py
    README.md
  training/train_cab_csam_l1_monitor.py   # 你已有，需保留
  models/model_cab_csam_l1.py            # 你已有，需保留
  data/base_dataset.py                    # 你已有，需保留
  data/image_folder.py                    # 你已有，需保留
  configs/latest.yaml                     # 你已有，需保留
  examples/input/                         # 你已有，需保留
  examples/output/RealStyleMixed_RRSHID_LHID_JSON_v1_5441_maps/
  style_bank_rrshid_thin/                 # 你已有，需保留
  style_bank_rrshid_moderate/
  style_bank_rrshid_thick/
  style_bank_uav/
  style_bank_rssd300/
```

## 运行（建议分开）

在 `SSID/Code/` 执行：

```bash
cd /path/to/SSID-BCSAM
python -u woHARM_experiment/generate.py
python woHARM_experiment/verify.py
python -u woHARM_experiment/train.py --gpu 0
```

一次完成：

```bash
python -u woHARM_experiment/run_all.py --gpu 0
```

只预览配置，不生成训练：

```bash
python woHARM_experiment/run_all.py --dry-run
```

### 默认生成设置

- 样本数：原始固定部分 610+1220+611+1000+1000=4441；额外部分 300+100+300+150+150=1000；总计 **5441**。
- 使用原始五套 JSON 风格库和清晰图；`seed=12001`，`--shuffle_all`，`--save_maps`，输出尺寸 256×256。
- 完整风格参数首先按原始脚本采样，再仅关闭 `dense_veil`、`graydark`、`detail_attenuation`。
- **不修改**密度图生成、透射率、亮度保护、局部色调及空间大气光。
- 输出数据：`examples/output/RealStyleMixed_5441_woHARM/`。
- 原始 Full 数据：`examples/output/RealStyleMixed_RRSHID_LHID_JSON_v1_5441_maps/`（仅读不覆盖）。

### 默认训练设置

- 调用你现有的 `training/train_cab_csam_l1_monitor.py`，模型取自已有 `models/model_cab_csam_l1.py`；这两份源码没有被替换。
- 实验名 `SSID_CAB_CSAM_h24_g005_bs32_woHARM`。
- `batchSize=32`，`epochs=300`，`seed=12001`，保持原 CSAM 的 hidden、gamma、aux/color/luma 参数及 RRSHID 三域验证配置。
- 不指定任何续训参数；拒绝使用已有同名非空 checkpoint 目录。
- 如果你本地的训练脚本仍导入 `from model_cab_csam_l1 import ...`，启动器已经把 `Code/`、`Code/models/`、`Code/training/` 放进 PYTHONPATH；如仍有问题按报错修正导入。

### 注意

1. 先检查 Full 数据源/JSON/脚本版本是否与原来一致；若旧数据的物理 map 不同，严格验证会停止，切勿为追求 PASS 而绕过。
2. `train.py` 会先跑验证，再启动训练；不会在样本不齐时训练。
3. 默认仅对比前 100 对样本的物理图。如要验证全部图，执行 `python woHARM_experiment/verify.py --map-pairs 0`。
4. 如没有完整原 Full 数据集及其中的 `generation_summary.csv` / `maps`，无法完成本包的严格对照核验。
5. 本包默认目录名称为 `woHARM_experiment`，不要更改文件夹名；脚本会在 SSID/Code 根目录运行。
6. 这里的 HARM 专指合成后处理三个部分，论文表述需与之对应。

### 最小测试（不触碰你的 5441 对数据）

可用独立输入路径测试：

```bash
python woHARM_experiment/generate.py --tiny-test \
  --output-dir examples/output/woHARM_tiny_trial \
  --device cpu \
  --output-size 32
```

这个 tiny-test 只生成 5 对，不能直接执行完整的 verify/train 流程；它用于快速检查安装及依赖。
