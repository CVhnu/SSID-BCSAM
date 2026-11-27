# 固定投射图 / 固定大气光的可控雾合成实验

## 功能

对一张、几张图片或整个目录执行两组严格控制变量实验：

1. **固定投射图 `t(x)`，改变大气光 `A(x)`**
   - 随机生成一次投射图并保存、可视化；
   - 所有雾色共用完全相同的 `t(x)`；
   - 生成 8 种雾色：`neutral / warm / yellow / pink / red / dust_red / cool / blue`；
   - `--color-strengths` 控制雾色深浅。

2. **固定大气光 `A(x)`，改变投射图方向**
   - 随机生成一次空间大气光图并保存、可视化；
   - 9 个方向共用完全相同的 `A(x)`；
   - 生成 SSID 风格的 8+1 方向：上、左、右、下、四个对角、均匀；
   - 团块场、低频场、beta 和大气光保持不变，只改变方向先验。

物理模型：

```text
I(x) = J(x) * t(x) + A(x) * (1 - t(x))
```

## 依赖

```bash
conda activate Light-DehazeNet
python -c "import torch, numpy, PIL; print('dependencies OK')"
```

## 基本命令：一张图

```bash
cd ~/PycharmProjects/PythonProject/SSID/Code

CUDA_VISIBLE_DEVICES=0 python -u \
  controlled_haze_branch_experiments/controlled_haze_branch_experiments.py \
  --inputs ./path/to/clear_image.png \
  --output-root ./examples/output/controlled_haze_branch_experiments \
  --device cuda \
  --seed 12001 \
  --haze-level medium \
  --color-strengths 1.0
```

默认每张输入图生成：

- 固定 `t(x)` 的 8 张不同雾色图；
- 固定 `A(x)` 的 9 张不同方向雾图；
- 对应的投射图、大气光图、密度先验、拼图和元数据。

## 多张图或目录

```bash
CUDA_VISIBLE_DEVICES=0 python -u \
  controlled_haze_branch_experiments/controlled_haze_branch_experiments.py \
  --inputs image1.png image2.jpg ./clear_image_directory \
  --output-root ./examples/output/controlled_haze_branch_experiments \
  --device cuda \
  --seed 12001 \
  --haze-level medium \
  --color-strengths 1.0
```

## 同时比较浅、中、深三档雾色

```bash
CUDA_VISIBLE_DEVICES=0 python -u \
  controlled_haze_branch_experiments/controlled_haze_branch_experiments.py \
  --inputs ./path/to/clear_images \
  --output-root ./examples/output/color_depth_comparison \
  --device cuda \
  --haze-level medium \
  --color-strengths 0.55 1.00 1.55
```

这会为每个深浅档生成 8 种颜色，共 24 张固定投射图的雾色图。

## 使用 RRSHID 风格 JSON 初始化雾浓度与大气光亮度

```bash
CUDA_VISIBLE_DEVICES=0 python -u \
  controlled_haze_branch_experiments/controlled_haze_branch_experiments.py \
  --inputs ./path/to/clear_images \
  --style-json ./style_bank_rrshid_moderate/rrshid_moderate_1607_warm_orangered_final.json \
  --output-root ./examples/output/controlled_haze_from_json \
  --device cuda \
  --color-strengths 1.0
```

JSON 中会使用：

- `haze_level`
- `beta_range`
- `base_airlight_min_range`
- `base_airlight_max_range`

8 种颜色仍由命令统一生成，便于控制变量比较。

## 常用控制参数

```text
--beta 1.60
    固定雾密度系数；越大通常雾越浓。

--fixed-transmission-direction random|1..9
    第一组实验中固定投射图的方向；默认随机。

--color-strengths 0.5 1.0 1.5
    8 种雾色的深浅倍数。

--global-color-ratio 1.0
    全局色偏强度。

--local-color-ratio 1.0
    局部低频色偏强度。

--fixed-airlight-tint random|neutral|warm|yellow|pink|red|dust_red|cool|blue
    第二组实验中固定大气光的颜色。

--fixed-airlight-color-strength 1.0
    第二组实验中固定大气光的颜色深浅。

--base-airlight 0.82
    控制大气光的基础亮度。越大越亮、越接近白雾。

--resize 512
    将输入图缩放到 512x512；0 表示保持原尺寸并裁到 8 的倍数。

--apply-postprocess
    可选的轻微细节衰减。控制变量分析时建议不加。
```

## 输出结构

```text
output_root/
├── run_config.json
├── generation_manifest.csv
└── <image_name>/
    ├── 00_clear_image.png
    ├── summary.json
    ├── experiment_A_fixed_transmission_vary_8_colors/
    │   ├── 05b_FIXED_TRANSMISSION_t_x.png
    │   ├── fixed_branch_tensors.pt
    │   ├── experiment_A_meta.json
    │   └── haze_colors_strength_1.00/
    │       ├── airlight_maps/
    │       ├── hazy_images/
    │       ├── contact_sheet_8_haze_colors.jpg
    │       └── contact_sheet_8_airlight_maps.jpg
    └── experiment_B_fixed_airlight_vary_8plus1_directions/
        ├── 03_FIXED_AIRLIGHT_A_x.png
        ├── fixed_branch_tensors.pt
        ├── experiment_B_meta.json
        ├── dir_01_top_heavy/
        ├── ...
        ├── dir_09_homogeneous/
        ├── contact_sheet_8plus1_directional_haze.jpg
        └── contact_sheet_8plus1_transmission_maps.jpg
```

`fixed_branch_tensors.pt` 保存原始浮点张量，可以验证第一组的 `t(x)` 和第二组的 `A(x)` 确实未发生变化。
