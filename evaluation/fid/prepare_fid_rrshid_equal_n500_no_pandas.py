from pathlib import Path
import random
import shutil
import csv

# 这份代码负责随机抽样并准备 FID 输入目录。
#
# 它会从源目录随机选择指定数量的图片，然后通过软链接放到新目录中，不会真正复制图像，因此速度快、占用空间很小。
#
# 但它现在做的是：
#
# 真实RRSHID薄雾：500张
# 真实RRSHID中雾：500张
# 真实RRSHID浓雾：500张
#
# LHID雾图：500张
# DHID雾图：500张
#
# Ours薄雾：500张
# Ours中雾：500张
# Ours浓雾：500张

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def list_images(root):
    root = Path(root)
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTS])

def sample_to_dir(paths, out_dir, n=500, seed=2029):
    paths = list(paths)
    if len(paths) < n:
        raise RuntimeError(f"Not enough images: {len(paths)} < {n} for {out_dir}")

    rng = random.Random(seed)
    rng.shuffle(paths)

    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, p in enumerate(paths[:n]):
        dst = out_dir / f"{i:06d}_{p.name}"
        dst.symlink_to(p.resolve())

    print(f"{out_dir}: {n}")

def ours_profile_paths(ours_root, profile):
    ours_root = Path(ours_root)
    csv_path = ours_root / "generation_summary.csv"
    trainA = ours_root / "trainA"

    paths = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["profile"] == profile:
                p = trainA / row["out_name"]
                if p.exists():
                    paths.append(p)
    return sorted(paths)

def main():
    seed = 2029
    n = 500

    out_root = Path("./examples/output/fid_rrshid_equal_n500")
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    rrshid_root = Path("./examples/input/RRSHID")
    lhid_hazy = Path("./examples/input/LHID/TrainingSet/hazy")
    dhid_hazy = Path("./examples/input/DHID/TrainingSet/hazy")
    ours_root = Path("./examples/input/FID_LHIDclear_to_RRSHIDstyle_v25_n500_seed2032")

    sample_to_dir(list_images(rrshid_root / "thin_fog/train/hazy"), out_root / "real_thin", n, seed)
    sample_to_dir(list_images(rrshid_root / "moderate_fog/train/hazy"), out_root / "real_moderate", n, seed)
    sample_to_dir(list_images(rrshid_root / "thick_fog/train/hazy"), out_root / "real_thick", n, seed)

    sample_to_dir(list_images(lhid_hazy), out_root / "lhid_hazy", n, seed)
    sample_to_dir(list_images(dhid_hazy), out_root / "dhid_hazy", n, seed)

    sample_to_dir(ours_profile_paths(ours_root, "rrshid_thin"), out_root / "ours_rrshid_thin", n, seed)
    sample_to_dir(ours_profile_paths(ours_root, "rrshid_moderate"), out_root / "ours_rrshid_moderate", n, seed)
    sample_to_dir(ours_profile_paths(ours_root, "rrshid_thick"), out_root / "ours_rrshid_thick", n, seed)

    print("Done:", out_root)

if __name__ == "__main__":
    main()
