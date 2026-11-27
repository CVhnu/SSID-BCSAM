from pathlib import Path
import random
import shutil

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def list_images(root):
    root = Path(root)
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTS])

def sample_to_dir(paths, out_dir, n=50, seed=2035):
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

def main():
    seed = 2035
    n = 50

    out_root = Path("./examples/output/fid_uav_equal_n50")
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    real_uav = Path("data/Real-outdoor-UAV-remote-sensing-hazy-dataset/samples")
    lhid_hazy = Path("./examples/input/LHID/TrainingSet/hazy")
    dhid_hazy = Path("./examples/input/DHID/TrainingSet/hazy")
    ours_uav = Path("./examples/input/FID_LHIDclear_to_UAVstyle_v25_n50_seed2035/trainA")

    print("real_uav images:", len(list_images(real_uav)))
    print("lhid_hazy images:", len(list_images(lhid_hazy)))
    print("dhid_hazy images:", len(list_images(dhid_hazy)))
    print("ours_uav images:", len(list_images(ours_uav)))

    sample_to_dir(list_images(real_uav), out_root / "real_uav", n, seed)
    sample_to_dir(list_images(lhid_hazy), out_root / "lhid_hazy", n, seed)
    sample_to_dir(list_images(dhid_hazy), out_root / "dhid_hazy", n, seed)
    sample_to_dir(list_images(ours_uav), out_root / "ours_uav", n, seed)

    print("Done:", out_root)

if __name__ == "__main__":
    main()
