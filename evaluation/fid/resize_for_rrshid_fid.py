import argparse
from pathlib import Path
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def resize_dir(src_dir, dst_dir, size=256):
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    imgs = sorted([p for p in src_dir.rglob("*") if p.suffix.lower() in IMG_EXTS])

    for i, p in enumerate(imgs):
        rel = p.relative_to(src_dir)
        out = dst_dir / rel.with_suffix(".png")
        out.parent.mkdir(parents=True, exist_ok=True)

        img = Image.open(p).convert("RGB")
        img = img.resize((size, size), Image.BICUBIC)
        img.save(out)

        if (i + 1) % 100 == 0:
            print(f"{i+1}/{len(imgs)}")

    print("done:", src_dir, "->", dst_dir, "num:", len(imgs))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()

    resize_dir(args.src, args.dst, args.size)

if __name__ == "__main__":
    main()
