import argparse
import csv
import importlib.util
import json
import random
from pathlib import Path

import torch
from PIL import Image
# 最终 5441 数据，必须保留 需调用make_lhid_v24_multidomain_dataset_final.py
# 基于 JSON 风格库的混合源伪雾生成脚本
# 这是基于 JSON 风格库的混合数据集生成脚本。
#
# 主要作用：
#
# 读取多个 JSON 风格库；
# 使用 RRSHID 薄雾、中雾、浓雾对应的清晰图；
# 使用 LHID 清晰图；
# 分别生成：
# RRSHID thin 风格
# RRSHID moderate 风格
# RRSHID thick 风格
# UAV 风格
# RSSD300 风格

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

REQUIRED_KEYS = {
    "beta_range",
    "base_airlight_min_range",
    "base_airlight_max_range",
    "color_family_prob",
    "direction_id_prob",
    "tint_mode",
    "global_tint_mode",
    "local_tint_mode",
    "global_tint_scale_range",
    "local_tint_scale_range",
    "dense_veil_prob",
    "detail_attenuation_prob",
    "graydark_prob",
}


def list_images(d):
    d = Path(d)
    if not d.exists():
        raise FileNotFoundError(f"Directory not found: {d}")
    return sorted([p for p in d.rglob("*") if p.suffix.lower() in IMG_EXTS])


def load_module(path, name):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Cannot find module: {path}")
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def is_valid_style_json(d):
    return isinstance(d, dict) and REQUIRED_KEYS.issubset(set(d.keys()))


def load_style_json(path):
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    if not is_valid_style_json(d):
        raise ValueError(f"Invalid style json: {path}")
    return path, d


def load_style_bank(style_dir):
    style_dir = Path(style_dir)
    if not style_dir.exists():
        raise FileNotFoundError(f"Style bank not found: {style_dir}")

    styles = []
    skipped = []

    for p in sorted(style_dir.glob("*.json")):
        try:
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            skipped.append(p.name)
            continue

        if is_valid_style_json(d):
            styles.append((p, d))
        else:
            skipped.append(p.name)

    if not styles:
        raise RuntimeError(f"No valid style json found in {style_dir}")

    print(f"\n[style bank] {style_dir}")
    print(f"valid styles: {len(styles)}")
    for i, (p, d) in enumerate(styles):
        print(f"  {i:02d}: {p.name} | profile={d.get('profile', '')}")

    if skipped:
        print(f"skipped non-style json: {len(skipped)}")
        for x in skipped:
            print(f"  skip: {x}")

    return styles


def weighted_choice_dict(d, rng):
    items = list(d.items())
    total = sum(float(v) for _, v in items)
    r = rng.random() * max(total, 1e-8)

    acc = 0.0
    for k, v in items:
        acc += float(v)
        if r <= acc:
            return k

    return items[-1][0]


def sample_uniform_range(rng, r):
    return rng.uniform(float(r[0]), float(r[1]))


def sample_style_from_range(fitted_range, seed):
    rng = random.Random(seed)

    color_family = weighted_choice_dict(fitted_range["color_family_prob"], rng)
    direction_id = int(weighted_choice_dict(fitted_range["direction_id_prob"], rng))

    return {
        "profile": fitted_range.get("profile", "json_style"),
        "haze_level": fitted_range.get("haze_level", "medium"),

        "direction_id": direction_id,
        "beta": sample_uniform_range(rng, fitted_range["beta_range"]),

        "color_family": color_family,
        "tint_mode": fitted_range["tint_mode"],
        "global_tint_mode": fitted_range["global_tint_mode"],
        "local_tint_mode": fitted_range["local_tint_mode"],

        "global_tint_scale": sample_uniform_range(rng, fitted_range["global_tint_scale_range"]),
        "local_tint_scale": sample_uniform_range(rng, fitted_range["local_tint_scale_range"]),

        "base_airlight_min": sample_uniform_range(rng, fitted_range["base_airlight_min_range"]),
        "base_airlight_max": sample_uniform_range(rng, fitted_range["base_airlight_max_range"]),

        "dense_veil": rng.random() < float(fitted_range["dense_veil_prob"]),
        "detail_attenuation": rng.random() < float(fitted_range["detail_attenuation_prob"]),

        "graydark": rng.random() < float(fitted_range["graydark_prob"]),
        "graydark_desat": rng.choice([0.00, 0.01, 0.02]),
        "graydark_darken": rng.choice([0.00, 0.01]),
        "graydark_gamma": rng.choice([1.00, 1.01]),
    }


def choose_without_replacement_or_with_replacement(imgs, n, rng):
    imgs = list(imgs)
    if len(imgs) >= n:
        rng.shuffle(imgs)
        return imgs[:n], False

    selected = imgs[:]
    while len(selected) < n:
        selected.append(rng.choice(imgs))
    rng.shuffle(selected)
    return selected, True


def resize_pil_if_needed(img, output_size):
    if output_size is None or output_size <= 0:
        return img
    return img.resize((output_size, output_size), Image.BICUBIC)


def save_tensor_image(base, tensor_01, path, output_size):
    img = base.tensor_to_pil01(tensor_01)
    img = resize_pil_if_needed(img, output_size)
    img.save(path)


def to_jsonable(x):
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if hasattr(x, "item"):
        try:
            return x.item()
        except Exception:
            pass
    return str(x)


def make_jobs(args, rng, banks):
    jobs = []

    pools = {
        "rrshid_thin": list_images(args.rrshid_thin_clear),
        "rrshid_moderate": list_images(args.rrshid_moderate_clear),
        "rrshid_thick": list_images(args.rrshid_thick_clear),
        "lhid": list_images(args.lhid_clear),
    }

    fixed_specs = [
        {
            "group": "rrshid_thin",
            "clear_pool": "rrshid_thin",
            "count": args.n_rrshid_thin,
            "styles": banks["rrshid_thin"],
            "style_mode": "sequential",
            "source_domain": "RRSHID",
        },
        {
            "group": "rrshid_moderate",
            "clear_pool": "rrshid_moderate",
            "count": args.n_rrshid_moderate,
            "styles": banks["rrshid_moderate"],
            "style_mode": "sequential",
            "source_domain": "RRSHID",
        },
        {
            "group": "rrshid_thick",
            "clear_pool": "rrshid_thick",
            "count": args.n_rrshid_thick,
            "styles": banks["rrshid_thick"],
            "style_mode": "sequential",
            "source_domain": "RRSHID",
        },
        {
            "group": "lhid_uav",
            "clear_pool": "lhid",
            "count": args.n_lhid_uav,
            "styles": banks["uav"],
            "style_mode": "single",
            "source_domain": "LHID",
        },
        {
            "group": "lhid_rssd300",
            "clear_pool": "lhid",
            "count": args.n_lhid_rssd300,
            "styles": banks["rssd300"],
            "style_mode": "single",
            "source_domain": "LHID",
        },
    ]

    extra_specs = [
        {
            "group": "extra_rrshid_thin",
            "clear_pool": "rrshid_thin",
            "count": args.extra_thin,
            "styles": banks["rrshid_thin"],
            "style_mode": "random",
            "source_domain": "RRSHID",
        },
        {
            "group": "extra_rrshid_moderate",
            "clear_pool": "rrshid_moderate",
            "count": args.extra_moderate,
            "styles": banks["rrshid_moderate"],
            "style_mode": "random",
            "source_domain": "RRSHID",
        },
        {
            "group": "extra_rrshid_thick",
            "clear_pool": "rrshid_thick",
            "count": args.extra_thick,
            "styles": banks["rrshid_thick"],
            "style_mode": "random",
            "source_domain": "RRSHID",
        },
        {
            "group": "extra_lhid_uav",
            "clear_pool": "lhid",
            "count": args.extra_uav,
            "styles": banks["uav"],
            "style_mode": "single",
            "source_domain": "LHID",
        },
        {
            "group": "extra_lhid_rssd300",
            "clear_pool": "lhid",
            "count": args.extra_rssd300,
            "styles": banks["rssd300"],
            "style_mode": "single",
            "source_domain": "LHID",
        },
    ]

    for spec in fixed_specs + extra_specs:
        clear_imgs, used_replacement = choose_without_replacement_or_with_replacement(
            pools[spec["clear_pool"]],
            spec["count"],
            rng,
        )

        print(
            f"[job group] {spec['group']}: count={spec['count']}, "
            f"clear_pool={spec['clear_pool']}, clear_pool_size={len(pools[spec['clear_pool']])}, "
            f"replacement={used_replacement}"
        )

        for i, clear_path in enumerate(clear_imgs):
            styles = spec["styles"]

            if spec["style_mode"] == "sequential":
                style_idx = i % len(styles)
            elif spec["style_mode"] == "random":
                style_idx = rng.randrange(len(styles))
            else:
                style_idx = 0

            style_path, fitted_range = styles[style_idx]

            jobs.append({
                "group": spec["group"],
                "source_domain": spec["source_domain"],
                "clear_path": clear_path,
                "style_idx": style_idx,
                "style_path": style_path,
                "fitted_range": fitted_range,
            })

    if args.shuffle_all:
        rng.shuffle(jobs)

    return jobs


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--rrshid_thin_clear", required=True)
    ap.add_argument("--rrshid_moderate_clear", required=True)
    ap.add_argument("--rrshid_thick_clear", required=True)
    ap.add_argument("--lhid_clear", required=True)

    ap.add_argument("--style_bank_rrshid_thin", required=True)
    ap.add_argument("--style_bank_rrshid_moderate", required=True)
    ap.add_argument("--style_bank_rrshid_thick", required=True)
    ap.add_argument("--style_json_uav", required=True)
    ap.add_argument("--style_json_rssd300", required=True)

    ap.add_argument("--base_script", default="./make_lhid_v24_multidomain_dataset_final.py")
    ap.add_argument("--generator_py", default="./data/aligned_dataset_rs_airlight_v23_graydark.py")

    ap.add_argument("--out_root", required=True)

    ap.add_argument("--n_rrshid_thin", type=int, default=610)
    ap.add_argument("--n_rrshid_moderate", type=int, default=1220)
    ap.add_argument("--n_rrshid_thick", type=int, default=611)
    ap.add_argument("--n_lhid_uav", type=int, default=1000)
    ap.add_argument("--n_lhid_rssd300", type=int, default=1000)

    ap.add_argument("--extra_thin", type=int, default=300)
    ap.add_argument("--extra_moderate", type=int, default=100)
    ap.add_argument("--extra_thick", type=int, default=300)
    ap.add_argument("--extra_uav", type=int, default=150)
    ap.add_argument("--extra_rssd300", type=int, default=150)

    ap.add_argument("--output_size", type=int, default=256, help="0 means keep original size. Recommended: 256 for mixed RRSHID/LHID training.")
    ap.add_argument("--seed", type=int, default=12001)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save_maps", action="store_true")
    ap.add_argument("--shuffle_all", action="store_true")

    args = ap.parse_args()

    rng = random.Random(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    print("device:", device)

    base = load_module(args.base_script, "base_gen")
    gen = base.load_generator_module(args.generator_py)

    banks = {
        "rrshid_thin": load_style_bank(args.style_bank_rrshid_thin),
        "rrshid_moderate": load_style_bank(args.style_bank_rrshid_moderate),
        "rrshid_thick": load_style_bank(args.style_bank_rrshid_thick),
        "uav": [load_style_json(args.style_json_uav)],
        "rssd300": [load_style_json(args.style_json_rssd300)],
    }

    jobs = make_jobs(args, rng, banks)
    print("\ntotal jobs:", len(jobs))

    out_root = Path(args.out_root)
    trainA = out_root / "trainA"
    trainB = out_root / "trainB"
    meta_dir = out_root / "meta"

    trainA.mkdir(parents=True, exist_ok=True)
    trainB.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    maps_root = out_root / "maps"
    if args.save_maps:
        maps_root.mkdir(parents=True, exist_ok=True)

    summary_csv = out_root / "generation_summary.csv"

    fieldnames = [
        "index",
        "out_name",
        "group",
        "source_domain",
        "clear_path",
        "style_idx",
        "style_json",
        "style_profile",
        "seed",
        "output_size",
        "haze_level",
        "beta",
        "direction_id",
        "color_family",
        "tint_mode",
        "global_tint_mode",
        "local_tint_mode",
        "global_tint_scale",
        "local_tint_scale",
        "base_airlight_min",
        "base_airlight_max",
        "dense_veil",
        "detail_attenuation",
        "graydark",
        "transmission_mean",
        "haze_density_mean",
        "airlight_mean",
    ]

    with open(summary_csv, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()

        for idx, job in enumerate(jobs):
            seed_i = args.seed + idx + 1
            style = sample_style_from_range(job["fitted_range"], seed_i)

            group = job["group"]
            clear_path = Path(job["clear_path"])
            style_path = Path(job["style_path"])

            out_name = f"{idx:06d}_{group}_s{job['style_idx']:02d}_{clear_path.stem}.png"

            map_dir = None
            if args.save_maps:
                map_dir = maps_root / out_name.replace(".png", "")
                map_dir.mkdir(parents=True, exist_ok=True)

            with torch.no_grad():
                hazy_01, clear_01, meta = base.generate_one(
                    gen=gen,
                    clear_img_path=clear_path,
                    style=style,
                    seed=seed_i,
                    save_maps=args.save_maps,
                    map_dir=map_dir,
                    device=str(device),
                )

            hazy_path = trainA / out_name
            clear_out_path = trainB / out_name

            save_tensor_image(base, hazy_01, hazy_path, args.output_size)
            save_tensor_image(base, clear_01, clear_out_path, args.output_size)

            meta_obj = {
                "index": idx,
                "out_name": out_name,
                "group": group,
                "source_domain": job["source_domain"],
                "clear_path": str(clear_path),
                "hazy_output": str(hazy_path),
                "clear_output": str(clear_out_path),
                "style_idx": job["style_idx"],
                "style_json": str(style_path),
                "style_profile": job["fitted_range"].get("profile", ""),
                "seed": seed_i,
                "output_size": args.output_size,
                "sampled_style": style,
                "generator_meta": meta,
            }

            with open(meta_dir / out_name.replace(".png", ".json"), "w", encoding="utf-8") as f:
                json.dump(to_jsonable(meta_obj), f, ensure_ascii=False, indent=2)

            row = {
                "index": idx,
                "out_name": out_name,
                "group": group,
                "source_domain": job["source_domain"],
                "clear_path": str(clear_path),
                "style_idx": job["style_idx"],
                "style_json": str(style_path),
                "style_profile": job["fitted_range"].get("profile", ""),
                "seed": seed_i,
                "output_size": args.output_size,
                "haze_level": style.get("haze_level", ""),
                "beta": style.get("beta", ""),
                "direction_id": style.get("direction_id", ""),
                "color_family": style.get("color_family", ""),
                "tint_mode": style.get("tint_mode", ""),
                "global_tint_mode": style.get("global_tint_mode", ""),
                "local_tint_mode": style.get("local_tint_mode", ""),
                "global_tint_scale": style.get("global_tint_scale", ""),
                "local_tint_scale": style.get("local_tint_scale", ""),
                "base_airlight_min": style.get("base_airlight_min", ""),
                "base_airlight_max": style.get("base_airlight_max", ""),
                "dense_veil": style.get("dense_veil", ""),
                "detail_attenuation": style.get("detail_attenuation", ""),
                "graydark": style.get("graydark", ""),
                "transmission_mean": meta.get("transmission_mean", ""),
                "haze_density_mean": meta.get("haze_density_mean", ""),
                "airlight_mean": meta.get("airlight_mean", ""),
            }
            writer.writerow(row)

            if (idx + 1) % 100 == 0 or (idx + 1) == len(jobs):
                print(f"[{idx + 1}/{len(jobs)}] {out_name}")

    readme = out_root / "README.txt"
    with open(readme, "w", encoding="utf-8") as f:
        f.write("Dataset: RealStyleMixedPseudoHazeFromJSON\n")
        f.write(f"seed={args.seed}\n")
        f.write(f"device={device}\n")
        f.write(f"output_size={args.output_size}\n")
        f.write(f"total_pairs={len(jobs)}\n")
        f.write(f"n_rrshid_thin={args.n_rrshid_thin}\n")
        f.write(f"n_rrshid_moderate={args.n_rrshid_moderate}\n")
        f.write(f"n_rrshid_thick={args.n_rrshid_thick}\n")
        f.write(f"n_lhid_uav={args.n_lhid_uav}\n")
        f.write(f"n_lhid_rssd300={args.n_lhid_rssd300}\n")
        f.write(f"extra_thin={args.extra_thin}\n")
        f.write(f"extra_moderate={args.extra_moderate}\n")
        f.write(f"extra_thick={args.extra_thick}\n")
        f.write(f"extra_uav={args.extra_uav}\n")
        f.write(f"extra_rssd300={args.extra_rssd300}\n")
        f.write("\ntrainA: pseudo hazy images\n")
        f.write("trainB: corresponding clear images\n")
        f.write("meta: generation metadata\n")

    print("\nDone.")
    print("out_root:", out_root.resolve())
    print("trainA:", trainA.resolve())
    print("trainB:", trainB.resolve())
    print("meta:", meta_dir.resolve())
    print("summary:", summary_csv.resolve())


if __name__ == "__main__":
    main()
