from __future__ import print_function, absolute_import

import argparse
import os
import os.path as osp
import random
import json
import csv
import sys
from datetime import datetime
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torchvision
import torchvision.transforms.functional as TF
from torch import nn
from torch.backends import cudnn
from torch.utils.data import Dataset, DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.model_cab_csam_l1_nobounds import DehazeNet
from gcl.utils.gan_utils import get_config, prepare_sub_folder, denormalize1


IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def is_image_file(path):
    return Path(path).suffix.lower() in IMG_EXTENSIONS


class OfflinePairedHazeDataset(Dataset):
    """
    Load generated paired dehazing data directly.

    Expected structure:
        dataroot/
        ├── trainA/   # hazy input
        └── trainB/   # clear GT

    trainA and trainB should contain paired images with the same filenames.
    """

    def __init__(self, dataroot, load_size=256, resize_or_crop='resize',
                 max_dataset_size=float("inf")):
        self.dataroot = Path(dataroot)
        self.dir_A = self.dataroot / 'trainA'
        self.dir_B = self.dataroot / 'trainB'
        self.load_size = int(load_size)
        self.resize_or_crop = resize_or_crop

        if not self.dir_A.exists():
            raise FileNotFoundError('Cannot find trainA directory: {}'.format(self.dir_A))
        if not self.dir_B.exists():
            raise FileNotFoundError('Cannot find trainB directory: {}'.format(self.dir_B))

        A_paths = sorted([p for p in self.dir_A.iterdir() if p.is_file() and is_image_file(p)])
        B_names = set([p.name for p in self.dir_B.iterdir() if p.is_file() and is_image_file(p)])

        pairs = []
        missing = []
        for a_path in A_paths:
            b_path = self.dir_B / a_path.name
            if a_path.name in B_names and b_path.exists():
                pairs.append((a_path, b_path))
            else:
                missing.append(a_path.name)

        if len(pairs) == 0:
            raise RuntimeError('No matched pairs found under trainA/trainB.')

        if len(missing) > 0:
            print('[Warning] {} trainA images have no matched trainB image and are skipped.'.format(len(missing)))
            print('[Warning] First missing file: {}'.format(missing[0]))

        if max_dataset_size != float("inf"):
            pairs = pairs[:int(max_dataset_size)]

        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def _transform_pair(self, hazy, clear):
        # Ensure paired images have the same size before transform.
        if hazy.size != clear.size:
            clear = clear.resize(hazy.size, Image.BICUBIC)

        if self.resize_or_crop in ['resize', 'scale_width', 'scale_width_and_crop']:
            hazy = hazy.resize((self.load_size, self.load_size), Image.BICUBIC)
            clear = clear.resize((self.load_size, self.load_size), Image.BICUBIC)

        elif self.resize_or_crop == 'resize_and_crop':
            resize_size = max(self.load_size + 32, self.load_size)
            hazy = hazy.resize((resize_size, resize_size), Image.BICUBIC)
            clear = clear.resize((resize_size, resize_size), Image.BICUBIC)

            i = random.randint(0, resize_size - self.load_size)
            j = random.randint(0, resize_size - self.load_size)
            hazy = TF.crop(hazy, i, j, self.load_size, self.load_size)
            clear = TF.crop(clear, i, j, self.load_size, self.load_size)

        elif self.resize_or_crop == 'crop':
            w, h = hazy.size
            if w < self.load_size or h < self.load_size:
                new_w = max(w, self.load_size)
                new_h = max(h, self.load_size)
                hazy = hazy.resize((new_w, new_h), Image.BICUBIC)
                clear = clear.resize((new_w, new_h), Image.BICUBIC)
                w, h = hazy.size

            i = random.randint(0, h - self.load_size)
            j = random.randint(0, w - self.load_size)
            hazy = TF.crop(hazy, i, j, self.load_size, self.load_size)
            clear = TF.crop(clear, i, j, self.load_size, self.load_size)

        elif self.resize_or_crop in ['none', 'no']:
            pass

        else:
            raise ValueError('Unsupported resize_or_crop: {}'.format(self.resize_or_crop))

        hazy = TF.to_tensor(hazy)
        clear = TF.to_tensor(clear)

        # Keep the same normalization convention as the original visualization denormalize1().
        hazy = TF.normalize(hazy, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        clear = TF.normalize(clear, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

        return hazy, clear

    def __getitem__(self, index):
        hazy_path, clear_path = self.pairs[index]
        hazy = Image.open(hazy_path).convert('RGB')
        clear = Image.open(clear_path).convert('RGB')

        hazy, clear = self._transform_pair(hazy, clear)

        return {
            'clear': clear,
            'hazy': hazy,
            'hazy_paths': str(hazy_path),
            'clear_paths': str(clear_path),
        }



class OfflinePairedValDataset(Dataset):
    """
    Load paired validation/test data.

    Expected structure can be:
        val/hazy and val/clear
    or any two folders with matched filenames.

    Output:
        hazy_norm:  [-1, 1], model input
        clear_norm: [-1, 1], optional fallback for forward()
        hazy_01:    [0, 1], visualization
        clear_01:   [0, 1], metric/visualization
    """

    def __init__(self, input_dir, target_dir, load_size=256, max_images=None):
        self.input_dir = Path(input_dir)
        self.target_dir = Path(target_dir)
        self.load_size = int(load_size)

        if not self.input_dir.exists():
            raise FileNotFoundError("Cannot find validation input directory: {}".format(self.input_dir))
        if not self.target_dir.exists():
            raise FileNotFoundError("Cannot find validation target directory: {}".format(self.target_dir))

        input_paths = sorted([p for p in self.input_dir.iterdir() if p.is_file() and is_image_file(p)])
        target_names = set([p.name for p in self.target_dir.iterdir() if p.is_file() and is_image_file(p)])

        pairs = []
        missing = []
        for ip in input_paths:
            tp = self.target_dir / ip.name
            if ip.name in target_names and tp.exists():
                pairs.append((ip, tp))
            else:
                # fallback: match by stem if extension is different
                found = None
                for cand in self.target_dir.iterdir():
                    if cand.is_file() and is_image_file(cand) and cand.stem == ip.stem:
                        found = cand
                        break
                if found is not None:
                    pairs.append((ip, found))
                else:
                    missing.append(ip.name)

        if max_images is not None and int(max_images) > 0:
            pairs = pairs[:int(max_images)]

        if len(pairs) == 0:
            raise RuntimeError("No matched validation pairs found: {} vs {}".format(self.input_dir, self.target_dir))

        if len(missing) > 0:
            print("[Validation] Warning: {} validation inputs have no target and are skipped.".format(len(missing)))
            print("[Validation] First missing file: {}".format(missing[0]))

        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        hazy_path, clear_path = self.pairs[index]

        hazy = Image.open(hazy_path).convert("RGB")
        clear = Image.open(clear_path).convert("RGB")

        if hazy.size != clear.size:
            clear = clear.resize(hazy.size, Image.BICUBIC)

        if self.load_size is not None and self.load_size > 0:
            hazy = hazy.resize((self.load_size, self.load_size), Image.BICUBIC)
            clear = clear.resize((self.load_size, self.load_size), Image.BICUBIC)

        hazy_01 = TF.to_tensor(hazy)
        clear_01 = TF.to_tensor(clear)

        hazy_norm = TF.normalize(hazy_01.clone(), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        clear_norm = TF.normalize(clear_01.clone(), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))

        return {
            "hazy_norm": hazy_norm,
            "clear_norm": clear_norm,
            "hazy_01": hazy_01,
            "clear_01": clear_01,
            "hazy_paths": str(hazy_path),
            "clear_paths": str(clear_path),
        }


def tensor_batch_to_numpy_images(x):
    """
    Convert torch tensor batch [B, 3, H, W], range [0, 1], to numpy [B, H, W, 3].
    """
    x = x.detach().float().cpu().clamp(0.0, 1.0)
    return x.permute(0, 2, 3, 1).numpy()


def calc_batch_psnr(pred_01, target_01):
    pred = pred_01.detach().float().clamp(0.0, 1.0)
    target = target_01.detach().float().clamp(0.0, 1.0)
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3))
    psnr = 10.0 * torch.log10(1.0 / torch.clamp(mse, min=1e-12))
    return psnr.detach().cpu().numpy().tolist()


def calc_single_ssim_fallback(x, y):
    """
    Small dependency-free SSIM fallback.
    It is global SSIM, less strict than skimage windowed SSIM, but prevents validation from crashing
    when scikit-image is unavailable.
    x/y: numpy image [H, W, 3], range [0, 1].
    """
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    scores = []
    for c in range(3):
        xc = x[:, :, c]
        yc = y[:, :, c]
        mux = xc.mean()
        muy = yc.mean()
        vx = ((xc - mux) ** 2).mean()
        vy = ((yc - muy) ** 2).mean()
        vxy = ((xc - mux) * (yc - muy)).mean()
        score = ((2 * mux * muy + c1) * (2 * vxy + c2)) / ((mux ** 2 + muy ** 2 + c1) * (vx + vy + c2))
        scores.append(score)
    return float(np.mean(scores))


def calc_batch_ssim(pred_01, target_01):
    pred_np = tensor_batch_to_numpy_images(pred_01)
    target_np = tensor_batch_to_numpy_images(target_01)

    try:
        from skimage.metrics import structural_similarity
        scores = []
        for i in range(pred_np.shape[0]):
            try:
                score = structural_similarity(target_np[i], pred_np[i], channel_axis=2, data_range=1.0)
            except TypeError:
                score = structural_similarity(target_np[i], pred_np[i], multichannel=True, data_range=1.0)
            scores.append(float(score))
        return scores
    except Exception as e:
        if not hasattr(calc_batch_ssim, "_warned"):
            print("[Validation] skimage SSIM unavailable, using simple fallback SSIM. Detail: {}".format(e))
            calc_batch_ssim._warned = True
        return [calc_single_ssim_fallback(pred_np[i], target_np[i]) for i in range(pred_np.shape[0])]


def run_validation_inference(trainer, hazy_norm, clear_norm, config):
    """
    Infer dehazed image from current in-memory trainer.

    Preferred:
        trainer.sample(hazy)
    Fallback:
        trainer.gen(hazy) / trainer.netG(hazy)
    Last fallback:
        trainer.forward(clear, hazy, config)[0]
    """
    core = get_trainer_core(trainer)

    if hasattr(core, "sample"):
        return core.sample(hazy_norm)

    if hasattr(core, "gen"):
        return core.gen(hazy_norm)

    if hasattr(core, "netG"):
        return core.netG(hazy_norm)

    output = trainer.forward(clear_norm, hazy_norm, config)
    if isinstance(output, (list, tuple)):
        return output[0]
    return output


def append_validation_csv(csv_path, row):
    need_header = not osp.exists(csv_path)
    with open(csv_path, "a", encoding="utf-8") as f:
        if need_header:
            f.write(
                "global_epoch,iterations,avg_psnr,avg_ssim,num_images,"
                "best,best_ssim,timestamp\n"
            )
        f.write(
            "{global_epoch},{iterations},{avg_psnr:.6f},{avg_ssim:.6f},{num_images},"
            "{best:.6f},{best_ssim:.6f},{timestamp}\n".format(**row)
        )


def save_generator_state_dict_for_eval(trainer_core, path, epoch, iterations, metrics):
    """
    Save a generator checkpoint that can be directly used by most eval scripts.

    If trainer_core has .gen, save trainer_core.gen.state_dict().
    A sidecar JSON records epoch/iteration/metrics.
    """
    if hasattr(trainer_core, "gen"):
        state = trainer_core.gen.state_dict()
    elif hasattr(trainer_core, "netG"):
        state = trainer_core.netG.state_dict()
    elif hasattr(trainer_core, "G"):
        state = trainer_core.G.state_dict()
    else:
        state = trainer_core.state_dict()

    torch.save(state, path)

    meta_path = str(path) + ".json"
    meta = {
        "epoch": int(epoch),
        "iterations": int(iterations),
        "metrics": metrics,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)


@torch.no_grad()
def validate_current_model(
    trainer,
    val_loader,
    config,
    device,
    epoch,
    iterations,
    output_directory,
    save_images=True,
    visual_num=8,
    csv_detail_path=None,
    val_name="val",
    enable_csam_monitor=False,
):
    was_training = trainer.training
    trainer.eval()

    psnr_values = []
    ssim_values = []
    detail_rows = []

    visual_saved = False
    safe_val_name = str(val_name).replace("/", "_").replace("\\", "_").replace(" ", "_")
    val_visual_dir = osp.join(output_directory, "val_visuals", safe_val_name)
    if save_images:
        os.makedirs(val_visual_dir, exist_ok=True)

    for batch_idx, data in enumerate(val_loader):
        hazy_norm = data["hazy_norm"].to(device, non_blocking=True)
        clear_norm = data["clear_norm"].to(device, non_blocking=True)
        hazy_01 = data["hazy_01"].to(device, non_blocking=True)
        clear_01 = data["clear_01"].to(device, non_blocking=True)

        monitor_this_batch = bool(enable_csam_monitor) and batch_idx == 0
        set_csam_monitor(trainer, monitor_this_batch)

        dehazed_norm = run_validation_inference(trainer, hazy_norm, clear_norm, config)

        if monitor_this_batch:
            print_csam_monitor(
                trainer,
                phase="val:{}".format(val_name),
                epoch=epoch,
                iterations=iterations,
            )
            set_csam_monitor(trainer, False)

        dehazed_01 = ((dehazed_norm + 1.0) / 2.0).clamp(0.0, 1.0)

        batch_psnr = calc_batch_psnr(dehazed_01, clear_01)
        batch_ssim = calc_batch_ssim(dehazed_01, clear_01)

        psnr_values.extend(batch_psnr)
        ssim_values.extend(batch_ssim)

        hazy_paths = data.get("hazy_paths", [""] * len(batch_psnr))
        clear_paths = data.get("clear_paths", [""] * len(batch_psnr))

        for i in range(len(batch_psnr)):
            detail_rows.append({
                "image": osp.basename(hazy_paths[i]),
                "hazy_path": hazy_paths[i],
                "clear_path": clear_paths[i],
                "psnr": batch_psnr[i],
                "ssim": batch_ssim[i],
            })

        if save_images and (not visual_saved):
            n = min(int(visual_num), hazy_01.size(0))
            if n > 0:
                # Grid order: first row hazy, second row dehazed, third row clear.
                grid_tensor = torch.cat(
                    [hazy_01[:n].detach().cpu(), dehazed_01[:n].detach().cpu(), clear_01[:n].detach().cpu()],
                    dim=0
                )
                grid = torchvision.utils.make_grid(grid_tensor, nrow=n)
                out_path = osp.join(val_visual_dir, "epoch_{:04d}_iter_{}_{}_hazy_dehazed_clear.jpg".format(epoch, iterations, safe_val_name))
                torchvision.utils.save_image(grid, out_path)
                visual_saved = True

    avg_psnr = float(np.mean(psnr_values)) if len(psnr_values) > 0 else 0.0
    avg_ssim = float(np.mean(ssim_values)) if len(ssim_values) > 0 else 0.0

    if csv_detail_path is not None:
        os.makedirs(osp.dirname(csv_detail_path), exist_ok=True)
        with open(csv_detail_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["image", "hazy_path", "clear_path", "psnr", "ssim"])
            writer.writeheader()
            for row in detail_rows:
                writer.writerow({
                    "image": row["image"],
                    "hazy_path": row["hazy_path"],
                    "clear_path": row["clear_path"],
                    "psnr": "{:.6f}".format(row["psnr"]),
                    "ssim": "{:.6f}".format(row["ssim"]),
                })

    if was_training:
        trainer.train(True)

    return {
        "avg_psnr": avg_psnr,
        "avg_ssim": avg_ssim,
        "num_images": len(psnr_values),
    }


def load_val_state(val_state_path):
    if not osp.exists(val_state_path):
        return None
    with open(val_state_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_val_state(val_state_path, state):
    tmp_path = val_state_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    os.replace(tmp_path, val_state_path)


def sanitize_val_name(name):
    name = str(name).strip()
    if name == "":
        name = "val"
    safe = []
    for ch in name:
        if ch.isalnum() or ch in ["_", "-", "."]:
            safe.append(ch)
        else:
            safe.append("_")
    return "".join(safe)


def parse_val_sets_spec(spec):
    """
    Parse --val_sets.

    Format:
        name|input_dir|target_dir|max_images;name|input_dir|target_dir|max_images

    max_images is optional. If omitted, the global --val_max_images is used.
    Use <=0 to evaluate all images in that validation set.
    """
    val_sets = []
    spec = (spec or "").strip()
    if spec == "":
        return val_sets
    for item in spec.split(";"):
        item = item.strip()
        if item == "":
            continue
        parts = [x.strip() for x in item.split("|")]
        if len(parts) not in [3, 4]:
            raise ValueError(
                "Invalid --val_sets item: {}. Expected name|input_dir|target_dir|max_images".format(item)
            )
        name, input_dir, target_dir = parts[:3]
        max_images = None
        if len(parts) == 4 and parts[3] != "":
            max_images = int(parts[3])
        val_sets.append({
            "name": sanitize_val_name(name),
            "input_dir": input_dir,
            "target_dir": target_dir,
            "max_images": max_images,
        })
    return val_sets


def build_validation_loaders(args):
    """Build one or more validation loaders. Keeps old single-validation behavior."""
    val_load_size = args.val_loadSize if args.val_loadSize > 0 else args.loadSize
    specs = parse_val_sets_spec(getattr(args, "val_sets", ""))

    if len(specs) == 0:
        val_input_dir = args.val_input_dir
        val_target_dir = args.val_target_dir
        if val_input_dir == "":
            val_input_dir = osp.join(args.dataroot, "val", "hazy")
        if val_target_dir == "":
            val_target_dir = osp.join(args.dataroot, "val", "clear")
        specs = [{
            "name": "val",
            "input_dir": val_input_dir,
            "target_dir": val_target_dir,
            "max_images": args.val_max_images,
        }]

    loaders = []
    for spec in specs:
        input_dir = spec["input_dir"]
        target_dir = spec["target_dir"]
        max_images = spec.get("max_images")
        if max_images is None:
            max_images = args.val_max_images

        if not (osp.exists(input_dir) and osp.exists(target_dir)):
            print("[Validation:{}] skipped because dirs do not exist: {} | {}".format(
                spec["name"], input_dir, target_dir
            ))
            continue

        dataset_val = OfflinePairedValDataset(
            input_dir=input_dir,
            target_dir=target_dir,
            load_size=val_load_size,
            max_images=max_images,
        )
        val_loader = DataLoader(
            dataset_val,
            batch_size=args.val_batchSize,
            shuffle=False,
            num_workers=args.val_nThreads,
            drop_last=False,
            pin_memory=True,
        )
        loaders.append({
            "name": spec["name"],
            "input_dir": input_dir,
            "target_dir": target_dir,
            "loader": val_loader,
            "num_images": len(dataset_val),
        })
        print("#validation images [{}] = {}".format(spec["name"], len(dataset_val)))
        print("#validation batches [{}] = {}".format(spec["name"], len(val_loader)))
        print("[Validation:{}] input_dir={}".format(spec["name"], input_dir))
        print("[Validation:{}] target_dir={}".format(spec["name"], target_dir))

    return loaders


def aggregate_validation_results(per_set_results):
    """Weighted average over images across all validation sets."""
    total = sum(int(r.get("num_images", 0)) for r in per_set_results)
    if total <= 0:
        return {"avg_psnr": 0.0, "avg_ssim": 0.0, "num_images": 0}
    avg_psnr = sum(float(r["avg_psnr"]) * int(r["num_images"]) for r in per_set_results) / total
    avg_ssim = sum(float(r["avg_ssim"]) * int(r["num_images"]) for r in per_set_results) / total
    return {"avg_psnr": float(avg_psnr), "avg_ssim": float(avg_ssim), "num_images": int(total)}


def append_validation_by_set_csv(csv_path, rows):
    need_header = not osp.exists(csv_path)
    with open(csv_path, "a", encoding="utf-8") as f:
        if need_header:
            f.write(
                "global_epoch,iterations,val_name,avg_psnr,avg_ssim,num_images,"
                "input_dir,target_dir,timestamp\n"
            )
        for row in rows:
            f.write(
                "{global_epoch},{iterations},{val_name},{avg_psnr:.6f},{avg_ssim:.6f},{num_images},"
                "{input_dir},{target_dir},{timestamp}\n".format(**row)
            )

def get_trainer_core(trainer):
    # Compatible with both single GPU and DataParallel.
    if isinstance(trainer, nn.DataParallel):
        return trainer.module
    return trainer


def get_csam_module(trainer):
    core = get_trainer_core(trainer)
    gen = getattr(core, "gen", None)
    return getattr(gen, "csam_color_head", None) if gen is not None else None


def set_csam_monitor(trainer, enabled):
    module = get_csam_module(trainer)
    if module is None:
        return None
    module.enable_monitor = bool(enabled)
    if enabled:
        module.monitor_stats = {}
    return module


def should_monitor_csam(epoch_index, args):
    if not bool(getattr(args, "enable_csam_monitor", True)):
        return False
    if not bool(getattr(args, "use_csam", True)):
        return False
    freq = max(1, int(getattr(args, "csam_monitor_freq", 1)))
    return ((int(epoch_index) + 1) % freq) == 0


def print_csam_monitor(trainer, phase, epoch, iterations):
    module = get_csam_module(trainer)
    if module is None:
        print("[CSAMMonitor:{}] module not found".format(phase))
        return

    stats = getattr(module, "monitor_stats", {}) or {}
    if not stats:
        print("[CSAMMonitor:{}] no stats captured".format(phase))
        return

    print(
        "[CSAMMonitor:{}] Epoch {} | iter={} | module=gen.csam_color_head | "
        "hidden={} | alpha={:.6f} raw={:.6f} | bounds=OFF | "
        "attn(mean/std/min/max)={:.4f}/{:.4f}/{:.4f}/{:.4f} | "
        "fake_rgb_mean={:.4f}/{:.4f}/{:.4f} | color(diag/offdiag)={:.4f}/{:.4f} | "
        "fake_ratio={:.6f} residual_ratio={:.6f} delta_ratio={:.6f} output_ratio={:.6f} | "
        "norm_scale(mean/min)={:.4f}/{:.4f}".format(
            phase,
            int(epoch),
            int(iterations),
            int(stats.get("hidden_channels", 0)),
            float(stats.get("gamma", 0.0)),
            float(stats.get("gamma_raw", 0.0)),
            float(stats.get("attn_mean", 0.0)),
            float(stats.get("attn_std", 0.0)),
            float(stats.get("attn_min", 0.0)),
            float(stats.get("attn_max", 0.0)),
            float(stats.get("fake_r_mean", 0.0)),
            float(stats.get("fake_g_mean", 0.0)),
            float(stats.get("fake_b_mean", 0.0)),
            float(stats.get("color_diag_mean", 0.0)),
            float(stats.get("color_offdiag_abs", 0.0)),
            float(stats.get("fake_ratio", 0.0)),
            float(stats.get("residual_ratio", 0.0)),
            float(stats.get("delta_ratio", 0.0)),
            float(stats.get("output_ratio", 0.0)),
            float(stats.get("norm_scale_mean", 0.0)),
            float(stats.get("norm_scale_min", 0.0)),
        )
    )


def _grad_abs(parameter):
    grad = getattr(parameter, "grad", None)
    return float(grad.detach().abs().mean().item()) if grad is not None else 0.0


def _module_grad_abs(module):
    values = []
    for parameter in module.parameters():
        if parameter.grad is not None:
            values.append(parameter.grad.detach().abs().mean())
    if not values:
        return 0.0
    return float(torch.stack(values).mean().item())


def print_csam_grad(trainer, epoch, iterations):
    module = get_csam_module(trainer)
    if module is None:
        print("[CSAMGrad] module not found")
        return

    print(
        "[CSAMGrad] Epoch {} | iter={} | module=gen.csam_color_head | "
        "alpha_raw={:.6f} alpha_grad_abs={:.6e} attn_scale_grad_abs={:.6e} | "
        "color_correction_grad_abs={:.6e} feature_in_grad_abs={:.6e} | "
        "qk_grad_abs={:.6e} value_grad_abs={:.6e} local_grad_abs={:.6e} proj_grad_abs={:.6e}".format(
            int(epoch),
            int(iterations),
            float(module.gamma_raw.detach().float().item()),
            _grad_abs(module.gamma_raw),
            _grad_abs(module.attn_scale),
            _module_grad_abs(module.color_correction),
            _module_grad_abs(module.feature_in),
            _module_grad_abs(module.qk),
            _module_grad_abs(module.value),
            _module_grad_abs(module.local),
            _module_grad_abs(module.proj),
        )
    )


class TeeLogger(object):
    """Write stdout to both terminal and a log file."""
    def __init__(self, log_path):
        self.terminal = sys.stdout
        self.log = open(log_path, "a", encoding="utf-8", buffering=1)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        try:
            self.log.close()
        except Exception:
            pass


def load_stable_state(state_path):
    if not osp.exists(state_path):
        return None
    with open(state_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_stable_state(state_path, state):
    tmp_path = state_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    os.replace(tmp_path, state_path)


def append_epoch_loss_csv(csv_path, row):
    need_header = not osp.exists(csv_path)
    with open(csv_path, "a", encoding="utf-8") as f:
        if need_header:
            f.write(
                "global_epoch,iterations,avg_recon_loss,best_recon_loss,"
                "stable_count,recent_range,relative_range,is_stable,timestamp\n"
            )
        f.write(
            "{global_epoch},{iterations},{avg_recon_loss:.10f},{best_recon_loss:.10f},"
            "{stable_count},{recent_range},{relative_range},{is_stable},{timestamp}\n".format(**row)
        )


def get_optimizer_lrs(optimizer):
    return [float(group.get("lr", 0.0)) for group in optimizer.param_groups]


def set_optimizer_lrs(optimizer, lrs):
    if lrs is None:
        return
    if not isinstance(lrs, (list, tuple)):
        lrs = [float(lrs)]
    for i, group in enumerate(optimizer.param_groups):
        lr = float(lrs[i]) if i < len(lrs) else float(lrs[-1])
        group["lr"] = lr


def read_lrs_from_optimizer_checkpoint(checkpoint_directory):
    optimizer_path = osp.join(checkpoint_directory, "optimizer.pt")
    if not osp.exists(optimizer_path):
        return None

    try:
        state_dict = torch.load(optimizer_path, map_location="cpu")
        gen_lrs = [float(g["lr"]) for g in state_dict["gen"]["param_groups"]]
        dis_lrs = [float(g["lr"]) for g in state_dict["dis"]["param_groups"]]
        return {
            "gen_lrs": gen_lrs,
            "dis_lrs": dis_lrs,
            "source": optimizer_path,
        }
    except Exception as e:
        print("[LRState] Failed to read optimizer checkpoint lr from {}: {}".format(optimizer_path, e))
        return None


def save_lr_state(lr_state_path, trainer_core, iterations, epoch):
    state = {
        "gen_lrs": get_optimizer_lrs(trainer_core.gen_opt),
        "dis_lrs": get_optimizer_lrs(trainer_core.dis_opt),
        "iterations": int(iterations),
        "epoch": int(epoch),
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp_path = lr_state_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    os.replace(tmp_path, lr_state_path)


def load_lr_state(lr_state_path):
    if not osp.exists(lr_state_path):
        return None
    with open(lr_state_path, "r", encoding="utf-8") as f:
        return json.load(f)


def restore_lrs_after_resume(trainer_core, checkpoint_directory, prefer_lr_state=True):
    """
    The model resume method may overwrite optimizer lr to 1e-4 after loading optimizer.pt.
    This function restores the real previous lr from lr_state.json if available,
    otherwise from optimizer.pt.
    """
    lr_state_path = osp.join(checkpoint_directory, "lr_state.json")

    lr_state = None
    if prefer_lr_state:
        lr_state = load_lr_state(lr_state_path)
        if lr_state is not None:
            lr_state["source"] = lr_state_path

    if lr_state is None:
        lr_state = read_lrs_from_optimizer_checkpoint(checkpoint_directory)

    if lr_state is None:
        print("[LRState] No previous lr state found. Keep current optimizer lr.")
        return None

    set_optimizer_lrs(trainer_core.gen_opt, lr_state.get("gen_lrs"))
    set_optimizer_lrs(trainer_core.dis_opt, lr_state.get("dis_lrs"))

    print(
        "[LRState] Restored lr from {} | gen_lrs={} | dis_lrs={}".format(
            lr_state.get("source", "unknown"),
            get_optimizer_lrs(trainer_core.gen_opt),
            get_optimizer_lrs(trainer_core.dis_opt),
        )
    )
    return lr_state


def main():
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True

    main_worker(args)


def main_worker(args):

    cudnn.benchmark = True

    config = get_config(args.config)

    # Optional CSAM color-calibration head placed after the original Refine output.
    config['use_csam'] = bool(args.use_csam)
    config['csam_hidden_channels'] = int(args.csam_hidden_channels)
    # NoBounds ablation: gamma_max is disabled in the model. Retain an
    # infinite sentinel in config so logs/checkpoints cannot be mistaken for
    # the bounded Full Model.
    config['csam_gamma_max'] = float("inf")
    config['csam_gamma_init'] = float(args.csam_gamma_init)
    config['csam_aux_w'] = float(args.csam_aux_w)
    config['csam_color_w'] = float(args.csam_color_w)
    config['csam_luma_w'] = float(args.csam_luma_w)

    # training output directory and auto log file
    output_directory = osp.join(args.output_path + "/checkpoints", args.name)
    checkpoint_directory, image_directory = prepare_sub_folder(output_directory)

    log_path = osp.join(output_directory, args.log_file)
    sys.stdout = TeeLogger(log_path)

    print("\n========== Training started at {} ==========".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    print("Log file: {}".format(log_path))
    print(
        "[CSAMColorHead-NoBounds] enabled={} | hidden={} | "
        "alpha_init={} | bounds=OFF".format(
            config['use_csam'],
            config['csam_hidden_channels'],
            config['csam_gamma_init'],
        )
    )
    print(
        "[CSAMSupervision] aux_w={} | color_w={} | luma_w={}".format(
            config['csam_aux_w'],
            config['csam_color_w'],
            config['csam_luma_w'],
        )
    )
    print("[ReconstructionLoss] plain_L1=True | t_map_weighting=False | dense_region_L1=False")
    print(
        "[CSAMMonitor] enabled={} | frequency={} epoch(s)".format(
            bool(args.enable_csam_monitor),
            max(1, int(args.csam_monitor_freq)),
        )
    )
    print("==========\nArgs:{}\n==========".format(args))

    # data load
    dataset_train = OfflinePairedHazeDataset(
        dataroot=args.dataroot,
        load_size=args.loadSize,
        resize_or_crop=args.resize_or_crop,
        max_dataset_size=args.max_dataset_size
    )

    data_loader_train = DataLoader(
        dataset_train,
        batch_size=args.batchSize,
        shuffle=(not args.serial_batches),
        num_workers=args.nThreads,
        drop_last=True,
        pin_memory=True
    )

    dataset_size = len(dataset_train)
    print('#training images = %d' % dataset_size)
    print('#training batches per epoch = %d' % len(data_loader_train))

    # validation data loaders. Supports either the old single validation set or --val_sets.
    val_loaders = []
    if args.use_val:
        val_loaders = build_validation_loaders(args)
        if len(val_loaders) == 0:
            print("[Validation] Disabled because no valid validation dirs were found.")
            args.use_val = False

    # Trainer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = DehazeNet(config).to(device)

    iterations = trainer.resume(checkpoint_directory, hyperparameters=config) if args.resume else 0

    if torch.cuda.device_count() > 1:
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        trainer = nn.DataParallel(trainer, device_ids=range(torch.cuda.device_count()))

    trainer.train(True)

    trainer_core = get_trainer_core(trainer)

    if args.resume and args.restore_lr:
        restore_lrs_after_resume(
            trainer_core=trainer_core,
            checkpoint_directory=checkpoint_directory,
            prefer_lr_state=True,
        )
    else:
        print(
            "[LRState] Current lr | gen_lrs={} | dis_lrs={}".format(
                get_optimizer_lrs(trainer_core.gen_opt),
                get_optimizer_lrs(trainer_core.dis_opt),
            )
        )

    # Stable-loss stopping monitor.
    # It does not change the original SSID optimization process.
    # It only stops training when epoch-level reconstruction loss becomes nearly stable.
    stable_state_path = osp.join(checkpoint_directory, "stable_state.json")
    loss_csv_path = osp.join(output_directory, "epoch_loss_history.csv")
    lr_state_path = osp.join(checkpoint_directory, "lr_state.json")

    val_csv_path = osp.join(output_directory, "val_metrics.csv")
    val_epoch_csv_dir = osp.join(output_directory, "val_epoch_csv")
    val_state_path = osp.join(checkpoint_directory, "val_state.json")
    if args.use_val:
        os.makedirs(val_epoch_csv_dir, exist_ok=True)

    recon_loss_history = []
    stable_count = 0
    best_recon_loss = float("inf")

    best_val_psnr = -1.0
    best_val_ssim = -1.0

    # Global epoch index is 0-based. Printed epoch number is global_epoch + 1.
    start_epoch = 0

    if args.resume:
        stable_state = load_stable_state(stable_state_path)
        if stable_state is not None:
            recon_loss_history = stable_state.get("recon_loss_history", [])
            stable_count = int(stable_state.get("stable_count", 0))
            best_recon_loss = float(stable_state.get("best_recon_loss", float("inf")))
            start_epoch = int(stable_state.get("last_finished_epoch", -1)) + 1
            saved_iterations = int(stable_state.get("iterations", iterations))
            print(
                "[ResumeState] Loaded stable state: last_finished_epoch={} | "
                "next_epoch={} | history_len={} | stable_count={} | "
                "best_recon_loss={:.8f} | state_iterations={} | model_iterations={}".format(
                    int(stable_state.get("last_finished_epoch", -1)) + 1,
                    start_epoch + 1,
                    len(recon_loss_history),
                    stable_count,
                    best_recon_loss,
                    saved_iterations,
                    iterations
                )
            )
        else:
            # Backward-compatible fallback for old checkpoints that do not have stable_state.json.
            # This can recover the epoch number approximately from iterations and current batches/epoch.
            # Exact history cannot be recovered unless a previous stable_state.json exists.
            if len(data_loader_train) > 0:
                start_epoch = int(iterations // len(data_loader_train))
            print(
                "[ResumeState] No stable_state.json found. "
                "Infer next_epoch={} from iterations={} and batches_per_epoch={}. "
                "Stable-loss history will be rebuilt from this run.".format(
                    start_epoch + 1,
                    iterations,
                    len(data_loader_train)
                )
            )

    if args.resume and args.use_val:
        val_state = load_val_state(val_state_path)
        if val_state is not None:
            best_val_psnr = float(val_state.get("best_val_psnr", -1.0))
            best_val_ssim = float(val_state.get("best_val_ssim", -1.0))
            print(
                "[ValidationState] Loaded: best_val_psnr={:.6f} | best_val_ssim={:.6f}".format(
                    best_val_psnr,
                    best_val_ssim
                )
            )

    if args.resume_start_epoch > 0:
        start_epoch = args.resume_start_epoch - 1
        print("[ResumeState] Override next epoch by --resume_start_epoch: {}".format(args.resume_start_epoch))

    if start_epoch >= args.epochs:
        print(
            "[ResumeState] start_epoch={} is already >= args.epochs={}. "
            "Nothing to train. Increase --epochs if you want to continue.".format(
                start_epoch + 1,
                args.epochs
            )
        )
        return

    for epoch in range(start_epoch, args.epochs):
        epoch_recon_loss = 0.0
        epoch_csam_aux_loss = 0.0
        epoch_csam_color_loss = 0.0
        epoch_csam_luma_loss = 0.0
        epoch_batches = 0
        for it, data in enumerate(data_loader_train):
            clear, pseudo_hazy = data['clear'].to(device, non_blocking=True), data['hazy'].to(device, non_blocking=True)

            monitor_this_batch = should_monitor_csam(epoch, args) and it == 0
            set_csam_monitor(trainer, monitor_this_batch)

            dehazed, loss_dis_total, loss_gen_total, loss_gen_adv_recon, loss_gen_recon_x, loss_gen_vgg_f, loss_csam_aux, loss_csam_color, loss_csam_luma = trainer.forward(clear, pseudo_hazy, config)

            loss_G = loss_gen_total.mean()
            loss_D = loss_dis_total.mean()
            loss_D = loss_D * 0.5

            trainer_core = get_trainer_core(trainer)
            trainer_core.gen_update(loss_G)

            if monitor_this_batch:
                print_csam_monitor(
                    trainer,
                    phase="train",
                    epoch=epoch + 1,
                    iterations=iterations,
                )
                print_csam_grad(
                    trainer,
                    epoch=epoch + 1,
                    iterations=iterations,
                )
                set_csam_monitor(trainer, False)

            trainer_core.dis_update(loss_D)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            # Monitor reconstruction loss at epoch level.
            # GAN losses may oscillate, so stable stopping only uses loss_gen_recon_x.
            epoch_recon_loss += loss_gen_recon_x.mean().item()
            epoch_csam_aux_loss += loss_csam_aux.mean().item()
            epoch_csam_color_loss += loss_csam_color.mean().item()
            epoch_csam_luma_loss += loss_csam_luma.mean().item()
            epoch_batches += 1

            if (iterations + 1) % config['image_display_iter'] == 0:
                x_clear = denormalize1(clear)
                x_hazy = denormalize1(pseudo_hazy)
                syn_hazy = denormalize1(dehazed)
                torchvision.utils.save_image(
                    torchvision.utils.make_grid(torch.cat((x_clear, x_hazy, syn_hazy), 0),
                                                nrow=x_clear.shape[0]),
                    os.path.join(image_directory, '{}.jpg'.format(iterations)))

            iterations += 1

            if (iterations + 1) % config['snapshot_save_iter'] == 0:
                trainer_core.save(checkpoint_directory, iterations)

        avg_recon_loss = epoch_recon_loss / max(epoch_batches, 1)
        avg_csam_aux_loss = epoch_csam_aux_loss / max(epoch_batches, 1)
        avg_csam_color_loss = epoch_csam_color_loss / max(epoch_batches, 1)
        avg_csam_luma_loss = epoch_csam_luma_loss / max(epoch_batches, 1)
        recon_loss_history.append(avg_recon_loss)

        trainer_core = get_trainer_core(trainer)

        print(
            "[Epoch {}/{}] avg reconstruction loss: {:.8f} | "
            "csam_aux/color/luma={:.6f}/{:.6f}/{:.6f} | "
            "iterations: {} | gen_lr: {} | dis_lr: {}".format(
                epoch + 1,
                args.epochs,
                avg_recon_loss,
                avg_csam_aux_loss,
                avg_csam_color_loss,
                avg_csam_luma_loss,
                iterations,
                get_optimizer_lrs(trainer_core.gen_opt),
                get_optimizer_lrs(trainer_core.dis_opt),
            )
        )

        # Validate with current in-memory checkpoint at the end of this epoch.
        if args.use_val and len(val_loaders) > 0 and ((epoch + 1) % args.val_freq == 0):
            per_set_results = []
            by_set_csv_rows = []
            for val_info in val_loaders:
                val_name = val_info["name"]
                val_detail_csv = osp.join(
                    val_epoch_csv_dir,
                    val_name,
                    "epoch_{:04d}_iter_{}_{}_metrics.csv".format(epoch + 1, iterations, val_name)
                ) if args.val_save_detail_csv else None

                result = validate_current_model(
                    trainer=trainer,
                    val_loader=val_info["loader"],
                    config=config,
                    device=device,
                    epoch=epoch + 1,
                    iterations=iterations,
                    output_directory=output_directory,
                    save_images=args.val_save_images,
                    visual_num=args.val_visual_num,
                    csv_detail_path=val_detail_csv,
                    val_name=val_name,
                    enable_csam_monitor=should_monitor_csam(epoch, args),
                )
                result["name"] = val_name
                result["input_dir"] = val_info["input_dir"]
                result["target_dir"] = val_info["target_dir"]
                per_set_results.append(result)

                print(
                    "[Validation:{}] Epoch {}/{} | PSNR={:.4f} | SSIM={:.4f} | images={}".format(
                        val_name,
                        epoch + 1,
                        args.epochs,
                        result["avg_psnr"],
                        result["avg_ssim"],
                        result["num_images"],
                    )
                )

                by_set_csv_rows.append({
                    "global_epoch": epoch + 1,
                    "iterations": iterations,
                    "val_name": val_name,
                    "avg_psnr": result["avg_psnr"],
                    "avg_ssim": result["avg_ssim"],
                    "num_images": result["num_images"],
                    "input_dir": val_info["input_dir"],
                    "target_dir": val_info["target_dir"],
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })

            val_result = aggregate_validation_results(per_set_results)
            print(
                "[Validation:combined] Epoch {}/{} | PSNR={:.4f} | SSIM={:.4f} | images={} | best={:.4f} | best_ssim={:.4f}".format(
                    epoch + 1,
                    args.epochs,
                    val_result["avg_psnr"],
                    val_result["avg_ssim"],
                    val_result["num_images"],
                    max(best_val_psnr, val_result["avg_psnr"]),
                    max(best_val_ssim, val_result["avg_ssim"]),
                )
            )

            improved_psnr = val_result["avg_psnr"] > best_val_psnr
            improved_ssim = val_result["avg_ssim"] > best_val_ssim

            if improved_psnr:
                best_val_psnr = val_result["avg_psnr"]
                if args.save_best_val:
                    save_generator_state_dict_for_eval(
                        trainer_core,
                        osp.join(checkpoint_directory, "gen_best_val_psnr.pt"),
                        epoch + 1,
                        iterations,
                        {
                            "avg_psnr": val_result["avg_psnr"],
                            "avg_ssim": val_result["avg_ssim"],
                            "num_images": val_result["num_images"],
                            "per_set": per_set_results,
                        },
                    )
                    print("[Validation] Saved best PSNR generator: {:.4f}".format(best_val_psnr))

            if improved_ssim:
                best_val_ssim = val_result["avg_ssim"]
                if args.save_best_val:
                    save_generator_state_dict_for_eval(
                        trainer_core,
                        osp.join(checkpoint_directory, "gen_best_val_ssim.pt"),
                        epoch + 1,
                        iterations,
                        {
                            "avg_psnr": val_result["avg_psnr"],
                            "avg_ssim": val_result["avg_ssim"],
                            "num_images": val_result["num_images"],
                            "per_set": per_set_results,
                        },
                    )
                    print("[Validation] Saved best SSIM generator: {:.4f}".format(best_val_ssim))

            append_validation_csv(val_csv_path, {
                "global_epoch": epoch + 1,
                "iterations": iterations,
                "avg_psnr": val_result["avg_psnr"],
                "avg_ssim": val_result["avg_ssim"],
                "num_images": val_result["num_images"],
                "best": best_val_psnr,
                "best_ssim": best_val_ssim,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })
            append_validation_by_set_csv(osp.join(output_directory, "val_metrics_by_set.csv"), by_set_csv_rows)

            save_val_state(val_state_path, {
                "last_validated_epoch": epoch,
                "iterations": iterations,
                "best_val_psnr": best_val_psnr,
                "best_val_ssim": best_val_ssim,
                "per_set_last": per_set_results,
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })

        if avg_recon_loss < best_recon_loss:
            best_recon_loss = avg_recon_loss
            if args.save_best:
                trainer_core.save(checkpoint_directory, iterations)
                print("[StableStop] Save current best checkpoint. best_recon_loss={:.8f}".format(best_recon_loss))

        trainer_core.update_learning_rate()

        # Save current learning rate after scheduler step, so interrupted training can resume exactly.
        save_lr_state(lr_state_path, trainer_core, iterations, epoch)

        print(
            "[LRState] After scheduler step | gen_lrs={} | dis_lrs={}".format(
                get_optimizer_lrs(trainer_core.gen_opt),
                get_optimizer_lrs(trainer_core.dis_opt),
            )
        )

        # Stop when recent reconstruction loss becomes sufficiently stable.
        # Condition:
        #   after stable_start_epoch,
        #   use the latest stable_window epoch losses,
        #   if max(loss)-min(loss) <= stable_delta for stable_patience consecutive checks, stop.
        recent_range = float("nan")
        relative_range = float("nan")
        is_stable = False

        if args.use_stable_stop:
            if (epoch + 1) < args.stable_start_epoch:
                print(
                    "[StableStop] skip: global_epoch={} < stable_start_epoch={}".format(
                        epoch + 1,
                        args.stable_start_epoch
                    )
                )
            elif len(recon_loss_history) < args.stable_window:
                print(
                    "[StableStop] waiting history: {}/{} epochs collected".format(
                        len(recon_loss_history),
                        args.stable_window
                    )
                )
            else:
                recent_losses = recon_loss_history[-args.stable_window:]
                recent_max = max(recent_losses)
                recent_min = min(recent_losses)
                recent_range = recent_max - recent_min
                recent_mean = sum(recent_losses) / len(recent_losses)
                relative_range = recent_range / max(abs(recent_mean), 1e-12)

                is_stable = (
                    recent_range <= args.stable_delta or
                    relative_range <= args.stable_rel_delta
                )

                print(
                    "[StableStop] window={} | range={:.8f} | rel_range={:.6f} | "
                    "abs_thr={:.8f} | rel_thr={:.6f} | stable={}".format(
                        args.stable_window,
                        recent_range,
                        relative_range,
                        args.stable_delta,
                        args.stable_rel_delta,
                        is_stable
                    )
                )

                if is_stable:
                    stable_count += 1
                    print("[StableStop] stable_count: {}/{}".format(stable_count, args.stable_patience))
                else:
                    stable_count = 0

        # Save stable-loss state and epoch-level loss log after every epoch.
        stable_state = {
            "last_finished_epoch": epoch,
            "iterations": iterations,
            "recon_loss_history": recon_loss_history,
            "stable_count": stable_count,
            "best_recon_loss": best_recon_loss,
            "best_val_psnr": best_val_psnr,
            "best_val_ssim": best_val_ssim,
            "gen_lrs": get_optimizer_lrs(trainer_core.gen_opt),
            "dis_lrs": get_optimizer_lrs(trainer_core.dis_opt),
            "args_epochs": args.epochs,
            "stable_start_epoch": args.stable_start_epoch,
            "stable_window": args.stable_window,
            "stable_patience": args.stable_patience,
            "stable_delta": args.stable_delta,
            "stable_rel_delta": args.stable_rel_delta,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        save_stable_state(stable_state_path, stable_state)

        append_epoch_loss_csv(loss_csv_path, {
            "global_epoch": epoch + 1,
            "iterations": iterations,
            "avg_recon_loss": avg_recon_loss,
            "best_recon_loss": best_recon_loss,
            "stable_count": stable_count,
            "recent_range": recent_range,
            "relative_range": relative_range,
            "is_stable": is_stable,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

        if args.use_stable_stop and stable_count >= args.stable_patience:
            print(
                "[StableStop] Stop training at epoch {} because reconstruction loss is stable. "
                "best_recon_loss={:.8f}".format(
                    epoch + 1,
                    best_recon_loss
                )
            )
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="")
    # data
    parser.add_argument('-b', '--batchSize', type=int, default=4)
    parser.add_argument('--serial_batches', action='store_true',
                        help='if true, takes images in order to make batches, otherwise takes them randomly')
    parser.add_argument('--nThreads', default=16, type=int, help='# threads for loading data')
    parser.add_argument('--dataroot', type=str, default='')
    parser.add_argument('--max_dataset_size', type=int, default=float("inf"),
                        help='Maximum number of samples allowed per dataset. If the dataset directory contains more than max_dataset_size, only a subset is loaded.')
    parser.add_argument('--resize_or_crop', type=str, default='resize',
                        help='scaling and cropping of images at load time [resize_and_crop|crop|scale_width|scale_width_and_crop]')
    parser.add_argument('--loadSize', type=int, default=256, help='scale images to this size')

    parser.add_argument('--isTrain', default=True, help='training')

    # gan config
    parser.add_argument('--config', type=str, default='./configs/latest.yaml', help='Path to the config file.')
    parser.add_argument('--output_path', type=str, default='.', help="outputs path")
    parser.add_argument('--name', type=str, default='latest', help="outputs path")

    # CSAM color-calibration head and ablation settings
    parser.add_argument(
        '--use_csam',
        action='store_true',
        default=True,
        help='Enable the CSAM-style color-calibration residual head after Refine.'
    )
    parser.add_argument(
        '--no_csam',
        dest='use_csam',
        action='store_false',
        help='Disable CSAM and use the original SSID CAB + Refine output.'
    )
    parser.add_argument(
        '--csam_hidden_channels',
        type=int,
        default=24,
        help='Hidden channel width of the CSAM color-calibration head.'
    )
    parser.add_argument(
        '--csam_gamma_max',
        type=float,
        default=0.08,
        help='Ignored in the NoBounds ablation; retained only for CLI compatibility.'
    )
    parser.add_argument(
        '--csam_gamma_init',
        type=float,
        default=0.005,
        help='Initial effective residual strength of the CSAM head.'
    )
    parser.add_argument(
        '--csam_aux_w',
        type=float,
        default=0.5,
        help='Weight for direct supervision of the CSAM color-guide image.'
    )
    parser.add_argument(
        '--csam_color_w',
        type=float,
        default=0.5,
        help='Weight for final-output chroma supervision.'
    )
    parser.add_argument(
        '--csam_luma_w',
        type=float,
        default=0.25,
        help='Weight for final-output luminance supervision.'
    )
    parser.add_argument(
        '--enable_csam_monitor',
        action='store_true',
        default=True,
        help='Log CSAM attention, color statistics, residual ratios, and gradients.'
    )
    parser.add_argument(
        '--no_csam_monitor',
        dest='enable_csam_monitor',
        action='store_false',
        help='Disable CSAM forward and gradient monitoring.'
    )
    parser.add_argument(
        '--csam_monitor_freq',
        type=int,
        default=1,
        help='Monitor CSAM once every N epochs.'
    )

    parser.add_argument('--epochs', type=int, default=300)
    # training configs
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument(
        "--resume",
        nargs="?",
        const=True,
        default=False,
        type=lambda x: str(x).lower() in ["true", "1", "yes", "y"],
        help="Resume from existing checkpoint. Supports --resume or --resume True."
    )

    # stable-loss stopping
    parser.add_argument(
        '--use_stable_stop',
        action='store_true',
        default=True,
        help='Stop training when epoch-level reconstruction loss becomes stable.'
    )
    parser.add_argument(
        '--no_stable_stop',
        dest='use_stable_stop',
        action='store_false',
        help='Disable stable-loss stopping and train until --epochs.'
    )
    parser.add_argument(
        '--stable_start_epoch',
        type=int,
        default=50,
        help='Start checking stable loss after this epoch.'
    )
    parser.add_argument(
        '--stable_window',
        type=int,
        default=10,
        help='Number of recent epochs used to judge whether loss is stable.'
    )
    parser.add_argument(
        '--stable_patience',
        type=int,
        default=3,
        help='Stop after this many consecutive stable windows.'
    )
    parser.add_argument(
        '--stable_delta',
        type=float,
        default=1e-4,
        help='Absolute threshold for max-min reconstruction loss in a recent window.'
    )
    parser.add_argument(
        '--stable_rel_delta',
        type=float,
        default=0.002,
        help='Relative threshold for max-min reconstruction loss divided by mean loss.'
    )
    parser.add_argument(
        '--save_best',
        action='store_true',
        default=True,
        help='Save checkpoint whenever a new best reconstruction loss is reached.'
    )
    parser.add_argument(
        '--no_save_best',
        dest='save_best',
        action='store_false',
        help='Disable saving checkpoints on new best reconstruction loss.'
    )
    parser.add_argument(
        '--resume_start_epoch',
        type=int,
        default=-1,
        help='Optional 1-based next epoch number when resuming. Use only if automatic epoch inference is wrong.'
    )
    parser.add_argument(
        '--log_file',
        type=str,
        default='training_log.txt',
        help='Training log filename saved under output_path/checkpoints/name/.'
    )
    parser.add_argument(
        '--restore_lr',
        action='store_true',
        default=True,
        help='Restore the previous learning rate from lr_state.json or optimizer.pt when resuming.'
    )
    parser.add_argument(
        '--no_restore_lr',
        dest='restore_lr',
        action='store_false',
        help='Disable lr restoration and keep whatever lr model.resume() leaves.'
    )

    # validation after each epoch
    parser.add_argument(
        '--use_val',
        action='store_true',
        default=True,
        help='Run PSNR/SSIM validation at the end of epochs.'
    )
    parser.add_argument(
        '--no_val',
        dest='use_val',
        action='store_false',
        help='Disable validation during training.'
    )
    parser.add_argument(
        '--val_input_dir',
        type=str,
        default='',
        help='Validation hazy/input directory. Default: dataroot/val/hazy.'
    )
    parser.add_argument(
        '--val_target_dir',
        type=str,
        default='',
        help='Validation clear/GT directory. Default: dataroot/val/clear.'
    )
    parser.add_argument(
        '--val_sets',
        type=str,
        default='',
        help='Multiple validation sets, separated by semicolons. Format: name|input_dir|target_dir|max_images. max_images is optional; use <=0 for all. If empty, falls back to --val_input_dir/--val_target_dir or dataroot/val.'
    )
    parser.add_argument(
        '--val_freq',
        type=int,
        default=1,
        help='Run validation every N epochs.'
    )
    parser.add_argument(
        '--val_batchSize',
        type=int,
        default=4,
        help='Validation batch size.'
    )
    parser.add_argument(
        '--val_nThreads',
        type=int,
        default=4,
        help='Validation dataloader workers.'
    )
    parser.add_argument(
        '--val_max_images',
        type=int,
        default=500,
        help='Maximum validation images. Use <=0 for all.'
    )
    parser.add_argument(
        '--val_loadSize',
        type=int,
        default=-1,
        help='Validation resize size. Default: use --loadSize.'
    )
    parser.add_argument(
        '--val_save_images',
        action='store_true',
        default=True,
        help='Save hazy/dehazed/clear validation visualization grid after validation.'
    )
    parser.add_argument(
        '--no_val_save_images',
        dest='val_save_images',
        action='store_false',
        help='Disable validation visualization image saving.'
    )
    parser.add_argument(
        '--val_visual_num',
        type=int,
        default=8,
        help='Number of validation images shown in the saved grid.'
    )
    parser.add_argument(
        '--val_save_detail_csv',
        action='store_true',
        default=False,
        help='Save per-image validation PSNR/SSIM CSV for every validated epoch.'
    )
    parser.add_argument(
        '--save_best_val',
        action='store_true',
        default=True,
        help='Save gen_best_val_psnr.pt and gen_best_val_ssim.pt during validation.'
    )
    parser.add_argument(
        '--no_save_best_val',
        dest='save_best_val',
        action='store_false',
        help='Disable saving best validation generator checkpoints.'
    )

    main()
