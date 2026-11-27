import os
import random
import sys
import argparse
import numpy as np
import torch

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from torchvision.utils import save_image

from data.aligned_dataset import AlignedDataset

# SSID 消融，必须保留

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--clear_dir",
        type=str,
        required=True,
        help="Directory containing the same 5441 clear images."
    )

    parser.add_argument(
        "--out_root",
        type=str,
        required=True,
        help="Output dataset root."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=12001
    )

    args = parser.parse_args()

    # ---------------------------------------------------------
    # 1. Fix random seed
    # ---------------------------------------------------------
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---------------------------------------------------------
    # 2. Construct the options required by the original
    #    SSID AlignedDataset
    # ---------------------------------------------------------
    class Opt:
        pass

    opt = Opt()

    opt.dataroot = args.clear_dir
    opt.isTrain = True

    # batchSize=1 ensures __len__ keeps all images
    opt.batchSize = 1

    # Required by get_transform()
    opt.resize_or_crop = "resize"
    opt.loadSize = 256

    # ---------------------------------------------------------
    # 3. Load original SSID haze generator
    # ---------------------------------------------------------
    dataset = AlignedDataset()
    dataset.initialize(opt)

    print("Number of clear images:", len(dataset))

    # ---------------------------------------------------------
    # 4. Output directories
    # ---------------------------------------------------------
    out_root = Path(args.out_root)

    trainA = out_root / "trainA"   # SSID pseudo-hazy
    trainB = out_root / "trainB"   # clear target

    trainA.mkdir(parents=True, exist_ok=True)
    trainB.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 5. Generate exactly one SSID haze image for each clear
    # ---------------------------------------------------------
    for i in range(len(dataset)):

        data = dataset[i]

        clear = data["clear"]
        hazy = data["hazy"]

        # Original SSID tensors are normalized to [-1, 1].
        # Convert them back to [0, 1] before saving.
        clear_01 = (clear + 1.0) / 2.0
        hazy_01 = (hazy + 1.0) / 2.0

        clear_01 = clear_01.clamp(0.0, 1.0)
        hazy_01 = hazy_01.clamp(0.0, 1.0)

        src_path = Path(dataset.paths[i])

        # Save as PNG to avoid JPEG compression differences
        out_name = f"{i:05d}_{src_path.stem}.png"

        save_image(
            hazy_01,
            trainA / out_name
        )

        save_image(
            clear_01,
            trainB / out_name
        )

        if (i + 1) % 100 == 0:
            print(
                f"[{i + 1}/{len(dataset)}] generated"
            )

    print()
    print("Done.")
    print("SSID hazy images:", trainA)
    print("Clear images:", trainB)


if __name__ == "__main__":
    main()