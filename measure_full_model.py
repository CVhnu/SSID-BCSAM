import os
import sys
import time
import argparse

import torch
import torch.nn as nn
from torch.backends import cudnn
from thop import profile, clever_format


# ---------------------------------------------------------
# Make sure imports are resolved from SSID/Code
# ---------------------------------------------------------
code_root = os.path.dirname(os.path.abspath(__file__))
model_root = os.path.join(code_root, "models")

sys.path.insert(0, code_root)
sys.path.insert(0, model_root)

from gcl.utils.gan_utils import get_config
from gcl.models.gan import AdaINGen
from model_cab_csam_l1 import CSAMColorCalibrationHead


# ---------------------------------------------------------
# Full inference network
# SSID backbone + CAB/Refine + B-CSAM
# ---------------------------------------------------------
class FullModelInferenceNet(nn.Module):
    """
    Full model inference path:

        hazy
        -> encoder
        -> decoder
        -> coarse RGB
        -> concat(hazy, coarse)
        -> Coordinate Attention
        -> Refine
        -> base dehazed RGB
        -> B-CSAM
        -> final dehazed RGB

    Discriminator, VGG loss and optimizers are NOT included because
    they are training-only components.
    """

    def __init__(self, gen):
        super().__init__()
        self.gen = gen

    def forward(self, hazy):
        encoded = self.gen.encode(hazy)

        coarse = self.gen.decode(encoded)

        fusion = torch.cat((hazy, coarse), dim=1)

        attended = self.gen.coordattention(fusion)

        base_dehazed = self.gen.refine(attended)

        final_dehazed, _ = self.gen.csam_color_head(base_dehazed)

        return final_dehazed


def set_bn_like_test_py(model):
    """
    Keep the same BatchNorm handling as the previous SSID
    complexity measurement script.
    """
    for module in model.modules():
        for child in module.children():
            if type(child) == nn.BatchNorm2d:
                child.track_running_stats = False


# ---------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------
def normalize_state_dict(state_dict):
    """
    Support:
      1. plain generator state_dict
      2. {"gen": state_dict}
      3. {"state_dict": state_dict}
      4. DataParallel "module." prefix
      5. possible "gen." prefix
    """
    if isinstance(state_dict, dict) and "gen" in state_dict:
        state_dict = state_dict["gen"]
    elif isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    if not isinstance(state_dict, dict):
        raise TypeError(
            "Unsupported checkpoint type: {}".format(type(state_dict))
        )

    clean_state = {}

    for key, value in state_dict.items():
        if not torch.is_tensor(value):
            continue

        new_key = key

        if new_key.startswith("module."):
            new_key = new_key[len("module."):]

        if new_key.startswith("gen."):
            new_key = new_key[len("gen."):]

        clean_state[new_key] = value

    return clean_state


def infer_csam_hidden_channels(state_dict, default=24):
    key = "csam_color_head.feature_in.weight"

    if key in state_dict:
        return int(state_dict[key].shape[0])

    return int(default)


# ---------------------------------------------------------
# Load Full Model
# ---------------------------------------------------------
def load_full_model(
    config_path,
    weight_path,
    device,
    csam_hidden_channels=24,
    csam_gamma_max=0.08,
    csam_gamma_init=0.005,
):
    config = get_config(config_path)

    # Load checkpoint first.
    checkpoint = torch.load(weight_path, map_location="cpu")
    state_dict = normalize_state_dict(checkpoint)

    # Full model checkpoint should contain B-CSAM parameters.
    has_csam = any(
        key.startswith("csam_color_head.")
        for key in state_dict.keys()
    )

    if not has_csam:
        raise RuntimeError(
            "This checkpoint does not contain csam_color_head weights. "
            "It does not appear to be the Full Model checkpoint."
        )

    # Automatically infer hidden width from checkpoint when possible.
    inferred_hidden = infer_csam_hidden_channels(
        state_dict,
        default=csam_hidden_channels,
    )

    print("Checkpoint:", weight_path)
    print("Detected B-CSAM hidden channels:", inferred_hidden)

    # Original SSID generator/backbone.
    gen = AdaINGen(
        config["input_dim"],
        config["gen"],
        fp16=False,
    )

    # Attach the Full Model B-CSAM.
    gen.csam_color_head = CSAMColorCalibrationHead(
        hidden_channels=inferred_hidden,
        gamma_max=float(csam_gamma_max),
        gamma_init=float(csam_gamma_init),
    )

    # For the final model, require exact checkpoint matching.
    gen.load_state_dict(state_dict, strict=True)

    net = FullModelInferenceNet(gen)

    set_bn_like_test_py(net)

    net = net.to(device)
    net.eval()

    return net


# ---------------------------------------------------------
# Complexity / speed measurement
# ---------------------------------------------------------
def measure(
    net,
    device,
    height,
    width,
    batch_size,
    warmup,
    repeat,
):
    dummy = torch.randn(
        batch_size,
        3,
        height,
        width,
        device=device,
    )

    print()
    print("=" * 72)
    print("Model: Full Model (SSID + B-CSAM)")
    print(
        "Input size: {} x 3 x {} x {}".format(
            batch_size,
            height,
            width,
        )
    )
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))

    # -----------------------------------------------------
    # Parameters
    # -----------------------------------------------------
    params = sum(p.numel() for p in net.parameters())

    trainable_params = sum(
        p.numel()
        for p in net.parameters()
        if p.requires_grad
    )

    print()
    print("[Parameters]")
    print("Params: {:.3f} M".format(params / 1e6))
    print(
        "Trainable Params: {:.3f} M".format(
            trainable_params / 1e6
        )
    )

    # -----------------------------------------------------
    # THOP MACs
    # -----------------------------------------------------
    with torch.inference_mode():
        macs, thop_params = profile(
            net,
            inputs=(dummy,),
            verbose=False,
        )

    macs_fmt, params_fmt = clever_format(
        [macs, thop_params],
        "%.3f",
    )

    print()
    print("[THOP Complexity]")
    print("THOP MACs:", macs_fmt)
    print("THOP Params:", params_fmt)

    print(
        "FLOPs ~= 2 x MACs: {:.3f} G".format(
            2.0 * macs / 1e9
        )
    )

    # -----------------------------------------------------
    # B-CSAM matmul correction
    #
    # THOP counts Conv2d etc., but torch.matmul inside B-CSAM
    # normally is not included.
    #
    # attention:
    # Q [B,C,N] x K^T [B,N,C]
    #       -> B*C*C*N MACs
    #
    # global context:
    # A [B,C,C] x V [B,C,N]
    #       -> B*C*C*N MACs
    # -----------------------------------------------------
    csam = net.gen.csam_color_head
    hidden = int(csam.hidden_channels)

    pixels = int(height * width)

    csam_matmul_macs = (
        2
        * batch_size
        * hidden
        * hidden
        * pixels
    )

    adjusted_macs = macs + csam_matmul_macs

    print()
    print("[B-CSAM correction]")
    print(
        "B-CSAM matmul MACs not normally counted by THOP: "
        "{:.3f} G".format(
            csam_matmul_macs / 1e9
        )
    )

    print(
        "Adjusted MACs ~= {:.3f} G".format(
            adjusted_macs / 1e9
        )
    )

    print(
        "Adjusted FLOPs ~= {:.3f} G".format(
            2.0 * adjusted_macs / 1e9
        )
    )

    # -----------------------------------------------------
    # Warm-up
    # -----------------------------------------------------
    print()
    print(
        "[Runtime] warmup={} repeat={}".format(
            warmup,
            repeat,
        )
    )

    with torch.inference_mode():
        for _ in range(warmup):
            _ = net(dummy)

    if device.type == "cuda":
        torch.cuda.synchronize()

    times_ms = []

    # -----------------------------------------------------
    # Runtime
    # -----------------------------------------------------
    with torch.inference_mode():
        for _ in range(repeat):

            if device.type == "cuda":
                start_event = torch.cuda.Event(
                    enable_timing=True
                )
                end_event = torch.cuda.Event(
                    enable_timing=True
                )

                start_event.record()

                _ = net(dummy)

                end_event.record()

                torch.cuda.synchronize()

                elapsed_ms = start_event.elapsed_time(
                    end_event
                )

            else:
                start_time = time.perf_counter()

                _ = net(dummy)

                elapsed_ms = (
                    time.perf_counter() - start_time
                ) * 1000.0

            times_ms.append(elapsed_ms)

    avg_batch_ms = sum(times_ms) / len(times_ms)

    avg_image_ms = avg_batch_ms / batch_size

    runtime_s = avg_image_ms / 1000.0

    fps = (
        1000.0 * batch_size / avg_batch_ms
    )

    print()
    print(
        "Average inference time: {:.3f} ms / image".format(
            avg_image_ms
        )
    )

    print(
        "Runtime: {:.6f} s / image".format(
            runtime_s
        )
    )

    print(
        "FPS: {:.2f}".format(
            fps
        )
    )

    print()
    print("-" * 72)

    print("Summary")
    print(
        "Params(M)       : {:.3f}".format(
            params / 1e6
        )
    )

    print(
        "THOP MACs(G)    : {:.3f}".format(
            macs / 1e9
        )
    )

    print(
        "FLOPs=2xMACs(G) : {:.3f}".format(
            2.0 * macs / 1e9
        )
    )

    print(
        "Adjusted MACs(G): {:.3f}".format(
            adjusted_macs / 1e9
        )
    )

    print(
        "Time(ms)        : {:.3f}".format(
            avg_image_ms
        )
    )

    print(
        "FPS             : {:.2f}".format(
            fps
        )
    )

    print("=" * 72)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default="./configs/latest.yaml",
    )

    parser.add_argument(
        "--weight",
        type=str,
        required=True,
        help="Full Model generator checkpoint, e.g. gen_best_val_psnr.pt",
    )

    # Keep exactly the same default input size as measure_ssid.py
    parser.add_argument(
        "--height",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--width",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--repeat",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--csam_hidden_channels",
        type=int,
        default=24,
    )

    parser.add_argument(
        "--csam_gamma_max",
        type=float,
        default=0.08,
    )

    parser.add_argument(
        "--csam_gamma_init",
        type=float,
        default=0.005,
    )

    args = parser.parse_args()

    cudnn.benchmark = True

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    net = load_full_model(
        config_path=args.config,
        weight_path=args.weight,
        device=device,
        csam_hidden_channels=args.csam_hidden_channels,
        csam_gamma_max=args.csam_gamma_max,
        csam_gamma_init=args.csam_gamma_init,
    )

    measure(
        net=net,
        device=device,
        height=args.height,
        width=args.width,
        batch_size=args.batch_size,
        warmup=args.warmup,
        repeat=args.repeat,
    )


if __name__ == "__main__":
    main()