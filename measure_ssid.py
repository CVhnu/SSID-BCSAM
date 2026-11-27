import os
import sys
import time
import argparse

import torch
import torch.nn as nn
from torch.backends import cudnn
from thop import profile, clever_format

# measure_ssid.py should be placed in SSID/Code/
code_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, code_root)

from gcl.utils.gan_utils import get_config
from gcl.models.gan import AdaINGen


class SSIDInferenceNet(nn.Module):
    """Inference-only SSID: encode -> decode -> CoordAtt -> refine."""

    def __init__(self, gen):
        super().__init__()
        self.gen = gen

    def forward(self, hazy):
        encoded = self.gen.encode(hazy)
        coarse = self.gen.decode(encoded)
        fusion = torch.cat((hazy, coarse), dim=1)
        attended = self.gen.coordattention(fusion)
        return self.gen.refine(attended)


def set_bn_like_test_py(model):
    for module in model.modules():
        for child in module.children():
            if type(child) == nn.BatchNorm2d:
                child.track_running_stats = False


def normalize_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "gen" in checkpoint:
        state_dict = checkpoint["gen"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise TypeError("Unsupported checkpoint format: {}".format(type(state_dict)))

    clean_state = {}
    for key, value in state_dict.items():
        if not torch.is_tensor(value):
            continue
        if key.startswith("module."):
            key = key[7:]
        if key.startswith("gen."):
            key = key[4:]
        clean_state[key] = value
    return clean_state


def load_model(config_path, weight_path, device):
    if not os.path.isfile(config_path):
        raise FileNotFoundError("Config not found: {}".format(config_path))
    if not os.path.isfile(weight_path):
        raise FileNotFoundError("Checkpoint not found: {}".format(weight_path))

    config = get_config(config_path)

    print("Building model: SSID")
    print("Config:", config_path)
    print("Checkpoint:", weight_path)

    gen = AdaINGen(
        config["input_dim"],
        config["gen"],
        fp16=False,
    )

    checkpoint = torch.load(weight_path, map_location="cpu")
    print("Checkpoint type:", type(checkpoint))
    if isinstance(checkpoint, dict):
        print("Checkpoint keys:", list(checkpoint.keys()))

    state_dict = normalize_state_dict(checkpoint)
    result = gen.load_state_dict(state_dict, strict=False)

    print()
    print("[Checkpoint verification]")
    print("Missing keys:", len(result.missing_keys))
    print("Unexpected keys:", len(result.unexpected_keys))

    if result.missing_keys:
        print("First missing keys:", result.missing_keys[:10])
    if result.unexpected_keys:
        print("First unexpected keys:", result.unexpected_keys[:10])

    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError("Checkpoint does not exactly match the SSID generator.")

    print("Checkpoint loaded successfully.")

    model = SSIDInferenceNet(gen)
    set_bn_like_test_py(model)
    model = model.to(device)
    model.eval()
    return model


def measure(model, device, height, width, batch_size, warmup, repeat):
    dummy = torch.randn(batch_size, 3, height, width, device=device)

    print()
    print("=" * 72)
    print("Model: SSID")
    print("Input size: {} x 3 x {} x {}".format(batch_size, height, width))
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))

    params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print()
    print("[Parameters]")
    print("Params: {:.6f} M".format(params / 1e6))
    print("Trainable Params: {:.6f} M".format(trainable_params / 1e6))
    print("Exact Params:", params)

    with torch.inference_mode():
        thop_macs, thop_params = profile(model, inputs=(dummy,), verbose=False)

    macs_fmt, params_fmt = clever_format([thop_macs, thop_params], "%.3f")
    adjusted_macs = thop_macs

    print()
    print("[THOP Complexity]")
    print("THOP MACs:", macs_fmt)
    print("THOP Params:", params_fmt)
    print("FLOPs ~= 2 x MACs: {:.3f} G".format(2.0 * thop_macs / 1e9))

    print()
    print("[Complexity correction]")
    print("Additional attention matmul MACs: 0.000 G")
    print("Adjusted MACs ~= {:.3f} G".format(adjusted_macs / 1e9))
    print("Adjusted FLOPs ~= {:.3f} G".format(2.0 * adjusted_macs / 1e9))

    print()
    print("[Runtime] warmup={} repeat={}".format(warmup, repeat))

    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(dummy)

    if device.type == "cuda":
        torch.cuda.synchronize()

    times_ms = []

    with torch.inference_mode():
        for _ in range(repeat):
            if device.type == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                _ = model(dummy)
                end_event.record()
                torch.cuda.synchronize()
                elapsed_ms = start_event.elapsed_time(end_event)
            else:
                start_time = time.perf_counter()
                _ = model(dummy)
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            times_ms.append(elapsed_ms)

    avg_batch_ms = sum(times_ms) / len(times_ms)
    avg_image_ms = avg_batch_ms / batch_size
    runtime_s = avg_image_ms / 1000.0
    fps = 1000.0 * batch_size / avg_batch_ms

    print()
    print("Average inference time: {:.3f} ms / image".format(avg_image_ms))
    print("Runtime: {:.6f} s / image".format(runtime_s))
    print("FPS: {:.2f}".format(fps))

    print()
    print("-" * 72)
    print("Summary")
    print("Params(M)         : {:.6f}".format(params / 1e6))
    print("Exact Params      : {}".format(params))
    print("THOP MACs(G)      : {:.3f}".format(thop_macs / 1e9))
    print("Attention MACs(G) : 0.000")
    print("Adjusted MACs(G)  : {:.3f}".format(adjusted_macs / 1e9))
    print("Adjusted FLOPs(G) : {:.3f}".format(2.0 * adjusted_macs / 1e9))
    print("Time(ms)          : {:.3f}".format(avg_image_ms))
    print("Runtime(s)        : {:.6f}".format(runtime_s))
    print("FPS               : {:.2f}".format(fps))
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./configs/latest.yaml")
    parser.add_argument("--weight", type=str, default="./pretrained/SSID.pt")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeat", type=int, default=200)
    args = parser.parse_args()

    cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(
        config_path=args.config,
        weight_path=args.weight,
        device=device,
    )

    measure(
        model=model,
        device=device,
        height=args.height,
        width=args.width,
        batch_size=args.batch_size,
        warmup=args.warmup,
        repeat=args.repeat,
    )


if __name__ == "__main__":
    main()
