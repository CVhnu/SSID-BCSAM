import os.path
import math
import random

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image

from data.base_dataset import BaseDataset, get_transform
from data.image_folder import make_dataset


SUPPORTED_TINT_MODES = ["neutral", "warm", "yellow", "pink", "red", "dust_red", "cool", "blue"]


def _to_bool(v):
    """Safely convert common scalar/string values to bool."""
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    if isinstance(v, (int, float)):
        return bool(v)
    return str(v).strip().lower() in ["1", "true", "yes", "y", "on"]


def _get_tint_vector_by_name(tint_mode, device="cpu"):
    """Return the RGB tint vector for a given tint mode name."""
    tint_mode = str(tint_mode).lower()
    tint_dict = {
        "neutral":  (0.00, 0.00, 0.00),
        # Signed color directions. Positive values lift a channel, negative
        # values suppress a channel. This avoids the old problem where red haze
        # only made A(x) brighter and was visually washed out by white airlight.
        "warm":     (0.78, 0.12, -0.24),
        "yellow":   (0.78, 0.42, -0.18),
        "pink":     (0.78, -0.04, 0.14),
        # Keep red and dust_red visibly warm/red, but make them less pure and
        # less aggressive than V21 so the final haze looks more realistic.
        "red":      (0.86, -0.22, -0.14),
        "dust_red": (0.80,  0.02, -0.18),
        "cool":     (-0.22, 0.06, 0.72),
        "blue":     (-0.28, -0.03, 0.92),
    }
    if tint_mode not in tint_dict:
        raise ValueError(f"Unsupported tint_mode: {tint_mode}. Supported: {SUPPORTED_TINT_MODES}")
    vec = tint_dict[tint_mode]
    return tint_mode, torch.tensor(vec, dtype=torch.float32, device=device).view(3, 1, 1)

def _weighted_mode_sample(weighted_modes):
    """Sample one mode name from [(name, prob), ...]."""
    r = random.random()
    acc = 0.0
    for name, prob in weighted_modes:
        acc += prob
        if r <= acc:
            return name
    return weighted_modes[-1][0]


def _sample_related_tint_mode(base_mode, role="global"):
    """
    Sample a tint mode that stays in the same realistic color family.

    In real remote-sensing haze, global tint and local dense-haze tint are
    usually correlated. This function keeps that correlation instead of letting
    global/local tint become completely unrelated random colors.
    """
    base_mode = str(base_mode).lower()

    if role == "global":
        related = {
            "neutral":  [("neutral", 0.80), ("warm", 0.08), ("cool", 0.08), ("dust_red", 0.04)],
            "warm":     [("warm", 0.45), ("yellow", 0.20), ("pink", 0.15), ("dust_red", 0.20)],
            "yellow":   [("yellow", 0.55), ("warm", 0.25), ("dust_red", 0.20)],
            "pink":     [("pink", 0.45), ("warm", 0.25), ("red", 0.30)],
            "red":      [("red", 0.55), ("pink", 0.20), ("dust_red", 0.25)],
            "dust_red": [("dust_red", 0.55), ("warm", 0.25), ("red", 0.20)],
            "cool":     [("cool", 0.70), ("blue", 0.20), ("neutral", 0.10)],
            "blue":     [("blue", 0.72), ("cool", 0.28)],
        }
    else:
        related = {
            "neutral":  [("neutral", 0.60), ("warm", 0.15), ("cool", 0.15), ("dust_red", 0.10)],
            "warm":     [("warm", 0.40), ("yellow", 0.20), ("pink", 0.15), ("dust_red", 0.25)],
            "yellow":   [("yellow", 0.45), ("warm", 0.25), ("dust_red", 0.30)],
            "pink":     [("pink", 0.40), ("warm", 0.20), ("red", 0.40)],
            "red":      [("red", 0.48), ("pink", 0.17), ("dust_red", 0.35)],
            "dust_red": [("dust_red", 0.48), ("warm", 0.17), ("red", 0.35)],
            "cool":     [("cool", 0.52), ("blue", 0.33), ("neutral", 0.15)],
            "blue":     [("blue", 0.62), ("cool", 0.38)],
        }

    if base_mode not in related:
        base_mode = "neutral"
    return _weighted_mode_sample(related[base_mode])


def _normalize_to_zero_one(x):
    """Normalize a tensor to [0, 1]."""
    x_min = x.amin()
    x_max = x.amax()
    return (x - x_min) / (x_max - x_min + 1e-6)


def _normalize_to_minus_one_one(x):
    """Normalize a tensor to [-1, 1]."""
    return _normalize_to_zero_one(x) * 2.0 - 1.0


def _safe_odd_kernel(height, width, desired):
    """Return an odd smoothing kernel that is safe for reflect padding."""
    max_kernel = max(3, min(height, width) // 2 - 1)
    kernel = min(int(desired), max_kernel)
    if kernel % 2 == 0:
        kernel -= 1
    return max(3, kernel)


def _smooth_2d(x, kernel_size):
    """
    Smooth a 2D tensor with average pooling.

    This is used to make synthetic haze/airlight fields spatially smooth and
    avoid spot-like artifacts.
    """
    height, width = x.shape
    kernel_size = _safe_odd_kernel(height, width, kernel_size)
    pad = kernel_size // 2

    x4 = x.unsqueeze(0).unsqueeze(0)
    x4 = F.pad(x4, (pad, pad, pad, pad), mode="reflect")
    x4 = F.avg_pool2d(x4, kernel_size=kernel_size, stride=1)
    return x4.squeeze(0).squeeze(0)



def _blur_chw(img, kernel_size):
    """
    Lightly blur a CHW image tensor. This is used to simulate the weak
    high-frequency attenuation caused by haze, especially in thick mode.
    """
    _, height, width = img.shape
    kernel_size = _safe_odd_kernel(height, width, kernel_size)
    pad = kernel_size // 2

    img4 = img.unsqueeze(0)
    img4 = F.pad(img4, (pad, pad, pad, pad), mode="reflect")
    img4 = F.avg_pool2d(img4, kernel_size=kernel_size, stride=1)
    return img4.squeeze(0)


def _attenuate_hazy_details(hazy_01, haze_level):
    """
    Apply level-dependent detail attenuation after haze synthesis.

    Dense real haze reduces local contrast and high-frequency details. The blur
    is still moderate because remote-sensing structures should not be erased.
    """
    _, height, width = hazy_01.shape

    if haze_level == "thin":
        strength = random.uniform(0.01, 0.035)
        kernel = max(3, min(height, width) // 96)
    elif haze_level == "medium":
        strength = random.uniform(0.05, 0.10)
        kernel = max(3, min(height, width) // 80)
    else:
        # Thick haze should noticeably attenuate local detail so that the final
        # result looks closer to real dense haze, but still preserve major
        # remote-sensing structures.
        strength = random.uniform(0.08, 0.16)
        kernel = max(5, min(height, width) // 72)

    if strength <= 1e-6:
        return hazy_01

    blurred = _blur_chw(hazy_01, kernel)
    return ((1.0 - strength) * hazy_01 + strength * blurred).clamp(0.0, 1.0)


def _apply_haze_aware_graydark_postprocess(hazy_01, transmission, desat_scale=0.0, darken_scale=0.0, gamma=1.0):
    """
    Apply a light haze-aware gray/dark post-process.

    This is designed for real remote-sensing haze that looks grayer, darker,
    lower in saturation, and less like bright white airlight. The effect is
    spatially modulated by haze strength (1 - t).
    """
    haze_weight = torch.clamp(1.0 - transmission, 0.0, 1.0).unsqueeze(0)
    out = hazy_01

    desat_scale = float(0.0 if desat_scale is None else desat_scale)
    darken_scale = float(0.0 if darken_scale is None else darken_scale)
    gamma = float(1.0 if gamma is None else gamma)

    if desat_scale > 1e-6:
        gray = out.mean(dim=0, keepdim=True)
        desat_weight = torch.clamp(desat_scale * haze_weight, 0.0, 0.60)
        out = out * (1.0 - desat_weight) + gray * desat_weight

    if darken_scale > 1e-6:
        darken_weight = torch.clamp(darken_scale * haze_weight, 0.0, 0.45)
        out = out * (1.0 - darken_weight)

    if abs(gamma - 1.0) > 1e-6:
        gamma = max(0.50, min(2.50, gamma))
        out = out.clamp(0.0, 1.0) ** gamma

    return out.clamp(0.0, 1.0)


def _apply_luminance_protection(transmission, clear_01, haze_level):
    """
    Scene-aware protection for very bright and very dark remote-sensing regions.

    Bright roofs/roads and dark water/shadows are easily over-whitened by haze.
    A small increase in transmission preserves more structure in these regions
    without changing the main haze distribution.
    """
    luminance = clear_01.mean(dim=0)

    bright_mask = torch.clamp((luminance - 0.75) / 0.20, 0.0, 1.0)
    dark_mask = torch.clamp((0.22 - luminance) / 0.22, 0.0, 1.0)

    if haze_level == "thin":
        bright_strength, dark_strength = 0.005, 0.005
        t_min, t_max = 0.16, 0.92
    elif haze_level == "medium":
        bright_strength, dark_strength = 0.008, 0.006
        t_min, t_max = 0.08, 0.86
    else:
        bright_strength, dark_strength = 0.010, 0.008
        t_min, t_max = 0.035, 0.78

    protected_t = transmission + bright_strength * bright_mask + dark_strength * dark_mask
    return protected_t.clamp(t_min, t_max)


def _make_low_frequency_field(height, width, low_size=None, device="cpu"):
    """
    Generate a very smooth low-frequency random field in [0, 1].

    It is intentionally coarse and smoothed again after interpolation. This
    prevents the generated haze from looking like random spots.
    """
    if low_size is None:
        low_size = max(4, min(height, width) // random.choice([64, 80, 96]))

    low_h = max(4, min(height, low_size))
    low_w = max(4, min(width, low_size))

    field = torch.rand(1, 1, low_h, low_w, device=device)
    field = F.interpolate(field, size=(height, width), mode="bicubic", align_corners=False)
    field = field.squeeze(0).squeeze(0)

    smooth_kernel = max(15, min(height, width) // 16)
    field = _smooth_2d(field, smooth_kernel)
    field = _normalize_to_zero_one(field)
    return field


def _make_blob_density_field(height, width, device="cpu"):
    """
    Generate a smooth blob-like haze-density field in [0, 1].

    This simulates large local haze/thin-cloud clusters in remote sensing
    images. Blobs are large and few, so they do not produce speckle artifacts.
    """
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, height, device=device),
        torch.linspace(0.0, 1.0, width, device=device),
        indexing="ij",
    )

    blob = torch.zeros(height, width, device=device)
    num_blobs = random.randint(1, 2)

    for _ in range(num_blobs):
        cx = random.uniform(-0.15, 1.15)
        cy = random.uniform(-0.15, 1.15)
        sx = random.uniform(0.35, 0.85)
        sy = random.uniform(0.35, 0.85)
        amp = random.uniform(0.4, 0.9)

        blob = blob + amp * torch.exp(
            -((xx - cx) ** 2 / (2.0 * sx ** 2) + (yy - cy) ** 2 / (2.0 * sy ** 2))
        )

    smooth_kernel = max(21, min(height, width) // 12)
    blob = _smooth_2d(blob, smooth_kernel)
    blob = _normalize_to_zero_one(blob)
    return blob


def _make_directional_gradient(height, width, device="cpu"):
    """
    Generate a weak directional field in [-1, 1] for airlight variation only.
    """
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, height, device=device),
        torch.linspace(-1.0, 1.0, width, device=device),
        indexing="ij",
    )
    theta = random.uniform(0.0, 2.0 * math.pi)
    grad = math.cos(theta) * xx + math.sin(theta) * yy
    grad = grad / (grad.abs().max() + 1e-6)
    return grad


def _make_rgb_low_frequency_color_field(height, width, device="cpu"):
    """
    Generate very weak channel-wise low-frequency color variation.
    """
    fields = []
    for _ in range(3):
        fields.append(_normalize_to_minus_one_one(_make_low_frequency_field(height, width, device=device)))
    return torch.stack(fields, dim=0)


def _make_ssid_base_density_map(height, width, device="cpu", force_direction_id=None):
    """
    Generate the SSID-style 8+1 haze distribution pattern as a pseudo density map.

    This preserves SSID's design:
      1-4: vertical/horizontal directional patterns
      5-8: diagonal directional patterns
      9: homogeneous pattern

    Different from the original SSID code, the output here is interpreted as a
    pseudo haze-density prior D_ssid(x), where a larger value means heavier haze.
    """
    k = random.uniform(2.0, 6.0)
    kk = random.uniform(2.0, 6.0)
    m = random.uniform(0.2, 1.0)
    b = 0.0
    if force_direction_id is not None:
        direction_id = int(max(1, min(9, force_direction_id)))
    else:
        direction_id = random.randint(1, 9)

    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, height, device=device),
        torch.linspace(0.0, 1.0, width, device=device),
        indexing="ij",
    )

    if direction_id == 1:
        coord = yy
        scale = k
    elif direction_id == 2:
        coord = xx
        scale = k
    elif direction_id == 3:
        coord = 1.0 - xx
        scale = k
    elif direction_id == 4:
        coord = 1.0 - yy
        scale = k
    elif direction_id == 5:
        coord = (xx + yy) / 2.0
        scale = kk
    elif direction_id == 6:
        coord = (2.0 - xx - yy) / 2.0
        scale = kk
    elif direction_id == 7:
        coord = (xx + 1.0 - yy) / 2.0
        scale = kk
    elif direction_id == 8:
        coord = (1.0 - xx + yy) / 2.0
        scale = kk
    else:
        density = torch.ones(height, width, device=device) * random.uniform(0.35, 0.75)
        return density.clamp(0.0, 1.0), direction_id

    t_ssid = 1.0 / (1.0 + torch.exp(-scale * (coord - m))) + b
    t_ssid = _normalize_to_zero_one(t_ssid)
    density = 1.0 - t_ssid
    density = density.clamp(0.0, 1.0)
    return density, direction_id


def _make_transmission_map(height, width, device="cpu", force_haze_level=None,
                           force_direction_id=None, force_beta=None):
    """
    Generate a transmission map by preserving SSID's 8+1 haze types.

    Pipeline:
      1) Generate SSID 8+1 pseudo density map D_ssid(x).
      2) Add mild remote-sensing-specific density perturbations: large local
         blobs and low-frequency variation.
      3) Convert density to transmission using t(x)=exp(-beta*D(x)).

    This makes t(x) the main factor controlling haze distribution, while A(x)
    only controls airlight color and weak illumination variation. Compared with
    earlier versions, this version re-calibrates the three haze levels so that
    thin/medium/thick all become visibly denser, especially thick haze.
    """
    d_ssid, direction_id = _make_ssid_base_density_map(height, width, device=device, force_direction_id=force_direction_id)

    d_blob = _make_blob_density_field(height, width, device=device)
    d_low = _make_low_frequency_field(height, width, device=device)

    if direction_id == 9:
        # Homogeneous haze remains close to homogeneous, with only very weak
        # remote-sensing variation.
        density_prior = 0.90 * d_ssid + 0.05 * d_blob + 0.05 * d_low
        density_prior = density_prior.clamp(0.0, 1.0)
    else:
        # Randomized fusion reduces the rigid-template feeling. Compared with
        # v9, blob and low-frequency terms are strengthened so that local
        # non-uniform haze is more visible in the final hazy image.
        w_ssid = random.uniform(0.35, 0.60)
        w_blob = random.uniform(0.25, min(0.45, 0.95 - w_ssid))
        w_low = 1.0 - w_ssid - w_blob

        density_prior = w_ssid * d_ssid + w_blob * d_blob + w_low * d_low
        density_prior = _normalize_to_zero_one(density_prior)

        # Nonlinear density shaping makes haze transitions less linear.
        # gamma<1 spreads haze; gamma>1 concentrates dense haze regions.
        gamma_d = random.uniform(0.75, 1.40)
        density_prior = torch.clamp(density_prior, 0.0, 1.0) ** gamma_d
        density_prior = _normalize_to_zero_one(density_prior)

    # Keep a broad but not extreme density range.
    density_prior = 0.05 + 0.90 * density_prior

    if force_haze_level in ["thin", "medium", "thick"]:
        haze_level = force_haze_level
    else:
        haze_level = random.choice(["thin", "medium", "thick"])

    if force_beta is not None:
        beta = float(force_beta)
    else:
        if haze_level == "thin":
            beta = random.uniform(0.35, 0.70)
        elif haze_level == "medium":
            beta = random.uniform(0.85, 1.35)
        else:
            # Thick haze is calibrated toward real dense remote-sensing haze.
            beta = random.uniform(1.90, 2.80)

    transmission = torch.exp(-beta * density_prior)

    # Use a level-dependent transmission range. Lower t_min in medium/thick
    # modes makes dense haze regions visibly stronger.
    if haze_level == "thin":
        transmission = transmission.clamp(0.16, 0.92)
    elif haze_level == "medium":
        transmission = transmission.clamp(0.08, 0.86)
    else:
        transmission = transmission.clamp(0.035, 0.78)

    return transmission, direction_id, haze_level, density_prior, beta



def _sample_haze_tint_vector(device="cpu", force_tint_mode=None):
    """
    Sample an RGB tint direction for colored haze.

    If force_tint_mode is given, directly return that tint vector.
    Otherwise randomly sample one tint mode.
    """
    modes = [
        ("neutral",  0.22),
        ("warm",     0.16),
        ("yellow",   0.14),
        ("pink",     0.08),
        ("red",      0.10),
        ("dust_red", 0.12),
        ("cool",     0.09),
        ("blue",     0.09),
    ]

    if force_tint_mode is not None:
        return _get_tint_vector_by_name(force_tint_mode, device=device)

    r = random.random()
    acc = 0.0
    for name, prob in modes:
        acc += prob
        if r <= acc:
            return _get_tint_vector_by_name(name, device=device)

    return _get_tint_vector_by_name("neutral", device=device)


def _make_spatial_airlight_map(
    transmission,
    density_prior=None,
    haze_level=None,
    return_debug=False,
    force_tint_mode=None,
    force_global_tint_mode=None,
    force_local_tint_mode=None,
    global_tint_scale=None,
    local_tint_scale=None,
    force_base_airlight_min=None,
    force_base_airlight_max=None,
):
    """
    Generate a spatially varying airlight map A(x).

    Design principle:
      - haze distribution is still mainly controlled by transmission t(x);
      - tint_mode controls the overall haze color family;
      - global_tint_mode controls the basic whole-image color cast;
      - local_tint_mode controls the deeper color in denser haze regions.

    Real haze usually keeps these colors correlated, so when the user does not
    explicitly specify them, the generator performs *correlated random sampling*
    instead of fully independent random sampling.
    """
    height, width = transmission.shape
    device = transmission.device

    if force_base_airlight_min is not None and force_base_airlight_max is not None:
        a_min = float(force_base_airlight_min)
        a_max = float(force_base_airlight_max)
        if a_min > a_max:
            a_min, a_max = a_max, a_min
        a_min = max(0.42, min(0.96, a_min))
        a_max = max(0.42, min(0.96, a_max))
        base_airlight = random.uniform(a_min, a_max)
    else:
        if haze_level == "thin":
            base_airlight = random.uniform(0.76, 0.84)
        elif haze_level == "medium":
            base_airlight = random.uniform(0.82, 0.90)
        else:
            base_airlight = random.uniform(0.86, 0.94)
    a0 = torch.ones(3, 1, 1, device=device) * base_airlight
    a0 = a0 + torch.empty(3, 1, 1, device=device).uniform_(-0.006, 0.006)

    low = _normalize_to_minus_one_one(_make_low_frequency_field(height, width, device=device))
    grad = _make_directional_gradient(height, width, device=device)

    alpha = random.uniform(0.004, 0.018)
    beta = random.uniform(0.000, 0.010)
    shared_delta = alpha * low + beta * grad

    if density_prior is None:
        density_prior = 1.0 - transmission
    density_centered = density_prior - density_prior.mean()
    gamma = random.uniform(0.000, 0.006)
    shared_delta = shared_delta + gamma * density_centered

    haze_density = 1.0 - transmission
    haze_mean = haze_density.mean().item()

    color_field = _make_rgb_low_frequency_color_field(height, width, device=device)
    color_strength = random.uniform(0.0, 0.0010)

    gray_airlight_map = (
        a0 + shared_delta.unsqueeze(0).repeat(3, 1, 1) + color_strength * color_field
    )

    # Step 1: decide the overall tint family.
    # If the user sets tint_mode, it becomes the shared family.
    # Otherwise, derive a sensible base family from explicit global/local modes,
    # or sample one randomly.
    if force_tint_mode is not None:
        base_tint_mode, _ = _get_tint_vector_by_name(force_tint_mode, device=device)
    elif force_global_tint_mode is not None:
        base_tint_mode, _ = _get_tint_vector_by_name(force_global_tint_mode, device=device)
    elif force_local_tint_mode is not None:
        base_tint_mode, _ = _get_tint_vector_by_name(force_local_tint_mode, device=device)
    else:
        base_tint_mode, _ = _sample_haze_tint_vector(device=device, force_tint_mode=None)

    # Step 2: decide global/local tint modes.
    # Priority:
    #   explicit global/local setting > forced overall tint > correlated random sampling.
    if force_global_tint_mode is not None:
        global_tint_mode, global_tint_vec = _get_tint_vector_by_name(force_global_tint_mode, device=device)
    elif force_tint_mode is not None:
        global_tint_mode, global_tint_vec = _get_tint_vector_by_name(base_tint_mode, device=device)
    else:
        global_mode_name = _sample_related_tint_mode(base_tint_mode, role="global")
        global_tint_mode, global_tint_vec = _get_tint_vector_by_name(global_mode_name, device=device)

    if force_local_tint_mode is not None:
        local_tint_mode, local_tint_vec = _get_tint_vector_by_name(force_local_tint_mode, device=device)
    elif force_tint_mode is not None:
        local_tint_mode, local_tint_vec = _get_tint_vector_by_name(base_tint_mode, device=device)
    else:
        local_mode_name = _sample_related_tint_mode(base_tint_mode, role="local")
        local_tint_mode, local_tint_vec = _get_tint_vector_by_name(local_mode_name, device=device)

    tint_gamma = random.uniform(0.90, 1.25)
    local_mask = torch.clamp(haze_density, 0.0, 1.0) ** tint_gamma
    local_mask = 0.70 * local_mask + 0.30 * _normalize_to_zero_one(density_prior)
    local_mask = local_mask.clamp(0.0, 1.0)

    if global_tint_mode == "neutral":
        global_tint_strength = 0.0
    else:
        if haze_mean < 0.30:
            global_tint_strength = random.uniform(0.012, 0.030)
        elif haze_mean < 0.50:
            global_tint_strength = random.uniform(0.020, 0.045)
        else:
            global_tint_strength = random.uniform(0.030, 0.060)

    if local_tint_mode == "neutral":
        local_tint_strength = 0.0
    else:
        if haze_mean < 0.30:
            local_tint_strength = random.uniform(0.030, 0.060)
        elif haze_mean < 0.50:
            local_tint_strength = random.uniform(0.055, 0.100)
        else:
            local_tint_strength = random.uniform(0.080, 0.140)

    # Keep red / dust-red visibly noticeable, but avoid the V21 issue where
    # the red color became too strong and concentrated mainly in dense haze.
    # The key idea here is: a slightly stronger *global* warm/red atmosphere,
    # together with a milder local enhancement.
    if global_tint_mode == "red":
        global_tint_strength *= 1.55
        if haze_level == "thick":
            global_tint_strength *= 1.06
    elif global_tint_mode == "dust_red":
        global_tint_strength *= 1.40
        if haze_level == "thick":
            global_tint_strength *= 1.04

    if local_tint_mode == "red":
        local_tint_strength *= 1.18
        if haze_level == "thick":
            local_tint_strength *= 1.04
    elif local_tint_mode == "dust_red":
        local_tint_strength *= 1.08
        if haze_level == "thick":
            local_tint_strength *= 1.03

    # Keep a small amount of strength randomness only when the corresponding
    # setting is not explicitly controlled by the user.
    if force_global_tint_mode is None and force_tint_mode is None and random.random() < 0.20:
        global_tint_strength *= 0.7
    if force_local_tint_mode is None and force_tint_mode is None and random.random() < 0.20:
        local_tint_strength *= 0.7

    if global_tint_scale is not None:
        global_tint_strength = global_tint_strength * float(global_tint_scale)
    if local_tint_scale is not None:
        local_tint_strength = local_tint_strength * float(local_tint_scale)

    # Balance global/local red-family tint so that the whole image gets a mild
    # atmospheric color cast, while dense haze regions are only moderately
    # stronger. This avoids the "only the thick fog turns red" problem.
    if global_tint_mode in ["red", "dust_red"] and local_tint_mode in ["red", "dust_red"]:
        local_tint_strength = min(local_tint_strength, global_tint_strength * 1.10)
    elif local_tint_mode in ["red", "dust_red"]:
        local_tint_strength = min(local_tint_strength, global_tint_strength * 1.25 + 0.015)

    global_tint_delta = global_tint_strength * global_tint_vec

    local_tint_mask = local_mask
    if local_tint_mode == "red":
        spread_mask = 0.60 * local_mask + 0.40 * (local_mask ** 0.86)
        local_tint_mask = (0.10 + 0.90 * spread_mask).clamp(0.0, 1.0)
    elif local_tint_mode == "dust_red":
        spread_mask = 0.68 * local_mask + 0.32 * (local_mask ** 0.90)
        local_tint_mask = (0.08 + 0.92 * spread_mask).clamp(0.0, 1.0)

    local_tint_delta = local_tint_strength * local_tint_vec * local_tint_mask.unsqueeze(0)

    airlight_map = gray_airlight_map + global_tint_delta + local_tint_delta
    airlight_map = airlight_map.clamp(0.42, 0.96)

    if return_debug:
        debug_dict = {
            "gray_airlight_map": gray_airlight_map.clamp(0.0, 1.0),
            "global_tint_delta": global_tint_delta.repeat(1, height, width),
            "local_tint_delta": local_tint_delta,
            "local_tint_mask": local_tint_mask,
            "tint_mode": base_tint_mode,
            "global_tint_mode": global_tint_mode,
            "local_tint_mode": local_tint_mode,
            "global_tint_strength": global_tint_strength,
            "local_tint_strength": local_tint_strength,
        }
        return airlight_map, haze_density, debug_dict

    return airlight_map, haze_density


def _apply_dense_haze_veil(hazy_01, airlight_map, haze_density, haze_level, density_prior=None):
    """
    Add a final weak-to-strong air-veil layer for more realistic dense haze.

    The standard atmospheric model already creates haze. This extra veil is a
    small level-dependent refinement: it further lowers contrast in dense haze
    regions, especially in thick mode, while preserving the existing spatial
    haze distribution.
    """
    if density_prior is None:
        veil_mask = torch.clamp(haze_density, 0.0, 1.0)
    else:
        veil_mask = 0.75 * torch.clamp(haze_density, 0.0, 1.0) + 0.25 * _normalize_to_zero_one(density_prior)
        veil_mask = veil_mask.clamp(0.0, 1.0)

    if haze_level == "thin":
        veil_strength = random.uniform(0.000, 0.020)
    elif haze_level == "medium":
        veil_strength = random.uniform(0.020, 0.060)
    else:
        veil_strength = random.uniform(0.070, 0.140)

    veil_weight = (veil_strength * veil_mask).unsqueeze(0).clamp(0.0, 0.22)
    return (hazy_01 * (1.0 - veil_weight) + airlight_map * veil_weight).clamp(0.0, 1.0)




class AlignedDataset(BaseDataset):
    def initialize(self, opt):
        self.opt = opt
        self.paths = sorted(make_dataset(os.path.join(opt.dataroot)))
        self.dataset_size = len(self.paths)

    def __getitem__(self, index):
        image_path = self.paths[index]
        clear = Image.open(image_path)

        size_w = clear.size[0] - clear.size[0] % 8
        size_h = clear.size[1] - clear.size[1] % 8
        new_size = [size_h, size_w]

        transform_clear = get_transform(new_size, self.opt)
        clear_norm = transform_clear(clear.convert("RGB"))

        if self.opt.isTrain:
            _, height, width = clear_norm.size()
            device = clear_norm.device

            transmission, direction_id, haze_level, density_prior, beta_value = _make_transmission_map(
                height,
                width,
                device=device,
                force_haze_level=getattr(self.opt, "force_haze_level", None),
                force_direction_id=getattr(self.opt, "force_direction_id", None),
                force_beta=getattr(self.opt, "force_beta", None),
            )
            clear_01 = (clear_norm + 1.0) / 2.0

            # Protect extremely bright/dark remote-sensing regions from being
            # over-whitened by synthetic haze, while still allowing denser haze
            # than before.
            transmission = _apply_luminance_protection(transmission, clear_01, haze_level)

            graydark_enable = _to_bool(getattr(self.opt, "graydark_enable", False))
            graydark_force_neutral = _to_bool(getattr(self.opt, "graydark_force_neutral", True))

            force_tint_mode = getattr(self.opt, "force_tint_mode", None)
            force_global_tint_mode = getattr(self.opt, "force_global_tint_mode", None)
            force_local_tint_mode = getattr(self.opt, "force_local_tint_mode", None)

            if graydark_enable and graydark_force_neutral:
                if force_tint_mode is None and force_global_tint_mode is None and force_local_tint_mode is None:
                    force_tint_mode = "neutral"
                    force_global_tint_mode = "neutral"
                    force_local_tint_mode = "neutral"

            force_base_airlight_min = getattr(self.opt, "force_base_airlight_min", None)
            force_base_airlight_max = getattr(self.opt, "force_base_airlight_max", None)
            if graydark_enable and (force_base_airlight_min is None or force_base_airlight_max is None):
                if haze_level == "thin":
                    force_base_airlight_min, force_base_airlight_max = 0.72, 0.80
                elif haze_level == "medium":
                    force_base_airlight_min, force_base_airlight_max = 0.76, 0.84
                else:
                    force_base_airlight_min, force_base_airlight_max = 0.80, 0.88

            airlight_map, haze_density, tint_debug = _make_spatial_airlight_map(
                transmission,
                density_prior=density_prior,
                haze_level=haze_level,
                return_debug=True,
                force_tint_mode=force_tint_mode,
                force_global_tint_mode=force_global_tint_mode,
                force_local_tint_mode=force_local_tint_mode,
                global_tint_scale=getattr(self.opt, "global_tint_scale", None),
                local_tint_scale=getattr(self.opt, "local_tint_scale", None),
                force_base_airlight_min=force_base_airlight_min,
                force_base_airlight_max=force_base_airlight_max,
            )

            hazy_01 = clear_01 * transmission.unsqueeze(0) + airlight_map * (1.0 - transmission.unsqueeze(0))
            hazy_01 = hazy_01.clamp(0.0, 1.0)

            if not _to_bool(getattr(self.opt, "disable_dense_veil", False)):
                # A final level-dependent air veil makes medium/thick haze closer to
                # real remote-sensing dense haze without changing the haze layout.
                hazy_01 = _apply_dense_haze_veil(
                    hazy_01, airlight_map, haze_density, haze_level, density_prior=density_prior
                )

            # Final balanced version: no extra post-color veil is used. The
            # haze color is controlled directly by A(x), which keeps the
            # synthesis closer to the physical haze model while producing a
            # more natural red/dust-red appearance.

            if graydark_enable:
                default_desat = {"thin": 0.08, "medium": 0.12, "thick": 0.16}[haze_level]
                default_darken = {"thin": 0.03, "medium": 0.05, "thick": 0.08}[haze_level]
                default_gamma = {"thin": 1.02, "medium": 1.05, "thick": 1.08}[haze_level]
                graydark_desat_scale = getattr(self.opt, "graydark_desat_scale", default_desat)
                graydark_darken_scale = getattr(self.opt, "graydark_darken_scale", default_darken)
                graydark_gamma = getattr(self.opt, "graydark_gamma", default_gamma)
                hazy_01 = _apply_haze_aware_graydark_postprocess(
                    hazy_01,
                    transmission,
                    desat_scale=graydark_desat_scale,
                    darken_scale=graydark_darken_scale,
                    gamma=graydark_gamma,
                )

            if not _to_bool(getattr(self.opt, "disable_detail_attenuation", False)):
                # Real haze slightly attenuates local contrast and high-frequency
                # details. The effect is level-dependent.
                hazy_01 = _attenuate_hazy_details(hazy_01, haze_level)

            normalize_to_train_range = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            hazy_norm = normalize_to_train_range(hazy_01)

            input_dict = {
                "clear": clear_norm,
                "hazy": hazy_norm,
                "t_map": transmission.unsqueeze(0),
                "density_prior": density_prior.unsqueeze(0),
                "haze_density": haze_density.unsqueeze(0),
                "airlight_map": airlight_map,
                "direction_id": direction_id,
                "haze_level": haze_level,
                "tint_mode": tint_debug["tint_mode"],
                "global_tint_mode": tint_debug["global_tint_mode"],
                "local_tint_mode": tint_debug["local_tint_mode"],
                "beta": beta_value,
                "graydark_enable": graydark_enable,
                "force_base_airlight_min": force_base_airlight_min,
                "force_base_airlight_max": force_base_airlight_max,
                "path": image_path,
            }
        else:
            input_dict = {
                "clear": clear_norm,
                "hazy": clear_norm,
                "path": image_path,
            }

        return input_dict

    def __len__(self):
        return len(self.paths) // self.opt.batchSize * self.opt.batchSize
