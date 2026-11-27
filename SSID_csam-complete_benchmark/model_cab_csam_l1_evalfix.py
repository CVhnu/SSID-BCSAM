""""
加载你的 Full Model 结构和对应 generator checkpoint；
使用 configs/latest.yaml 中的模型参数

专门用来加载你最终模型权重进行推理/测试。
也就是论文 Full Model 测 RRSHID、LHID 时使用的模型侧文件。
"""
"""
SSID dehazing model with the original Coordinate Attention path and a
lightweight CSAM-style color-calibration residual head.

Architecture:
    hazy -> encoder/decoder -> coarse RGB
    concat(hazy, coarse) -> original Coordinate Attention -> refine -> base RGB
    base RGB -> CSAM color calibration head -> final RGB

The CSAM head is optional for ablation. It uses a color-guidance image,
channel-wise self-attention, local depthwise convolution, and a bounded
residual so that the newly added branch cannot dominate the original SSID
output at initialization.
"""

from gcl.models.gan import AdaINGen, MsImageDis, VGGLoss
from gcl.utils.gan_utils import get_model_list, get_scheduler

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class CSAMColorCalibrationHead(nn.Module):
    """Lightweight CSAM-style color and illumination calibration head.

    Input/output use the same normalized RGB convention as SSID, normally
    approximately [-1, 1]. The module predicts a small residual correction.

    The intermediate ``fake_image`` is an explicitly supervised color guide.
    Query/key tensors are generated from this guide, while value features are
    generated from the base dehazed image. Attention is computed over hidden
    channels rather than over H*W positions, keeping memory usage practical at
    256x256 resolution.
    """

    def __init__(
        self,
        hidden_channels=24,
        gamma_max=0.08,
        gamma_init=0.005,
        eps=1e-6,
    ):
        super(CSAMColorCalibrationHead, self).__init__()

        hidden_channels = int(hidden_channels)
        gamma_max = float(gamma_max)
        gamma_init = float(gamma_init)

        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        if gamma_max <= 0.0:
            raise ValueError("gamma_max must be positive")
        if not 0.0 < gamma_init < gamma_max:
            raise ValueError("gamma_init must satisfy 0 < gamma_init < gamma_max")

        self.hidden_channels = hidden_channels
        self.gamma_max = gamma_max
        self.eps = float(eps)

        # Identity-initialized RGB mixing. This produces the explicitly
        # supervised color guide used by the attention branch.
        self.color_correction = nn.Conv2d(3, 3, kernel_size=1, bias=True)
        nn.init.zeros_(self.color_correction.weight)
        with torch.no_grad():
            for channel in range(3):
                self.color_correction.weight[channel, channel, 0, 0] = 1.0
        nn.init.zeros_(self.color_correction.bias)

        self.feature_in = nn.Conv2d(3, hidden_channels, kernel_size=3, padding=1, bias=True)
        self.qk = nn.Conv2d(3, 2 * hidden_channels, kernel_size=1, bias=True)
        self.value = nn.Sequential(
            nn.GroupNorm(1, hidden_channels),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, bias=True),
        )

        self.local = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            kernel_size=3,
            padding=1,
            groups=hidden_channels,
            bias=True,
        )

        self.proj = nn.Sequential(
            nn.GroupNorm(1, hidden_channels),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                groups=hidden_channels,
                bias=True,
            ),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, 3, kernel_size=1, bias=True),
        )

        # Keep the initial correction very small while retaining gradients.
        nn.init.normal_(self.proj[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.proj[-1].bias)

        init_ratio = gamma_init / gamma_max
        init_raw = math.log(init_ratio / (1.0 - init_ratio))
        self.gamma_raw = nn.Parameter(torch.tensor([init_raw], dtype=torch.float32))
        self.attn_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))

        self.enable_monitor = False
        self.monitor_stats = {}

    def get_effective_gamma(self):
        return self.gamma_max * torch.sigmoid(self.gamma_raw)

    def forward(self, base_image):
        if base_image.ndim != 4 or base_image.size(1) != 3:
            raise ValueError(
                "CSAMColorCalibrationHead expects [B,3,H,W], got {}".format(
                    tuple(base_image.shape)
                )
            )

        batch, _, height, width = base_image.shape
        pixels = height * width

        fake_image = self.color_correction(base_image)
        features = self.feature_in(base_image)

        qk = self.qk(fake_image)
        query, key = torch.chunk(qk, 2, dim=1)
        query = F.normalize(query.reshape(batch, self.hidden_channels, pixels), dim=-1)
        key = F.normalize(key.reshape(batch, self.hidden_channels, pixels), dim=-1)

        attention = torch.matmul(query, key.transpose(1, 2))
        attention = attention * self.attn_scale.to(dtype=attention.dtype, device=attention.device)
        attention = torch.softmax(attention, dim=-1)

        value = self.value(features).reshape(batch, self.hidden_channels, pixels)
        global_context = torch.matmul(attention, value).reshape(
            batch, self.hidden_channels, height, width
        )
        local_context = self.local(features)

        residual_raw = self.proj(global_context + local_context)

        # Per-sample norm limiting prevents the new head from overpowering the
        # original refined RGB prediction.
        base_norm = base_image.flatten(1).norm(dim=1, keepdim=True)
        residual_norm = residual_raw.flatten(1).norm(dim=1, keepdim=True)
        norm_scale = torch.clamp(base_norm / (residual_norm + self.eps), max=1.0)
        residual = residual_raw * norm_scale.view(batch, 1, 1, 1)

        gamma = self.get_effective_gamma().to(
            dtype=base_image.dtype, device=base_image.device
        )
        delta = gamma * residual
        output = base_image + delta

        if self.enable_monitor:
            with torch.no_grad():
                base_f = base_image.detach().float()
                fake_f = fake_image.detach().float()
                residual_f = residual.detach().float()
                delta_f = delta.detach().float()
                output_f = output.detach().float()
                attention_f = attention.detach().float()
                color_weight = self.color_correction.weight.detach().float().reshape(3, 3)
                diagonal = torch.diagonal(color_weight)
                off_diagonal = color_weight - torch.diag(diagonal)

                base_total_norm = base_f.norm() + self.eps
                fake_total_norm = fake_f.norm() + self.eps
                residual_total_norm = residual_f.norm()
                delta_total_norm = delta_f.norm()
                output_total_norm = output_f.norm() + self.eps

                self.monitor_stats = {
                    "enabled": 1.0,
                    "hidden_channels": float(self.hidden_channels),
                    "gamma": float(gamma.detach().float().item()),
                    "gamma_raw": float(self.gamma_raw.detach().float().item()),
                    "gamma_max": float(self.gamma_max),
                    "attn_scale": float(self.attn_scale.detach().float().item()),
                    "attn_mean": float(attention_f.mean().item()),
                    "attn_std": float(attention_f.std(unbiased=False).item()),
                    "attn_min": float(attention_f.min().item()),
                    "attn_max": float(attention_f.max().item()),
                    "base_mean": float(base_f.mean().item()),
                    "fake_mean": float(fake_f.mean().item()),
                    "output_mean": float(output_f.mean().item()),
                    "fake_r_mean": float(fake_f[:, 0].mean().item()),
                    "fake_g_mean": float(fake_f[:, 1].mean().item()),
                    "fake_b_mean": float(fake_f[:, 2].mean().item()),
                    "color_diag_mean": float(diagonal.mean().item()),
                    "color_offdiag_abs": float(off_diagonal.abs().mean().item()),
                    "fake_ratio": float((fake_total_norm / base_total_norm).item()),
                    "residual_ratio": float((residual_total_norm / base_total_norm).item()),
                    "delta_ratio": float((delta_total_norm / base_total_norm).item()),
                    "output_ratio": float((output_total_norm / base_total_norm).item()),
                    "norm_scale_mean": float(norm_scale.detach().float().mean().item()),
                    "norm_scale_min": float(norm_scale.detach().float().min().item()),
                }

        return output, fake_image


class DehazeNet(nn.Module):
    def __init__(self, hyperparameters):
        super(DehazeNet, self).__init__()
        lr_g = hyperparameters["lr_g"]
        lr_d = hyperparameters["lr_d"]

        self.gen = AdaINGen(
            hyperparameters["input_dim"],
            hyperparameters["gen"],
            fp16=False,
        )

        self.use_csam = bool(hyperparameters.get("use_csam", True))
        self.gen.csam_color_head = CSAMColorCalibrationHead(
            hidden_channels=int(hyperparameters.get("csam_hidden_channels", 24)),
            gamma_max=float(hyperparameters.get("csam_gamma_max", 0.08)),
            gamma_init=float(hyperparameters.get("csam_gamma_init", 0.005)),
        )

        # A disabled head is excluded from optimizer updates for a clean
        # original-SSID ablation.
        if not self.use_csam:
            for parameter in self.gen.csam_color_head.parameters():
                parameter.requires_grad_(False)

        # Evaluation only needs the generator. Skipping the discriminator,
        # VGG loss, optimizers and schedulers avoids unnecessary GPU memory,
        # pretrained-weight loading and optimizer type issues in IQA environments.
        self.inference_only = bool(hyperparameters.get("inference_only", False))
        if self.inference_only:
            self.dis = None
            self.VggLoss = None
            self.dis_opt = None
            self.gen_opt = None
            self.dis_scheduler = None
            self.gen_scheduler = None
            return

        self.dis = MsImageDis(3, hyperparameters["dis"], fp16=False)
        self.VggLoss = VGGLoss()

        # YAML may parse values such as beta1: 0 as int while beta2 is float.
        # torch.optim.Adam requires both beta values to have the same type.
        lr_g = float(lr_g)
        lr_d = float(lr_d)
        beta1 = float(hyperparameters["beta1"])
        beta2 = float(hyperparameters["beta2"])
        weight_decay = float(hyperparameters["weight_decay"])
        dis_params = list(self.dis.parameters())
        gen_params = list(self.gen.parameters())

        self.dis_opt = torch.optim.Adam(
            [p for p in dis_params if p.requires_grad],
            lr=lr_d,
            betas=(beta1, beta2),
            weight_decay=weight_decay,
        )
        self.gen_opt = torch.optim.Adam(
            [p for p in gen_params if p.requires_grad],
            lr=lr_g,
            betas=(beta1, beta2),
            weight_decay=weight_decay,
        )

        self.dis_scheduler = get_scheduler(self.dis_opt, hyperparameters)
        self.gen_scheduler = get_scheduler(self.gen_opt, hyperparameters)

    @staticmethod
    def _to_01(image):
        return (image + 1.0) * 0.5

    @classmethod
    def _luma(cls, image):
        image = cls._to_01(image)
        return (
            0.299 * image[:, 0:1]
            + 0.587 * image[:, 1:2]
            + 0.114 * image[:, 2:3]
        )

    @classmethod
    def _chroma(cls, image):
        image = cls._to_01(image)
        luma = (
            0.299 * image[:, 0:1]
            + 0.587 * image[:, 1:2]
            + 0.114 * image[:, 2:3]
        )
        blue_difference = image[:, 2:3] - luma
        red_difference = image[:, 0:1] - luma
        return torch.cat([blue_difference, red_difference], dim=1)

    def recon_criterion(self, input, target):
        diff = input - target.detach()
        return torch.mean(torch.abs(diff[:]))

    @staticmethod
    def _match_spatial_size(image, reference):
        """Resize an intermediate tensor only when encoder/decoder rounding differs.

        SSID contains strided encoder/decoder operations. For native-resolution
        inputs whose height or width is not aligned with the total downsampling
        factor, the decoder can return a feature map a few pixels larger than
        the input. Matching the spatial size here prevents torch.cat failures;
        the outer evaluation script still crops temporary padding and saves the
        final image at exactly the original input size.
        """
        target_size = reference.shape[-2:]
        if image.shape[-2:] == target_size:
            return image
        return F.interpolate(
            image,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

    def _dehaze_forward(self, pseudo_hazy):
        encoded = self.gen.encode(pseudo_hazy)
        coarse = self.gen.decode(encoded)
        coarse = self._match_spatial_size(coarse, pseudo_hazy)

        fusion_input = torch.cat((pseudo_hazy, coarse), dim=1)
        attention_feature = self.gen.coordattention(fusion_input)
        base_dehazed = self.gen.refine(attention_feature)
        base_dehazed = self._match_spatial_size(base_dehazed, pseudo_hazy)

        if self.use_csam:
            final_dehazed, fake_image = self.gen.csam_color_head(base_dehazed)
        else:
            final_dehazed = base_dehazed
            fake_image = base_dehazed

        final_dehazed = self._match_spatial_size(final_dehazed, pseudo_hazy)
        fake_image = self._match_spatial_size(fake_image, pseudo_hazy)
        return final_dehazed, base_dehazed, fake_image

    def forward(self, clear, pseudo_hazy, hyperparameters, t_map=None):
        # t_map is retained only for compatibility. Reconstruction uses plain L1.
        self.use_csam = bool(hyperparameters.get("use_csam", self.use_csam))
        x_dehazed, base_dehazed, fake_image = self._dehaze_forward(pseudo_hazy)

        loss_dis_recon, _ = self.dis.calc_dis_loss(
            self.dis, x_dehazed.detach(), clear
        )
        loss_dis_total = hyperparameters["gan_w"] * loss_dis_recon

        loss_gen_adv_recon = self.dis.calc_gen_loss(self.dis, x_dehazed)
        loss_gen_recon_x = self.recon_criterion(x_dehazed, clear)
        loss_gen_recon_f = self.VggLoss(x_dehazed, clear)

        if self.use_csam:
            # Directly supervise the CSAM color guide and final luminance/chroma.
            loss_csam_aux = self.recon_criterion(fake_image, clear)
            loss_csam_color = F.l1_loss(
                self._chroma(x_dehazed), self._chroma(clear).detach()
            )
            loss_csam_luma = F.l1_loss(
                self._luma(x_dehazed), self._luma(clear).detach()
            )
        else:
            zero = x_dehazed.new_zeros(())
            loss_csam_aux = zero
            loss_csam_color = zero
            loss_csam_luma = zero

        loss_gen_total = (
            hyperparameters["gan_w"] * loss_gen_adv_recon
            + hyperparameters["recon_x_w"] * loss_gen_recon_x
            + hyperparameters["recon_f_w"] * loss_gen_recon_f
            + float(hyperparameters.get("csam_aux_w", 0.5)) * loss_csam_aux
            + float(hyperparameters.get("csam_color_w", 0.5)) * loss_csam_color
            + float(hyperparameters.get("csam_luma_w", 0.25)) * loss_csam_luma
        )

        return (
            x_dehazed,
            loss_dis_total,
            loss_gen_total,
            loss_gen_adv_recon,
            loss_gen_recon_x,
            loss_gen_recon_f,
            loss_csam_aux,
            loss_csam_color,
            loss_csam_luma,
        )

    def gen_update(self, loss_g):
        self.gen_opt.zero_grad()
        self.loss_gen = loss_g
        self.loss_gen.backward()
        self.gen_opt.step()

    def dis_update(self, loss_d):
        self.dis_opt.zero_grad()
        self.loss_dis = loss_d
        self.loss_dis.backward()
        self.dis_opt.step()

    def sample(self, pseudo_hazy):
        self.eval()
        x_dehazed, _, _ = self._dehaze_forward(pseudo_hazy)
        return x_dehazed

    def sample_recon(self, x_img, x_mesh):
        self.eval()
        s_org = self.gen.encode(x_mesh)
        feat = self.id_net(x_img, mode="display")
        return self.gen.decode(s_org, feat)

    def sample_nv(self, x_img, x_mesh_nv):
        self.eval()
        s_nv = self.gen.encode(x_mesh_nv)
        feat = self.id_net(x_img, mode="display")
        return self.gen.decode(s_nv, feat)

    def update_learning_rate(self):
        if self.dis_scheduler is not None:
            self.dis_scheduler.step()
        if self.gen_scheduler is not None:
            self.gen_scheduler.step()

    def resume(self, checkpoint_dir, hyperparameters):
        last_model_name = get_model_list(checkpoint_dir, "gen")
        state_dict = torch.load(last_model_name)
        missing, unexpected = self.gen.load_state_dict(state_dict["gen"], strict=False)
        if missing:
            print("[Resume] Missing generator keys:", missing)
        if unexpected:
            print("[Resume] Unexpected generator keys:", unexpected)
        iterations = int(last_model_name[-11:-3])

        last_model_name = get_model_list(checkpoint_dir, "dis")
        state_dict = torch.load(last_model_name)
        self.dis.load_state_dict(state_dict["dis"])

        try:
            state_dict = torch.load(os.path.join(checkpoint_dir, "optimizer.pt"))
            self.dis_opt.load_state_dict(state_dict["dis"])
            self.gen_opt.load_state_dict(state_dict["gen"])
        except Exception as exc:
            print("[Resume] Optimizer state was not restored: {}".format(exc))

        self.dis_opt.param_groups[0]["lr"] = 0.0001
        self.gen_opt.param_groups[0]["lr"] = 0.0001
        self.dis_scheduler = get_scheduler(self.dis_opt, hyperparameters, iterations)
        self.gen_scheduler = get_scheduler(self.gen_opt, hyperparameters, iterations)
        print("Resume from iteration %d" % iterations)
        return iterations

    def save(self, snapshot_dir, iterations):
        gen_name = os.path.join(snapshot_dir, "gen_%08d.pt" % (iterations + 1))
        dis_name = os.path.join(snapshot_dir, "dis_%08d.pt" % (iterations + 1))
        opt_name = os.path.join(snapshot_dir, "optimizer.pt")
        torch.save({"gen": self.gen.state_dict()}, gen_name)
        torch.save({"dis": self.dis.state_dict()}, dis_name)
        torch.save(
            {"gen": self.gen_opt.state_dict(), "dis": self.dis_opt.state_dict()},
            opt_name,
        )
