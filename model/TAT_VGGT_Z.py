"""Online, frozen VGGT conditioning; the paper's image restoration path is intact."""

import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .TAT import TAT as PaperTAT


class FrozenVGGTFeatures(nn.Module):
    """Run each LQ crop as an independent single-frame VGGT input (S=1)."""

    def __init__(self, source_root, checkpoint, precision="bf16", device="cuda"):
        super().__init__()
        source_root = str(Path(source_root).resolve())
        if source_root not in sys.path:
            sys.path.insert(0, source_root)
        from vggt.models.aggregator import Aggregator

        self.sequence_length = 1
        self.precision = precision
        self.last_info = {}
        self.aggregator = Aggregator(
            img_size=518, patch_size=14, embed_dim=1024, depth=24,
            num_heads=16, cached_layer_indices=(23,),
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        weights = {key.removeprefix("aggregator."): value for key, value in state.items()
                   if key.startswith("aggregator.")}
        if not weights:
            raise ValueError("Checkpoint contains no aggregator.* parameters")
        self.aggregator.load_state_dict(weights, strict=True)
        self.loaded_tensors = len(weights)
        del state, weights
        dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        self.aggregator.to(device=device, dtype=dtype)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # A training call must never enable dropout or gradients in frozen VGGT.
        return super().train(False)

    @torch.no_grad()
    def forward(self, lq):
        if lq.ndim != 4 or lq.shape[1] != 1:
            raise ValueError(f"Expected grayscale [B,1,H,W], got {tuple(lq.shape)}")
        self.eval()
        rgb = lq.float().repeat(1, 3, 1, 1)
        rgb = F.interpolate(rgb, size=(518, 518), mode="bilinear", align_corners=False)
        # Batch and sequence are distinct: unrelated images never share attention.
        images = rgb.unsqueeze(1)
        with torch.autocast(device_type=lq.device.type, dtype=torch.bfloat16,
                            enabled=self.precision == "bf16"):
            outputs, patch_start_idx = self.aggregator(images)
            tokens = outputs[23]
        if tokens is None:
            raise RuntimeError("VGGT layer 23 did not return tokens")
        expected = (lq.shape[0], 1, 37 * 37 + patch_start_idx, 2048)
        if tuple(tokens.shape) != expected:
            raise RuntimeError(f"VGGT token shape {tuple(tokens.shape)} != {expected}")
        patches = tokens[:, 0, patch_start_idx:, :]
        grid = patches.transpose(1, 2).reshape(lq.shape[0], 2048, 37, 37)
        spatial_z = F.adaptive_avg_pool2d(grid.float(), (16, 16))
        if not torch.isfinite(spatial_z).all():
            raise FloatingPointError("Non-finite VGGT conditioning features")
        self.last_info = {
            "input_shape": list(images.shape), "layer": 23,
            "raw_token_shape": list(tokens.shape), "removed_special_tokens": patch_start_idx,
            "patch_grid_shape": list(grid.shape), "z_shape": list(spatial_z.shape),
            "requires_grad": spatial_z.requires_grad,
            "conditioning_policy": "independent_per_image",
            "actual_sequence_length": 1, "cross_image_conditioning": False,
            "parallel_independent_images": lq.shape[0],
        }
        return spatial_z


class VGGTKernelGenerator(nn.Module):
    """GAP + the original two-layer MLP and eight depth-wise kernel heads.

    Input channels and MLP/head input widths become 2048. Kernel output sizes,
    stage sharing, GELU activations and decoder consumption match the paper.
    """

    def __init__(self, dim=48, ffn_expansion_factor=2.66):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(2048, 2048, bias=False), nn.GELU(),
            nn.Linear(2048, 2048, bias=False), nn.GELU(),
        )
        for stage, channels in [("latent", dim * 8), ("level3", dim * 4),
                                ("level2", dim * 2), ("level1", dim * 2)]:
            ffn_size = int(channels * ffn_expansion_factor) * 2 * 9
            attn_size = channels * 3 * 9
            setattr(self, f"kernel_{stage}_ffn", nn.Sequential(
                nn.Linear(2048, ffn_size, bias=False), nn.GELU()))
            setattr(self, f"kernel_{stage}_attn", nn.Sequential(
                nn.Linear(2048, attn_size, bias=False), nn.GELU()))

    def forward(self, spatial_z):
        if spatial_z.ndim != 4 or tuple(spatial_z.shape[1:]) != (2048, 16, 16):
            raise ValueError(f"Expected [B,2048,16,16], got {tuple(spatial_z.shape)}")
        z = self.pool(spatial_z.detach()).flatten(1)
        z = self.mlp(z)
        kernels = []
        for stage in ["level1", "level2", "level3", "latent"]:
            for kind in ["ffn", "attn"]:
                kernels.append(getattr(self, f"kernel_{stage}_{kind}")(z).reshape(
                    z.shape[0], -1, 1, 3, 3))
        return tuple(kernels)


class TATWithVGGTZ(PaperTAT):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.tren = VGGTKernelGenerator(
            dim=kwargs.get("dim", 48),
            ffn_expansion_factor=kwargs.get("ffn_expansion_factor", 2.66),
        )

    def forward(self, inp_img, spatial_z):
        # Same restoration path as paper TAT.forward. Only kernel conditioning changes.
        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)
        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)
        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self.encoder_level3(inp_enc_level3)
        inp_enc_level4 = self.down3_4(out_enc_level3)

        kernel = self.tren(spatial_z)
        latent, _, _ = self.latent([inp_enc_level4, kernel[6], kernel[7]])

        inp_dec_level3 = self.up4_3(latent)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3, _, _ = self.decoder_level3([inp_dec_level3, kernel[4], kernel[5]])

        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2, _, _ = self.decoder_level2([inp_dec_level2, kernel[2], kernel[3]])

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        out_dec_level1, _, _ = self.decoder_level1([inp_dec_level1, kernel[0], kernel[1]])
        out_dec_level1_refine, _, _ = self.refinement([out_dec_level1, kernel[0], kernel[1]])
        out = torch.cat([out_enc_level1, out_dec_level1, out_dec_level1_refine], dim=1)
        out = self.reduce_final(out)
        return self.output(out) + inp_img
