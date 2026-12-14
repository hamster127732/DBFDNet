import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as ckpt

from Config import (
    CHANNELS,
    CONTEXT_SNAKE_KERNEL_SIZE,
    GLOBAL_CONTEXT_DIM,
    GLOBAL_CONTEXT_GRID,
    GLOBAL_CONTEXT_HEADS,
    GLOBAL_CONTEXT_INIT_SCALE,
    SNAKE_EXTEND_SCOPE,
    SNAKE_KERNEL_SIZE,
)


def make_gn(c):
    if c >= 128:
        g = 16
    elif c == 64:
        g = 8
    elif c == 32:
        g = 8
    elif c == 16:
        g = 4
    else:
        g = 1
    return nn.GroupNorm(g, c)


class ConvGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, p=1, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, padding=p, dilation=dilation, bias=False),
            make_gn(out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class CheckpointedSequential(nn.Module):
    def __init__(self, *layers):
        super().__init__()
        self.seq = nn.Sequential(*layers)

    def forward(self, x):
        if self.training and torch.is_grad_enabled():
            return ckpt(self.seq, x, use_reentrant=False)
        return self.seq(x)


class SkipUpsampleBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.fuse = nn.Sequential(
            ConvGNAct(in_ch + skip_ch, out_ch, k=3, p=1),
            ConvGNAct(out_ch, out_ch, k=3, p=1),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, skip], dim=1))


class CoarsePriorContext(nn.Module):
    def __init__(self, channels=256,
                 dim=GLOBAL_CONTEXT_DIM,
                 heads=GLOBAL_CONTEXT_HEADS,
                 grid_size=GLOBAL_CONTEXT_GRID,
                 init_scale=GLOBAL_CONTEXT_INIT_SCALE
                 ):
        super().__init__()
        if dim < 1 or heads < 1 or dim % heads != 0:
            raise ValueError("GLOBAL_CONTEXT_DIM must be a positive multiple of GLOBAL_CONTEXT_HEADS.")
        if grid_size < 1:
            raise ValueError("The context grid size must be positive.")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.grid_size = grid_size

        self.prior_head = nn.Sequential(
            ConvGNAct(channels, 32, k=3, p=1),
            nn.Conv2d(32, 1, 1),
        )
        self.feature_norm = make_gn(channels)
        self.query_proj = nn.Conv2d(channels, dim, 1, bias=False)
        self.key_proj = nn.Linear(channels, dim, bias=False)
        self.value_proj = nn.Linear(channels, dim, bias=False)
        self.position_proj = nn.Sequential(
            nn.Linear(2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.output_proj = nn.Conv2d(dim, channels, 1, bias=False)
        self.gamma = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, feature):
        batch, channels, height, width = feature.shape
        grid_h = min(self.grid_size, height)
        grid_w = min(self.grid_size, width)
        grid = (grid_h, grid_w)

        prior_logits = self.prior_head(feature)
        prior = torch.sigmoid(prior_logits.float())
        normalized = self.feature_norm(feature)

        with torch.autocast(device_type=feature.device.type, enabled=False):
            weights = prior
            region_weight = F.adaptive_avg_pool2d(weights, grid)
            region_feature = F.adaptive_avg_pool2d(normalized.float() * weights, grid)
            region_feature = region_feature / region_weight.clamp_min(1e-6)
            tokens = region_feature.flatten(2).transpose(1, 2)

            ys = (torch.arange(height, device=feature.device, dtype=torch.float32) + 0.5)
            xs = (torch.arange(width, device=feature.device, dtype=torch.float32) + 0.5)
            yy, xx = torch.meshgrid(2.0 * ys / height - 1.0,
                                    2.0 * xs / width - 1.0, indexing="ij")
            coordinates = torch.stack([xx, yy], dim=0).unsqueeze(0)
            query_positions = coordinates.flatten(2).transpose(1, 2)
            key_positions = F.adaptive_avg_pool2d(coordinates, grid).flatten(2).transpose(1, 2)

            attention_bias = region_weight.flatten(2).unsqueeze(2).clamp_min(1e-6).log()

        queries = self.query_proj(normalized).flatten(2).transpose(1, 2)
        queries = queries + self.position_proj(query_positions)
        keys = self.key_proj(tokens) + self.position_proj(key_positions)
        values = self.value_proj(tokens)

        n_queries = height * width
        n_regions = grid_h * grid_w
        queries = queries.reshape(batch, n_queries, self.heads, self.head_dim).transpose(1, 2)
        keys = keys.reshape(batch, n_regions, self.heads, self.head_dim).transpose(1, 2)
        values = values.reshape(batch, n_regions, self.heads, self.head_dim).transpose(1, 2)
        context = F.scaled_dot_product_attention(
            queries, keys, values,
            attn_mask=attention_bias.to(dtype=queries.dtype),
            dropout_p=0.0,
        )
        context = context.transpose(1, 2).reshape(batch, height, width, self.dim)
        context = context.permute(0, 3, 1, 2).contiguous()

        enhanced = feature + self.gamma * self.output_proj(context)

        return enhanced, {
            "coarse_context_logits": prior_logits,
        }


class ThickVesselBranch(nn.Module):
    def __init__(self, out_channels=128):
        super().__init__()

        self.stem = CheckpointedSequential(
            ConvGNAct(3, 32, k=3, p=1),
            ConvGNAct(32, 32, k=3, p=1),
        )
        self.enc1 = CheckpointedSequential(
            nn.MaxPool2d(2),
            ConvGNAct(32, 64, k=3, p=1),
            ConvGNAct(64, 64, k=3, p=1),
        )
        self.enc2 = CheckpointedSequential(
            nn.MaxPool2d(2),
            ConvGNAct(64, 128, k=3, p=1),
            ConvGNAct(128, 128, k=3, p=1),
        )
        self.bottleneck = CheckpointedSequential(
            nn.MaxPool2d(2),
            ConvGNAct(128, 256, k=3, p=1),
            ConvGNAct(256, 256, k=3, p=1),
            ConvGNAct(256, 256, k=3, p=1),
        )
        self.global_context = CoarsePriorContext(channels=256)

        self.dec2 = SkipUpsampleBlock(256, 128, 128)
        self.dec1 = SkipUpsampleBlock(128, 64, 64)
        self.dec0 = SkipUpsampleBlock(64, 32, 32)

        self.coarse_feat_proj = nn.Sequential(
            ConvGNAct(32, out_channels, k=1, p=0),
            ConvGNAct(out_channels, out_channels, k=3, p=1),
        )
        self.coarse_head = nn.Sequential(
            ConvGNAct(32, 32, k=3, p=1),
            ConvGNAct(32, 16, k=3, p=1),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, image):
        s0 = self.stem(image)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        bn = self.bottleneck(s2)
        bn, context_outputs = self.global_context(bn)

        d2 = self.dec2(bn, s2)
        d1 = self.dec1(d2, s1)
        d0 = self.dec0(d1, s0)

        coarse_feat = self.coarse_feat_proj(d0)
        coarse_logits = self.coarse_head(d0)

        return coarse_feat, coarse_logits, context_outputs["coarse_context_logits"]


class DynamicSnakeConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=9, stride=1,
                 axis="x", extend_scope=1.0):
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 != 1:
            raise ValueError("The snake kernel size must be odd and at least 3.")
        if stride not in (1, 2) or axis not in ("x", "y"):
            raise ValueError("Expected stride 1 or 2 and axis x or y.")
        self.kernel_size = kernel_size
        self.stride = stride
        self.axis = axis
        self.extend_scope = float(extend_scope)

        self.offset_conv = nn.Conv2d(
            in_ch, kernel_size, kernel_size=3, stride=stride, padding=1,
        )

        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)

        self.aggregate = nn.Conv2d(
            in_ch, out_ch, kernel_size=(1, kernel_size),
            stride=(1, kernel_size), bias=False,
        )
        self.norm = make_gn(out_ch)
        self.act = nn.GELU()

    @staticmethod
    def accumulate_offsets(offset):
        center = offset.shape[1] // 2
        negative = offset[:, :center].flip(1).cumsum(1).flip(1)
        positive = offset[:, center + 1:].cumsum(1)

        middle = torch.zeros_like(offset[:, center:center + 1])
        return torch.cat([negative, middle, positive], dim=1)

    def forward(self, x):
        batch, _, height, width = x.shape
        out_h, out_w = height // self.stride, width // self.stride
        if out_h < 1 or out_w < 1:
            raise ValueError("The spatial dimensions must be at least as large as the snake stride.")

        with torch.autocast(device_type=x.device.type, enabled=False):
            x_float = x.float()
            offsets = torch.tanh(self.offset_conv(x_float))[:, :, :out_h, :out_w]
            offsets = self.accumulate_offsets(offsets) * self.extend_scope
            offsets = offsets.permute(0, 2, 3, 1)

            ys = torch.arange(out_h, device=x.device, dtype=torch.float32)
            xs = torch.arange(out_w, device=x.device, dtype=torch.float32)
            ys = ys * self.stride + (self.stride - 1) / 2.0
            xs = xs * self.stride + (self.stride - 1) / 2.0
            base_y, base_x = torch.meshgrid(ys, xs, indexing="ij")
            base_y = base_y.unsqueeze(0).unsqueeze(-1)
            base_x = base_x.unsqueeze(0).unsqueeze(-1)
            line = torch.arange(self.kernel_size, device=x.device, dtype=torch.float32)
            line = (line - self.kernel_size // 2).view(1, 1, 1, -1)

            if self.axis == "x":
                sample_x = (base_x + line).expand(batch, -1, -1, -1)
                sample_y = base_y + offsets
            else:
                sample_x = base_x + offsets
                sample_y = (base_y + line).expand(batch, -1, -1, -1)

            grid_x = 2.0 * sample_x / max(width - 1, 1) - 1.0
            grid_y = 2.0 * sample_y / max(height - 1, 1) - 1.0
            grid = torch.stack([grid_x, grid_y], dim=-1)
            grid = grid.reshape(batch, out_h, out_w * self.kernel_size, 2)

            sampled = F.grid_sample(
                x_float, grid, mode="bilinear", padding_mode="border",
                align_corners=True,
            )
        return self.act(self.norm(self.aggregate(sampled)))


class SnakeEncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1,
                 kernel_size=SNAKE_KERNEL_SIZE, extend_scope=SNAKE_EXTEND_SCOPE):
        super().__init__()
        horizontal_ch = out_ch // 2
        vertical_ch = out_ch - horizontal_ch
        self.snake_x = DynamicSnakeConv2d(
            in_ch, horizontal_ch, kernel_size, stride, "x", extend_scope,
        )
        self.snake_y = DynamicSnakeConv2d(
            in_ch, vertical_ch, kernel_size, stride, "y", extend_scope,
        )
        self.fuse = ConvGNAct(out_ch, out_ch, k=1, p=0)
        self.refine = ConvGNAct(out_ch, out_ch, k=3, p=1)

    def _forward(self, x):
        features = torch.cat([self.snake_x(x), self.snake_y(x)], dim=1)
        return self.refine(self.fuse(features))

    def forward(self, x):
        if self.training and torch.is_grad_enabled():
            return ckpt(self._forward, x, use_reentrant=False)
        return self._forward(x)


class ThinVesselBranch(nn.Module):
    def __init__(self, out_channels=128):
        super().__init__()

        self.stem = SnakeEncoderBlock(3, 32, stride=1)
        self.pool1 = nn.MaxPool2d(2)
        self.down1 = SnakeEncoderBlock(32, 64, stride=1)
        self.pool2 = nn.MaxPool2d(2)
        self.down2 = SnakeEncoderBlock(64, 128, stride=1)

        self.dilated = CheckpointedSequential(
            ConvGNAct(128, 128, k=3, p=2, dilation=2),
            ConvGNAct(128, 128, k=3, p=2, dilation=2),
        )
        self.context_snake1 = SnakeEncoderBlock(
            128, 128, stride=1, kernel_size=CONTEXT_SNAKE_KERNEL_SIZE,
        )
        self.context_snake2 = SnakeEncoderBlock(
            128, 128, stride=1, kernel_size=CONTEXT_SNAKE_KERNEL_SIZE,
        )
        self.context_refine = ConvGNAct(128, 128, k=3, p=1, dilation=1)
        self.up1 = SkipUpsampleBlock(128, 64, 64)
        self.up0 = SkipUpsampleBlock(64, 32, 32)

        self.fine_feat_proj = nn.Sequential(
            ConvGNAct(32, out_channels, k=1, p=0),
            ConvGNAct(out_channels, out_channels, k=3, p=1),
        )
        self.thin_head = nn.Sequential(
            ConvGNAct(32, 32, k=3, p=1),
            ConvGNAct(32, 16, k=3, p=1),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, image):
        s0 = self.stem(image)
        s1 = self.down1(self.pool1(s0))
        s2 = self.down2(self.pool2(s1))

        dil = self.dilated(s2)
        dil = self.context_snake1(dil)
        dil = self.context_snake2(dil)
        dil = self.context_refine(dil)

        u1 = self.up1(dil, s1)
        u0 = self.up0(u1, s0)

        fine_feat = self.fine_feat_proj(u0)

        thin_logits = self.thin_head(u0)

        return fine_feat, thin_logits


class TopologyUncertaintyFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.skeleton_head = CheckpointedSequential(
            ConvGNAct(2 * channels + 2, channels),
            ConvGNAct(channels, 64),
            nn.Conv2d(64, 1, 1),
        )
        self.gates = nn.ModuleDict({
            name: CheckpointedSequential(
                ConvGNAct(2 * channels + 4, channels),
                nn.Conv2d(channels, channels, 1), nn.Sigmoid(),
            )
            for name in ("vessel", "uncertainty", "topology", "modulation")
        })
        self.alpha = nn.Parameter(torch.tensor(0.35))
        self.refine = CheckpointedSequential(
            ConvGNAct(channels, channels),
            ConvGNAct(channels, channels),
        )

    def forward(self, f1, f2, p1, fov):
        p1, fov = p1.to(f1.dtype), fov.to(f1.dtype)
        uncertainty = 1.0 - (2.0 * p1 - 1.0).abs()
        skeleton_logits = self.skeleton_head(torch.cat((f1, f2, p1, fov), dim=1))
        skeleton_prob = skeleton_logits.sigmoid()
        fusion_input = torch.cat((f1, f2, p1, fov, skeleton_prob, uncertainty), dim=1)
        g_v = self.gates["vessel"](fusion_input)
        g_u = self.gates["uncertainty"](fusion_input)
        g_t = self.gates["topology"](fusion_input)
        g_m = self.gates["modulation"](fusion_input)
        contribution = g_v + self.alpha.clamp(0.0, 1.0) * g_u * uncertainty + g_t * skeleton_prob
        f_star = f1 + contribution * f2
        return self.refine(f_star * g_m), skeleton_logits


class DBFDNet(nn.Module):
    def __init__(self, channels=CHANNELS):
        super().__init__()
        self.thick_branch = ThickVesselBranch(out_channels=channels)
        self.thin_branch = ThinVesselBranch(out_channels=channels)
        self.fusion = TopologyUncertaintyFusion(channels)
        self.segmentation_head = CheckpointedSequential(
            ConvGNAct(channels, 64),
            ConvGNAct(64, 64),
            ConvGNAct(64, 32),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, image, fov):
        f1, thick_logits, proportion_logits = self.thick_branch(image)
        f2, thin_logits = self.thin_branch(image)
        fused, skeleton_logits = self.fusion(f1, f2, thick_logits.sigmoid(), fov)
        return {
            "vessel_logits": self.segmentation_head(fused),
            "thick_logits": thick_logits,
            "thin_logits": thin_logits,
            "proportion_logits": proportion_logits,
            "skeleton_logits": skeleton_logits,
        }
