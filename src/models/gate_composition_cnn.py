"""Gate-composition experiment model: how the shared terrain-affine gate is applied.

This configurable model includes the frozen three-position additive main model
and variants of the historical ``05_all_positions_shared_new.py`` baseline.
It retains the terrain-affine fusion, channel zero-padding, bounded (tanh) gate
and STE-clamped strength, and exposes these MODEL_SPEC knobs:

- ``gate_positions``: comma separated subset of
  ``input, enc_in, enc_out, block, dec_in, dec_out`` (empty = no gate at all).
- ``combine_mode``: how a gate modifies its input.
  ``multiply`` = original ``F * (1 + s * G)``;
  ``add``      = additive FiLM ``F + s * G`` (no multiplicative compounding
  across positions; ``output_projection`` uses small Xavier-initialised weights
  with gain 0.01 and zero bias, so the gate starts near identity).
- ``per_position_strength``: with one shared gate, give every position its own
  learnable scalar strength (only ``len(gate_positions)`` extra parameters),
  instead of forcing one strength for all positions.
- ``per_step_calibration``: after decoding, apply a learned affine correction
  per forecast step, ``y_h * scale_h + bias_h`` (``2 * horizon`` parameters,
  initialised to identity). Intended as a cheap replacement for the expensive
  ``dec_out`` convolutional gate.
- ``use_convlstm``: when ``False`` the recurrent encoder is removed completely
  (no per-frame recurrence; -12,160 parameters). Spatial features are then
  extracted from the raw input frames and temporal mixing is left to the
  translator blocks and to the inter-block gates. ``enc_in`` gating is not
  available in this mode (there is no ConvLSTM hidden sequence).

Position semantics (all gates operate on [batch, steps, channels, h, w]):

- ``input``   : input sequence, before ConvLSTM (channels = in_channels)
- ``enc_in``  : ConvLSTM hidden sequence, before SpatialEncoder
- ``enc_out`` : spatially encoded features, before the translator (per-frame Ls encoding)
- ``block``   : between translator blocks (mean of encoded historical Ls)
- ``dec_in``  : translated latent fields, before SpatialDecoder (mean of encoded Ls)
- ``dec_out`` : decoded prediction fields (mean of encoded Ls)

The same ``MODEL_SPEC.auxiliary_inputs`` contract as the base model is declared
so the local runner keeps passing Ls and topography; unused inputs are ignored.
"""

import torch
from torch import nn


POSITION_NAMES = ("input", "enc_in", "enc_out", "block", "dec_in", "dec_out")
COMBINE_MODES = ("multiply", "add")
GATE_CONDITIONS = ("terrain+ls", "ls", "terrain", "none")
BLOCK_GATE_MODES = ("all", "first")
LS_INJECTIONS = ("late", "terrain")
# "input": the gate consumes the topography tensor supplied by the data pipeline.
# "learnable": the gate consumes a free per-grid-point parameter instead (control
# experiment: no terrain information at all, only a static location code).
TOPOGRAPHY_SOURCES = ("input", "learnable")

MODEL_SPEC = {
    "name": "CSG_GateCompositionCNN",
    "description": "Gate-composition experiment variant of the shared terrain-affine gate (local experiments).",
    "parameters": {
        "convlstm_hidden_dim": {"type": "int", "default": 16, "min": 4, "max": 128},
        "spatial_hidden_dim": {"type": "int", "default": 64, "min": 4, "max": 256},
        "temporal_hidden_dim": {"type": "int", "default": 128, "min": 8, "max": 512},
        "num_temporal_blocks": {"type": "int", "default": 2, "min": 2, "max": 8},
        "dropout": {"type": "float", "default": 0.1, "min": 0.0, "max": 0.9},
        "gate_hidden_dim": {"type": "int", "default": 32, "min": 4, "max": 256},
        "initial_gate_strength": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0},
        "gate_positions": {
            "type": "str",
            "default": "input,enc_out,block,dec_in,dec_out",
        },
        "combine_mode": {"type": "str", "default": "multiply"},
        "per_position_strength": {"type": "bool", "default": False},
        "per_step_calibration": {"type": "bool", "default": False},
        "use_convlstm": {"type": "bool", "default": True},
        "gate_conditions": {"type": "str", "default": "terrain+ls"},
        "block_gate_mode": {"type": "str", "default": "all"},
        "ls_injection": {"type": "str", "default": "late"},
        "topography_source": {"type": "str", "default": "input"},
        "dynamic_terrain": {"type": "bool", "default": False},
        "output_point_bias": {"type": "bool", "default": False},
    },
    "auxiliary_inputs": {
        "ls": {
            "required": True,
            "shape": ["batch", "window"],
            "dtype": "float32",
            "unit": "degree",
        },
        "topography": {
            "required": True,
            "shape": ["batch", 1, "height", "width"],
            "dtype": "float32",
            "unit": "meter",
        },
    },
}


def _bounded_strength(value):
    """Forward uses clamp(raw, 0, 1); gradient passes straight to ``value`` (STE)."""
    bounded = value.clamp(0.0, 1.0)
    return value + (bounded - value).detach()


class LsHarmonicEncoder(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def build_harmonic_features(self, ls):
        if not isinstance(ls, torch.Tensor) or ls.ndim != 2:
            raise ValueError("ls must be a rank-2 tensor [batch, window].")
        if not torch.is_floating_point(ls):
            raise TypeError("ls must use a floating-point dtype.")
        radians = torch.deg2rad(ls)
        return torch.stack(
            (
                torch.sin(radians),
                torch.cos(radians),
                torch.sin(2 * radians),
                torch.cos(2 * radians),
            ),
            dim=-1,
        )

    def forward(self, ls):
        harmonics = self.build_harmonic_features(ls)
        harmonics = harmonics.to(dtype=self.layers[0].weight.dtype)
        return self.layers(harmonics)


class TopographyEncoder(nn.Module):
    ELEVATION_SCALE_METERS = 10000.0

    def __init__(self, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def scale_elevation(self, topography):
        return topography / self.ELEVATION_SCALE_METERS

    def forward(self, topography, output_size):
        topography = topography.to(dtype=self.layers[0].weight.dtype)
        encoded = self.layers(self.scale_elevation(topography))
        if encoded.shape[-2:] != output_size:
            encoded = torch.nn.functional.interpolate(
                encoded, size=output_size, mode="bilinear", align_corners=False
            )
        return encoded


class CompositionGate(nn.Module):
    """The original terrain-affine CNN gate, with a switchable output composition."""

    def __init__(
        self,
        channels,
        hidden_dim,
        initial_gate_strength,
        combine_mode,
        cond_dim=0,
        conditions="terrain+ls",
        ls_injection="late",
        dynamic_terrain=False,
    ):
        super().__init__()
        if conditions not in GATE_CONDITIONS:
            raise ValueError(f"conditions must be one of {list(GATE_CONDITIONS)}.")
        if ls_injection not in LS_INJECTIONS:
            raise ValueError(f"ls_injection must be one of {list(LS_INJECTIONS)}.")
        self.channels = channels
        self.hidden_dim = hidden_dim
        self.combine_mode = combine_mode
        self.cond_dim = int(cond_dim)
        self.conditions = conditions
        self.ls_injection = ls_injection
        self.dynamic_terrain = bool(dynamic_terrain)
        self.use_terrain = conditions in ("terrain+ls", "terrain")
        self.use_ls = conditions in ("terrain+ls", "ls")
        if self.dynamic_terrain:
            if not self.use_terrain:
                raise ValueError("dynamic_terrain requires terrain in gate conditions.")
            if self.ls_injection == "terrain":
                raise ValueError("dynamic_terrain requires ls_injection='late'.")
        if self.use_terrain:
            self.topography_encoder = TopographyEncoder(hidden_dim)
            if self.dynamic_terrain:
                # Design A: the terrain path modulates the *current* hidden state.
                # The static 1x1 convs can only produce a fixed per-cell affine map;
                # this path lets the gate depend jointly on (hidden, terrain), so a
                # slope can act differently in different dynamical regimes.
                self.dynamic_fuse = nn.Sequential(
                    nn.Conv2d(hidden_dim + channels, hidden_dim, kernel_size=3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(hidden_dim, 2 * channels, kernel_size=1),
                )
                nn.init.xavier_uniform_(self.dynamic_fuse[-1].weight, gain=0.01)
                nn.init.zeros_(self.dynamic_fuse[-1].bias)
            else:
                self.terrain_multiplier = nn.Conv2d(hidden_dim, channels, kernel_size=1)
                self.terrain_bias = nn.Conv2d(hidden_dim, channels, kernel_size=1)
        self.fusion_cnn = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        if self.cond_dim > 0:
            # 物理状态向量条件（如 50 hPa 最低温、涡旋指标），替代 ls 谐波编码
            self.cond_encoder = nn.Sequential(
                nn.Linear(self.cond_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        elif self.use_ls:
            self.ls_encoder = LsHarmonicEncoder(hidden_dim)
        self.ls_film = None
        if (
            self.use_terrain
            and (self.use_ls or self.cond_dim > 0)
            and self.ls_injection == "terrain"
        ):
            # FiLM on the encoded terrain feature: a(m), b(m) become a(m, Ls), b(m, Ls).
            self.ls_film = nn.Linear(hidden_dim, 2 * hidden_dim)
            nn.init.zeros_(self.ls_film.weight)
            nn.init.zeros_(self.ls_film.bias)
        self.output_projection = nn.Conv2d(hidden_dim, channels, kernel_size=1)
        self.gate_strength = nn.Parameter(torch.tensor(float(initial_gate_strength)))
        nn.init.xavier_uniform_(self.output_projection.weight, gain=0.01)
        nn.init.zeros_(self.output_projection.bias)

    def current_strength(self):
        return _bounded_strength(self.gate_strength)

    def gate_values(self, encoded, ls, topography, pool_ls=False):
        if not isinstance(encoded, torch.Tensor) or encoded.ndim != 5:
            raise ValueError(
                "encoded must have shape [batch, steps, channels, height, width]."
            )
        batch, steps, channels, height, width = encoded.shape
        if not 0 < channels <= self.channels:
            raise ValueError(f"encoded channels must be in [1, {self.channels}].")
        if not isinstance(ls, torch.Tensor):
            raise ValueError("ls must be a tensor.")
        if ls.shape[0] != batch:
            raise ValueError("ls must have the same batch size as encoded.")
        if self.cond_dim > 0:
            if ls.ndim != 3 or ls.shape[0] != batch or ls.shape[-1] != self.cond_dim:
                raise ValueError(
                    f"conditional input must have shape ({batch}, steps, {self.cond_dim})."
                )
            if not pool_ls and ls.shape[1] != steps:
                raise ValueError(
                    f"conditional input must cover {steps} steps, got {ls.shape[1]}."
                )
        else:
            if ls.ndim != 2:
                raise ValueError("ls must be a tensor with shape [batch, window].")
            if not pool_ls and tuple(ls.shape) != (batch, steps):
                raise ValueError(f"ls shape must be ({batch}, {steps}).")
        if not torch.is_floating_point(ls):
            raise ValueError("ls dtype must be floating point.")
        if ls.device != encoded.device:
            raise ValueError("encoded and ls device must match.")
        if not torch.isfinite(ls).all():
            raise ValueError("ls values must all be finite; NaN and Inf are invalid.")

        padded = torch.nn.functional.pad(
            encoded, (0, 0, 0, 0, 0, self.channels - channels)
        )
        if self.cond_dim > 0:
            seasonal = self.cond_encoder(ls.to(dtype=encoded.dtype))
        elif self.use_ls:
            seasonal = self.ls_encoder(ls).to(dtype=encoded.dtype)
        else:
            seasonal = None

        early = (
            self.ls_injection == "terrain"
            and self.use_terrain
            and seasonal is not None
        )
        if early:
            # FiLM on h_T: a(m, Ls) = W_a (h_T * (1 + gamma(Ls)) + beta(Ls)).
            if pool_ls:
                seasonal = seasonal.mean(dim=1, keepdim=True)
            film = self.ls_film(seasonal.to(dtype=self.ls_film.weight.dtype))
            gamma, beta = film.chunk(2, dim=-1)
            gamma = (0.5 * torch.tanh(gamma)).to(dtype=encoded.dtype)
            beta = (0.5 * torch.tanh(beta)).to(dtype=encoded.dtype)
            gamma = gamma.unsqueeze(-1).unsqueeze(-1)
            beta = beta.unsqueeze(-1).unsqueeze(-1)
            terrain = self.topography_encoder(topography, (height, width)).to(dtype=encoded.dtype)
            terrain = terrain.unsqueeze(1) * (1.0 + gamma) + beta
            terrain_steps = terrain.shape[1]
            terrain_flat = terrain.reshape(
                batch * terrain_steps, self.hidden_dim, height, width
            )
            multiplier = self.terrain_multiplier(terrain_flat).reshape(
                batch, terrain_steps, self.channels, height, width
            )
            bias = self.terrain_bias(terrain_flat).reshape(
                batch, terrain_steps, self.channels, height, width
            )
            fused = torch.nn.functional.gelu(multiplier * padded + bias)
            late_seasonal = None
        else:
            if self.use_terrain:
                terrain = self.topography_encoder(topography, (height, width)).to(dtype=encoded.dtype)
                if self.dynamic_terrain:
                    terrain = terrain.unsqueeze(1).expand(
                        batch, steps, self.hidden_dim, height, width
                    )
                    modulation = self.dynamic_fuse(
                        torch.cat([terrain, padded], dim=2).reshape(
                            batch * steps, self.hidden_dim + self.channels, height, width
                        )
                    )
                    multiplier, bias = modulation.chunk(2, dim=1)
                    multiplier = multiplier.reshape(
                        batch, steps, self.channels, height, width
                    )
                    bias = bias.reshape(batch, steps, self.channels, height, width)
                else:
                    multiplier = self.terrain_multiplier(terrain).unsqueeze(1)
                    bias = self.terrain_bias(terrain).unsqueeze(1)
                fused = torch.nn.functional.gelu(multiplier * padded + bias)
            else:
                # 删掉地形分支后，仍保留逐格点的 fusion CNN，只是不再由高程调制。
                fused = torch.nn.functional.gelu(padded)
            late_seasonal = seasonal
        dynamic = self.fusion_cnn(
            fused.reshape(batch * steps, self.channels, height, width)
        ).reshape(batch, steps, self.hidden_dim, height, width)
        if late_seasonal is not None:
            if pool_ls:
                late_seasonal = late_seasonal.mean(dim=1, keepdim=True)
            late_seasonal = late_seasonal.unsqueeze(-1).unsqueeze(-1)
            joint = torch.nn.functional.gelu(dynamic + late_seasonal)
        else:
            joint = torch.nn.functional.gelu(dynamic)
        gate = self.output_projection(
            joint.reshape(batch * steps, self.hidden_dim, height, width)
        ).reshape(batch, steps, self.channels, height, width)
        gate = torch.tanh(gate)
        return gate[:, :, :channels]

    def forward(self, encoded, ls, topography, pool_ls=False, strength=None):
        gate = self.gate_values(encoded, ls, topography, pool_ls=pool_ls)
        if strength is None:
            strength = self.current_strength()
        else:
            strength = _bounded_strength(strength)
        if self.combine_mode == "multiply":
            return encoded * (1.0 + strength * gate)
        return encoded + strength * gate


class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gates = nn.Conv2d(
            in_channels + hidden_dim,
            4 * hidden_dim,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x, hidden, cell):
        input_gate, forget_gate, output_gate, candidate = self.gates(
            torch.cat((x, hidden), dim=1)
        ).chunk(4, dim=1)
        cell = (
            torch.sigmoid(forget_gate) * cell
            + torch.sigmoid(input_gate) * torch.tanh(candidate)
        )
        hidden = torch.sigmoid(output_gate) * torch.tanh(cell)
        return hidden, cell


class ConvLSTMEncoder(nn.Module):
    def __init__(self, in_channels, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell = ConvLSTMCell(in_channels, hidden_dim)

    def forward(self, x):
        batch, steps, _, height, width = x.shape
        hidden = x.new_zeros(batch, self.hidden_dim, height, width)
        cell = x.new_zeros(batch, self.hidden_dim, height, width)
        outputs = []
        for step in range(steps):
            hidden, cell = self.cell(x[:, step], hidden, cell)
            outputs.append(hidden)
        return torch.stack(outputs, dim=1)


class SpatialEncoder(nn.Module):
    def __init__(self, in_channels, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, x):
        return self.layers(x)


class TemporalInceptionBlock(nn.Module):
    def __init__(self, channels, dropout):
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.branch_3x3 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels
        )
        self.branch_5x5 = nn.Conv2d(
            channels, channels, kernel_size=5, padding=2, groups=channels
        )
        self.merge = nn.Conv2d(2 * channels, channels, kernel_size=1)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x):
        normalized = self.norm(x)
        mixed = torch.cat(
            (self.branch_3x3(normalized), self.branch_5x5(normalized)), dim=1
        )
        return x + self.dropout(self.activation(self.merge(mixed)))


class TemporalTranslator(nn.Module):
    def __init__(self, window, horizon, spatial_hidden_dim, temporal_hidden_dim, num_blocks, dropout):
        super().__init__()
        self.horizon = horizon
        self.spatial_hidden_dim = spatial_hidden_dim
        self.input_projection = nn.Conv2d(
            window * spatial_hidden_dim, temporal_hidden_dim, kernel_size=1
        )
        self.blocks = nn.Sequential(
            *[TemporalInceptionBlock(temporal_hidden_dim, dropout) for _ in range(num_blocks)]
        )
        self.output_projection = nn.Conv2d(
            temporal_hidden_dim, horizon * spatial_hidden_dim, kernel_size=1
        )

    def forward(self, x):
        x = self.input_projection(x)
        x = self.blocks(x)
        return self.output_projection(x)


class CompositionGateTranslator(TemporalTranslator):
    def __init__(
        self,
        window,
        horizon,
        spatial_hidden_dim,
        temporal_hidden_dim,
        num_blocks,
        dropout,
        block_gate_mode="all",
    ):
        super().__init__(
            window, horizon, spatial_hidden_dim, temporal_hidden_dim, num_blocks, dropout
        )
        if block_gate_mode not in BLOCK_GATE_MODES:
            raise ValueError(f"block_gate_mode must be one of {list(BLOCK_GATE_MODES)}.")
        self.block_gate_mode = block_gate_mode

    def forward(self, x, ls, topography, owner, position):
        x = self.input_projection(x)
        for index, block in enumerate(self.blocks):
            x = block(x)
            should_gate = index < len(self.blocks) - 1 and (
                self.block_gate_mode == "all" or index == 0
            )
            if should_gate:
                x = owner._apply_gate(
                    x.unsqueeze(1), ls, topography, position, pool_ls=True
                ).squeeze(1)
        return self.output_projection(x)


class SpatialDecoder(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=3, padding=1),
        )

    def forward(self, x, output_size):
        x = self.layers(x)
        if x.shape[-2:] != output_size:
            x = torch.nn.functional.interpolate(
                x, size=output_size, mode="bilinear", align_corners=False
            )
        return x


class GateCompositionSimVP(nn.Module):
    def __init__(
        self,
        in_channels,
        window,
        horizon,
        convlstm_hidden_dim,
        spatial_hidden_dim,
        temporal_hidden_dim,
        num_temporal_blocks,
        dropout,
        gate_hidden_dim,
        initial_gate_strength,
        *,
        gate_positions,
        combine_mode,
        per_position_strength,
        per_step_calibration,
        use_convlstm=True,
        cond_dim=0,
        gate_conditions="terrain+ls",
        block_gate_mode="all",
        ls_injection="late",
        topography_source="input",
        dynamic_terrain=False,
        output_point_bias=False,
        height=36,
        width=72,
    ):
        super().__init__()
        if num_temporal_blocks < 2:
            raise ValueError("block gating requires num_temporal_blocks >= 2.")
        if combine_mode not in COMBINE_MODES:
            raise ValueError(f"combine_mode must be one of {list(COMBINE_MODES)}.")
        if gate_conditions not in GATE_CONDITIONS:
            raise ValueError(f"gate_conditions must be one of {list(GATE_CONDITIONS)}.")
        if block_gate_mode not in BLOCK_GATE_MODES:
            raise ValueError(f"block_gate_mode must be one of {list(BLOCK_GATE_MODES)}.")
        if ls_injection not in LS_INJECTIONS:
            raise ValueError(f"ls_injection must be one of {list(LS_INJECTIONS)}.")
        if topography_source not in TOPOGRAPHY_SOURCES:
            raise ValueError(f"topography_source must be one of {list(TOPOGRAPHY_SOURCES)}.")
        self.topography_source = topography_source
        if dynamic_terrain and gate_conditions not in ("terrain+ls", "terrain"):
            raise ValueError("dynamic_terrain requires terrain in gate_conditions.")
        self.dynamic_terrain = bool(dynamic_terrain)
        self.terrain_height = int(height)
        self.terrain_width = int(width)
        self.output_point_bias = bool(output_point_bias)
        if self.output_point_bias:
            self.output_bias = nn.Parameter(
                torch.zeros(1, 1, 1, self.terrain_height, self.terrain_width)
            )
        self.in_channels = in_channels
        self.window = window
        self.horizon = horizon
        self.spatial_hidden_dim = spatial_hidden_dim
        self.gate_positions = tuple(gate_positions)
        self.combine_mode = combine_mode
        self.gate_conditions = gate_conditions
        self.block_gate_mode = block_gate_mode
        self.ls_injection = ls_injection
        self.per_position_strength = bool(per_position_strength)
        self.per_step_calibration = bool(per_step_calibration)
        if self.per_position_strength and not self.gate_positions:
            raise ValueError("per_position_strength requires at least one gate position.")
        self.use_convlstm = bool(use_convlstm)
        if self.use_convlstm:
            self.convlstm = ConvLSTMEncoder(in_channels, convlstm_hidden_dim)
            encoder_in_channels = convlstm_hidden_dim
        else:
            if "enc_in" in self.gate_positions:
                raise ValueError("gate position 'enc_in' requires use_convlstm=True.")
            encoder_in_channels = in_channels
        self.spatial_encoder = SpatialEncoder(encoder_in_channels, spatial_hidden_dim)
        self.temporal_translator = CompositionGateTranslator(
            window,
            horizon,
            spatial_hidden_dim,
            temporal_hidden_dim,
            num_temporal_blocks,
            dropout,
            block_gate_mode=block_gate_mode,
        )
        self.spatial_decoder = SpatialDecoder(spatial_hidden_dim)
        if self.topography_source == "learnable":
            # A free per-grid-point code with no terrain information. It is the only
            # topographic input to the gate, so any skill it retains must come from
            # static spatial conditioning rather than from elevation structure.
            self.free_topography = nn.Parameter(
                torch.zeros(1, 1, self.terrain_height, self.terrain_width)
            )
        if self.gate_positions:
            gate_channels = max(in_channels, spatial_hidden_dim, temporal_hidden_dim)
            if "enc_in" in self.gate_positions:
                # This position receives the ConvLSTM hidden sequence.
                gate_channels = max(gate_channels, convlstm_hidden_dim)
            self.gate = CompositionGate(
                channels=gate_channels,
                hidden_dim=gate_hidden_dim,
                initial_gate_strength=initial_gate_strength,
                combine_mode=combine_mode,
                cond_dim=cond_dim,
                conditions=gate_conditions,
                ls_injection=ls_injection,
                dynamic_terrain=dynamic_terrain,
            )
            if self.per_position_strength:
                self.position_strength = nn.ParameterDict(
                    {
                        name: nn.Parameter(torch.tensor(float(initial_gate_strength)))
                        for name in self.gate_positions
                    }
                )
        if self.per_step_calibration:
            self.step_scale = nn.Parameter(torch.ones(horizon))
            self.step_bias = nn.Parameter(torch.zeros(horizon))

    def _apply_gate(self, tensor, ls, topography, position, pool_ls=False):
        if position not in self.gate_positions:
            return tensor
        strength = None
        if self.per_position_strength:
            strength = self.position_strength[position]
        return self.gate(tensor, ls, topography, pool_ls=pool_ls, strength=strength)

    @property
    def cond_dim(self) -> int:
        """条件输入通道数（FiLM 遗留接口）。

        P0 修复：paper_controls.PaperControlSimVP 在 share_gate_parameters=False 时会把
        self.gate 换成 self.gates（ModuleDict），此时 self.gate 不存在；原来的
        self.gate.cond_dim 会抛 AttributeError。这里退化为 0，对主模型数值完全不变。
        """
        gate = getattr(self, "gate", None)
        return int(getattr(gate, "cond_dim", 0))

    def _validate_inputs(self, x, ls, topography):
        if not isinstance(x, torch.Tensor) or x.ndim != 5:
            raise ValueError("x must have shape [batch, window, channels, height, width].")
        parameter = next(self.parameters())
        if not torch.is_floating_point(x) or x.dtype != parameter.dtype:
            raise ValueError("x and model parameters must use the same floating dtype.")
        if x.device != parameter.device:
            raise ValueError("x and model parameter device must match.")
        if not torch.isfinite(x).all():
            raise ValueError("x values must all be finite; NaN and Inf are invalid.")
        batch, window, channels, height, width = x.shape
        if batch <= 0 or height <= 0 or width <= 0:
            raise ValueError("x batch and spatial dimensions must be positive.")
        if window != self.window:
            raise ValueError(f"x window must be {self.window}, but received {window}.")
        if channels != self.in_channels:
            raise ValueError(f"x channels must be {self.in_channels}, but received {channels}.")
        if ls is None or not isinstance(ls, torch.Tensor):
            raise ValueError("ls must be a tensor.")
        if self.cond_dim > 0:
            if ls.ndim != 3 or tuple(ls.shape) != (batch, self.window, self.cond_dim):
                raise ValueError(
                    f"conditional input shape must be ({batch}, {self.window}, {self.cond_dim})."
                )
        else:
            if ls.ndim != 2 or tuple(ls.shape) != (batch, self.window):
                raise ValueError("ls must be a tensor with shape [batch, window].")
        if not torch.is_floating_point(ls):
            raise ValueError("ls dtype must be floating point.")
        if ls.device != x.device:
            raise ValueError("x and ls device must match.")
        if not torch.isfinite(ls).all():
            raise ValueError("ls values must all be finite; NaN and Inf are invalid.")
        if topography is None or not isinstance(topography, torch.Tensor) or topography.ndim != 4:
            raise ValueError("topography must have shape [batch, 1, height, width].")
        if tuple(topography.shape) != (batch, 1, height, width):
            raise ValueError(f"topography shape must be ({batch}, 1, {height}, {width}).")
        if not torch.is_floating_point(topography):
            raise ValueError("topography dtype must be floating point.")
        if topography.device != x.device:
            raise ValueError("x and topography device must match.")
        if not torch.isfinite(topography).all():
            raise ValueError("topography values must all be finite; NaN and Inf are invalid.")

    def forward(self, x, ls, topography):
        self._validate_inputs(x, ls, topography)
        batch, window, _, height, width = x.shape
        if self.topography_source == "learnable":
            # The gate normalizes its terrain input in metres by 1e4, so the free
            # code is kept in normalized units and multiplied back here. With
            # zero initialization the gate starts from the no-terrain solution
            # and is free to learn any static spatial map.
            topography = (self.free_topography * 1e4).to(
                device=x.device, dtype=x.dtype
            ).expand(batch, 1, height, width)
        x = self._apply_gate(x, ls, topography, "input")
        if self.use_convlstm:
            recurrent = self.convlstm(x)
            recurrent = self._apply_gate(recurrent, ls, topography, "enc_in")
        else:
            recurrent = x
        encoded = self.spatial_encoder(
            recurrent.reshape(batch * window, recurrent.shape[2], height, width)
        )
        encoded_height, encoded_width = encoded.shape[-2:]
        encoded = encoded.reshape(
            batch, window, self.spatial_hidden_dim, encoded_height, encoded_width
        )
        encoded = self._apply_gate(encoded, ls, topography, "enc_out")
        encoded = encoded.reshape(
            batch, window * self.spatial_hidden_dim, encoded_height, encoded_width
        )
        translated = self.temporal_translator(encoded, ls, topography, self, "block")
        translated = translated.reshape(
            batch, self.horizon, self.spatial_hidden_dim, encoded_height, encoded_width
        )
        translated = self._apply_gate(translated, ls, topography, "dec_in", pool_ls=True)
        decoded = self.spatial_decoder(
            translated.reshape(
                batch * self.horizon, self.spatial_hidden_dim, encoded_height, encoded_width
            ),
            (height, width),
        )
        prediction = decoded.reshape(batch, self.horizon, 1, height, width)
        prediction = self._apply_gate(prediction, ls, topography, "dec_out", pool_ls=True)
        if self.output_point_bias:
            prediction = prediction + self.output_bias
        if self.per_step_calibration:
            prediction = (
                prediction * self.step_scale.view(1, self.horizon, 1, 1, 1)
                + self.step_bias.view(1, self.horizon, 1, 1, 1)
            )
        return prediction


def _positive_int(config, key):
    value = config[key]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer.")
    return value


def _parse_positions(value):
    if value is None:
        return tuple()
    if not isinstance(value, str):
        raise ValueError("gate_positions must be a comma separated string.")
    names = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(names) - set(POSITION_NAMES))
    if unknown:
        raise ValueError(f"unknown gate positions: {unknown}; allowed: {list(POSITION_NAMES)}")
    return tuple(dict.fromkeys(names))


def _parse_choice(key, value, choices):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{key} must be one of {list(choices)}, got {value!r}")
    return value


def build_model(config):
    values = dict(config)
    for key, schema in MODEL_SPEC["parameters"].items():
        value = values.setdefault(key, schema["default"])
        if schema["type"] == "int":
            valid_type = isinstance(value, int) and not isinstance(value, bool)
        elif schema["type"] == "float":
            valid_type = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif schema["type"] == "bool":
            valid_type = isinstance(value, bool)
        else:
            valid_type = isinstance(value, str)
        if not valid_type:
            raise ValueError(f"{key} must be {schema['type']}.")
        if schema["type"] in ("int", "float") and not schema["min"] <= value <= schema["max"]:
            raise ValueError(f"{key} must be in [{schema['min']}, {schema['max']}].")
    positions = _parse_positions(values["gate_positions"])
    combine_mode = _parse_choice("combine_mode", values["combine_mode"], COMBINE_MODES)
    gate_conditions = _parse_choice(
        "gate_conditions", values["gate_conditions"], GATE_CONDITIONS
    )
    block_gate_mode = _parse_choice(
        "block_gate_mode", values["block_gate_mode"], BLOCK_GATE_MODES
    )
    ls_injection = _parse_choice(
        "ls_injection", values["ls_injection"], LS_INJECTIONS
    )
    topography_source = _parse_choice(
        "topography_source", values["topography_source"], TOPOGRAPHY_SOURCES
    )
    return GateCompositionSimVP(
        in_channels=_positive_int(values, "in_channels"),
        window=_positive_int(values, "window"),
        horizon=_positive_int(values, "horizon"),
        convlstm_hidden_dim=values["convlstm_hidden_dim"],
        spatial_hidden_dim=values["spatial_hidden_dim"],
        temporal_hidden_dim=values["temporal_hidden_dim"],
        num_temporal_blocks=values["num_temporal_blocks"],
        dropout=float(values["dropout"]),
        gate_hidden_dim=values["gate_hidden_dim"],
        initial_gate_strength=float(values["initial_gate_strength"]),
        gate_positions=positions,
        combine_mode=combine_mode,
        per_position_strength=bool(values["per_position_strength"]),
        per_step_calibration=bool(values["per_step_calibration"]),
        use_convlstm=bool(values["use_convlstm"]),
        cond_dim=int(values.get("cond_dim", 0)),
        gate_conditions=gate_conditions,
        block_gate_mode=block_gate_mode,
        ls_injection=ls_injection,
        topography_source=topography_source,
        dynamic_terrain=bool(values["dynamic_terrain"]),
        output_point_bias=bool(values["output_point_bias"]),
        height=int(values.get("height", 36)),
        width=int(values.get("width", 72)),
    )
