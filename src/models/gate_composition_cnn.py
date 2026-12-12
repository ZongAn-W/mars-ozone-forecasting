"""ConvLSTM--SimVP model with a shared seasonal--topographic gate."""

import torch
from torch import nn
from torch.nn import functional as F


MODEL_CONFIG = {
    "convlstm_hidden_dim": 16,
    "spatial_hidden_dim": 64,
    "temporal_hidden_dim": 128,
    "num_temporal_blocks": 2,
    "dropout": 0.1,
    "gate_hidden_dim": 32,
    "initial_gate_strength": 1.0,
}


def _bounded_strength(value):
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

    def forward(self, ls):
        radians = torch.deg2rad(ls)
        harmonics = torch.stack(
            (
                torch.sin(radians),
                torch.cos(radians),
                torch.sin(2 * radians),
                torch.cos(2 * radians),
            ),
            dim=-1,
        )
        return self.layers(harmonics.to(dtype=self.layers[0].weight.dtype))


class TopographyEncoder(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, topography, output_size):
        topography = topography.to(dtype=self.layers[0].weight.dtype) / 10000.0
        encoded = self.layers(topography)
        if encoded.shape[-2:] != output_size:
            encoded = F.interpolate(
                encoded, size=output_size, mode="bilinear", align_corners=False
            )
        return encoded


class CompositionGate(nn.Module):
    """One additive gate shared by the three locations in the backbone."""

    def __init__(self, channels, hidden_dim, initial_strength):
        super().__init__()
        self.channels = channels
        self.hidden_dim = hidden_dim
        self.topography_encoder = TopographyEncoder(hidden_dim)
        self.terrain_multiplier = nn.Conv2d(hidden_dim, channels, kernel_size=1)
        self.terrain_bias = nn.Conv2d(hidden_dim, channels, kernel_size=1)
        self.fusion_cnn = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.ls_encoder = LsHarmonicEncoder(hidden_dim)
        self.output_projection = nn.Conv2d(hidden_dim, channels, kernel_size=1)
        self.gate_strength = nn.Parameter(torch.tensor(float(initial_strength)))
        nn.init.xavier_uniform_(self.output_projection.weight, gain=0.01)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, features, ls, topography, pool_ls=False):
        batch, steps, channels, height, width = features.shape
        padded = F.pad(features, (0, 0, 0, 0, 0, self.channels - channels))

        seasonal = self.ls_encoder(ls).to(dtype=features.dtype)
        if pool_ls:
            seasonal = seasonal.mean(dim=1, keepdim=True)

        terrain = self.topography_encoder(topography, (height, width)).to(
            dtype=features.dtype
        )
        multiplier = self.terrain_multiplier(terrain).unsqueeze(1)
        bias = self.terrain_bias(terrain).unsqueeze(1)
        conditioned = F.gelu(multiplier * padded + bias)
        dynamic = self.fusion_cnn(
            conditioned.reshape(batch * steps, self.channels, height, width)
        ).reshape(batch, steps, self.hidden_dim, height, width)
        joint = F.gelu(dynamic + seasonal.unsqueeze(-1).unsqueeze(-1))
        gate = self.output_projection(
            joint.reshape(batch * steps, self.hidden_dim, height, width)
        ).reshape(batch, steps, self.channels, height, width)
        gate = torch.tanh(gate[:, :, :channels])
        return features + _bounded_strength(self.gate_strength) * gate


class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gates = nn.Conv2d(
            in_channels + hidden_dim, 4 * hidden_dim, kernel_size=3, padding=1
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
    def __init__(self, window, horizon, spatial_dim, temporal_dim, dropout):
        super().__init__()
        self.input_projection = nn.Conv2d(window * spatial_dim, temporal_dim, 1)
        self.blocks = nn.Sequential(
            TemporalInceptionBlock(temporal_dim, dropout),
            TemporalInceptionBlock(temporal_dim, dropout),
        )
        self.output_projection = nn.Conv2d(temporal_dim, horizon * spatial_dim, 1)

    def forward(self, features, ls, topography, shared_gate):
        x = self.input_projection(features)
        for index, block in enumerate(self.blocks):
            x = block(x)
            if index == 0:
                x = shared_gate(x.unsqueeze(1), ls, topography, pool_ls=True).squeeze(1)
        return self.output_projection(x)


class SpatialDecoder(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, hidden_dim, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=3, padding=1),
        )

    def forward(self, x, output_size):
        x = self.layers(x)
        if x.shape[-2:] != output_size:
            x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return x


class GateCompositionSimVP(nn.Module):
    def __init__(self, in_channels=5, window=20, horizon=20, height=36, width=72):
        super().__init__()
        self.in_channels = in_channels
        self.window = window
        self.horizon = horizon
        self.height = height
        self.width = width
        self.convlstm = ConvLSTMEncoder(
            in_channels, MODEL_CONFIG["convlstm_hidden_dim"]
        )
        self.spatial_encoder = SpatialEncoder(
            MODEL_CONFIG["convlstm_hidden_dim"], MODEL_CONFIG["spatial_hidden_dim"]
        )
        self.temporal_translator = TemporalTranslator(
            window,
            horizon,
            MODEL_CONFIG["spatial_hidden_dim"],
            MODEL_CONFIG["temporal_hidden_dim"],
            MODEL_CONFIG["dropout"],
        )
        self.spatial_decoder = SpatialDecoder(MODEL_CONFIG["spatial_hidden_dim"])
        gate_channels = max(
            in_channels,
            MODEL_CONFIG["spatial_hidden_dim"],
            MODEL_CONFIG["temporal_hidden_dim"],
        )
        self.gate = CompositionGate(
            gate_channels,
            MODEL_CONFIG["gate_hidden_dim"],
            MODEL_CONFIG["initial_gate_strength"],
        )

    def forward(self, x, ls, topography):
        if x.ndim != 5:
            raise ValueError("x must have shape [batch, window, channels, height, width].")
        batch, window, channels, height, width = x.shape
        if (window, channels, height, width) != (
            self.window,
            self.in_channels,
            self.height,
            self.width,
        ):
            raise ValueError("x shape does not match the configured model dimensions.")
        if ls.shape != (batch, window):
            raise ValueError("ls must have shape [batch, window].")
        if topography.shape != (batch, 1, height, width):
            raise ValueError("topography must have shape [batch, 1, height, width].")
        if not torch.isfinite(x).all() or not torch.isfinite(ls).all() or not torch.isfinite(topography).all():
            raise ValueError("model inputs must contain only finite values.")

        recurrent = self.convlstm(x)
        encoded = self.spatial_encoder(
            recurrent.reshape(batch * window, recurrent.shape[2], height, width)
        )
        encoded_height, encoded_width = encoded.shape[-2:]
        encoded = encoded.reshape(
            batch, window, MODEL_CONFIG["spatial_hidden_dim"], encoded_height, encoded_width
        )
        encoded = self.gate(encoded, ls, topography)
        translated = self.temporal_translator(
            encoded.reshape(batch, -1, encoded_height, encoded_width),
            ls,
            topography,
            self.gate,
        )
        translated = translated.reshape(
            batch,
            self.horizon,
            MODEL_CONFIG["spatial_hidden_dim"],
            encoded_height,
            encoded_width,
        )
        translated = self.gate(translated, ls, topography, pool_ls=True)
        prediction = self.spatial_decoder(
            translated.reshape(
                batch * self.horizon,
                MODEL_CONFIG["spatial_hidden_dim"],
                encoded_height,
                encoded_width,
            ),
            (height, width),
        )
        return prediction.reshape(batch, self.horizon, 1, height, width)


def build_model(config):
    return GateCompositionSimVP(
        in_channels=int(config.get("in_channels", 5)),
        window=int(config.get("window", 20)),
        horizon=int(config.get("horizon", 20)),
        height=int(config.get("height", 36)),
        width=int(config.get("width", 72)),
    )
