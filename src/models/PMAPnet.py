"""Neural regressors for the local bit LLRs in PMAP-Net."""

from collections.abc import Sequence

import torch
from torch import Tensor
from torch import nn


def _row_input_size(remaining_streams: int, modulation_order: int) -> int:
    return 2 * (remaining_streams * modulation_order + 1)


class PMAP_layer(nn.Module):
    """Fully connected network for one row of the QR-transformed system.

    For a row with J remaining streams and an M-point constellation, the
    input is the 2*(J*M+1) real features of Eq. (32). In order, the complex
    entries are z_k followed by each remaining R coefficient multiplied by
    every constellation point. Pack all real parts, then all imaginary parts.

    The output has J*log2(M) local bit LLRs, ordered by stream and then by bit,
    with the convention log(P(bit=0) / P(bit=1)).
    """

    def __init__(
        self,
        remaining_streams: int,
        modulation_order: int,
        *,
        hidden: Sequence[int],
    ) -> None:
        super().__init__()
        if remaining_streams < 1:
            raise ValueError("remaining_streams must be positive.")
        if modulation_order < 2 or modulation_order & (modulation_order - 1):
            raise ValueError("modulation_order must be a power of two of at least 2.")
        if not hidden or any(type(width) is not int or width < 1 for width in hidden):
            raise ValueError("hidden must contain one or more positive integer widths.")

        bits_per_symbol = modulation_order.bit_length() - 1
        self.input_size = _row_input_size(remaining_streams, modulation_order)
        self.output_size = remaining_streams * bits_per_symbol

        layers: list[nn.Module] = []
        input_size = self.input_size
        for width in hidden:
            layers.extend([nn.Linear(input_size, width), nn.ReLU()])
            input_size = width
        layers.append(nn.Linear(input_size, self.output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, features: Tensor) -> Tensor:
        return self.network(features)


class NoiseScaling(nn.Module):
    """Divide each sample's features by sqrt(N0).

    Every feature is linear in z or R, so this equals dividing z and R by sqrt(N0).
    The local LLRs then depend only on the scaled features.
    """

    def forward(self, features: Tensor, sqrt_n0: Tensor) -> Tensor:
        return features / sqrt_n0.to(features).reshape(-1, 1)


class PMAPNet(nn.Module):
    """One independently parameterized regressor per QR row.

    Supply one prepared feature tensor per row, in order from the first row
    (all streams) to the last (one stream). Outputs follow the same order.
    Each row has its own weights and applies the same hidden multipliers
    to its own input feature count.

    With scale_by_noise, a first layer divides the features by sqrt(N0), given
    as one value per sample or a single value for all samples.
    """

    def __init__(
        self,
        num_tx: int,
        modulation_order: int,
        *,
        hidden_multipliers: Sequence[int] | None = None,
        hidden: Sequence[int] | None = None,
        hidden_layers: int | None = None,
        hidden_width_multiplier: int = 1,
        scale_by_noise: bool = False,
    ) -> None:
        super().__init__()
        if num_tx < 1:
            raise ValueError("num_tx must be positive.")

        remaining_streams = range(num_tx, 0, -1)
        legacy_depth = hidden_layers is not None or hidden_width_multiplier != 1
        if hidden_multipliers is not None:
            if hidden is not None or legacy_depth:
                raise ValueError("Use hidden_multipliers without legacy architecture arguments.")
            if not hidden_multipliers or any(
                type(multiplier) is not int or multiplier < 1 for multiplier in hidden_multipliers
            ):
                raise ValueError("hidden_multipliers must contain one or more positive integers.")
            widths_by_row = [
                [
                    _row_input_size(streams, modulation_order) * multiplier
                    for multiplier in hidden_multipliers
                ]
                for streams in remaining_streams
            ]
        elif hidden is not None:
            # Earlier list-based checkpoints stored absolute hidden widths.
            if legacy_depth:
                raise ValueError("Use hidden without legacy depth arguments.")
            widths_by_row = [hidden] * num_tx
        else:
            # Older checkpoints stored depth and a multiplier for each row's Table III width.
            if hidden_layers is None or hidden_layers < 1 or hidden_width_multiplier < 1:
                raise ValueError("Provide hidden_multipliers or a valid legacy checkpoint configuration.")
            widths_by_row = [
                [(streams * modulation_order + 1) * hidden_width_multiplier] * hidden_layers
                for streams in remaining_streams
            ]

        # Checkpoints from before this layer do not set scale_by_noise and stay unscaled.
        self.noise_scaling = NoiseScaling() if scale_by_noise else None
        self.layer_networks = nn.ModuleList(
            PMAP_layer(streams, modulation_order, hidden=widths)
            for streams, widths in zip(remaining_streams, widths_by_row)
        )

    def forward(self, features_by_row: Sequence[Tensor], sqrt_n0: Tensor | None = None) -> tuple[Tensor, ...]:
        if len(features_by_row) != len(self.layer_networks):
            raise ValueError("Supply one feature tensor per QR row.")
        if self.noise_scaling is not None:
            if sqrt_n0 is None:
                raise ValueError("This network needs sqrt(N0) to scale its inputs.")
            features_by_row = [self.noise_scaling(features, sqrt_n0) for features in features_by_row]
        return tuple(
            network(features)
            for network, features in zip(self.layer_networks, features_by_row)
        )

class PMAPNetDetector:
    """Trained PMAP-Net with the same interface as the other detectors."""

    def __init__(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.network = PMAPNet(**checkpoint["model_kwargs"])
        self.network.load_state_dict(checkpoint["model_state_dict"])
        self.network.eval()
        self.trained_symbols = checkpoint["constellation"]
        self.trained_bits = checkpoint["bit_labels"]
        self.sqrt_n0 = None

    def updatePossibleTXSymbols(self, symbols, bits):
        # The checkpoint may order and label the same points differently.
        distance = (self.trained_symbols[:, None] - symbols.cpu()).abs()
        if distance.shape[0] != distance.shape[1] or distance.amin(dim=1).max() > 1e-4:
            raise ValueError("The checkpoint was trained on a different constellation.")
        self.output_bits = bits.cpu()[distance.argmin(dim=1)]

    def updateCSI(self, csi):
        self.Q, self.R = torch.linalg.qr(csi.to(torch.complex128))
        self.network.to(csi.device)

    def updateNoiseVar(self, noiseVar):
        self.sqrt_n0 = torch.tensor(float(noiseVar)).sqrt()

    def _features(self, z, row):
        """Eq. (32): z_k and R * constellation, real parts then imaginary parts."""
        products = (self.R[row, row:, None] * self.trained_symbols.to(z.device)).flatten()
        values = torch.cat((z[:, row, None], products.expand(len(z), -1)), dim=1)
        return torch.cat((values.real, values.imag), dim=1).float()

    @torch.no_grad()
    def detectSequence(self, received):
        """Return hard bits with shape (N_tx, N_samples, B)."""
        z = received.to(self.Q.dtype) @ self.Q.conj()
        num_samples, num_tx = z.shape
        bits_per_symbol = self.trained_bits.shape[1]

        llrs = torch.zeros(num_samples, num_tx, bits_per_symbol, device=z.device)
        local_llrs = self.network([self._features(z, row) for row in range(num_tx)], self.sqrt_n0)
        for row, local in enumerate(local_llrs):
            llrs[:, row:] += local.reshape(num_samples, num_tx - row, bits_per_symbol)

        # Trained bit labels -> constellation index -> bit labels of this simulation.
        detected = (llrs < 0).long().cpu()
        index = (detected[:, :, None] == self.trained_bits).all(dim=-1).long().argmax(dim=-1)
        return self.output_bits[index].transpose(0, 1).to(z.device)
