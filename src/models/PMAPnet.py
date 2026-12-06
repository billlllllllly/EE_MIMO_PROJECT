"""Neural regressors for the local bit LLRs in PMAP-Net."""

from collections.abc import Sequence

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


class PMAPNet(nn.Module):
    """One independently parameterized regressor per QR row.

    Supply one prepared feature tensor per row, in order from the first row
    (all streams) to the last (one stream). Outputs follow the same order.
    Each row has its own weights and applies the same hidden multipliers
    to its own input feature count.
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

        self.layer_networks = nn.ModuleList(
            PMAP_layer(streams, modulation_order, hidden=widths)
            for streams, widths in zip(remaining_streams, widths_by_row)
        )

    def forward(self, features_by_row: Sequence[Tensor]) -> tuple[Tensor, ...]:
        if len(features_by_row) != len(self.layer_networks):
            raise ValueError("Supply one feature tensor per QR row.")
        return tuple(
            network(features)
            for network, features in zip(self.layer_networks, features_by_row)
        )
