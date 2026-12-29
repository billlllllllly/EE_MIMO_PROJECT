"""Train PMAP-Net on saved z, R, and local bit LLRs from Partial MAP.

Run from the project root as python -m src.models.train_pmapnet. On a local
computer, use train_pmapnet_local.ipynb or pass --output-dir. In Colab, mount
Google Drive before running with the default output path.
"""

import argparse
import io
import math
import re
import zipfile
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import binary_cross_entropy_with_logits, mse_loss

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .. import utils
    from .PMAPnet import PMAPNet
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import utils
    from PMAPnet import PMAPNet


DEFAULT_OUTPUT_DIR = Path("/content/drive/MyDrive/EE_MIMO_PROJECT/02_colab_output/")


def constellation_for(modulation: str, mapping: str = "project") -> tuple[Tensor, Tensor]:
    """Return the points and bit labels used by the simulation that logged the data.

    "project" matches rayleigh.ipynb and "sionna" matches the Sionna mapper in
    new_rayleigh.ipynb. The two assign different bits to the same points.
    """
    if modulation == "bpsk":
        points, scale = [-1, 1], 1 if mapping == "sionna" else math.sqrt(2)
        labels = [[1], [0]] if mapping == "sionna" else [[0], [1]]
    else:
        points, scale = [-1 - 1j, -1 + 1j, 1 + 1j, 1 - 1j], math.sqrt(2)
        labels = [[1, 1], [1, 0], [0, 0], [0, 1]] if mapping == "sionna" else [[0, 0], [1, 0], [1, 1], [0, 1]]
    constellation = torch.tensor(points, dtype=torch.complex128) / scale
    bit_labels = torch.tensor(labels, dtype=torch.long)
    return constellation, bit_labels


def pack_features(z: Tensor, r_row: Tensor, constellation: Tensor) -> Tensor:
    """Build Eq. (32) features with all real parts followed by all imaginary parts."""
    products = (r_row.unsqueeze(-1) * constellation).flatten(start_dim=-2)
    products = products.expand(*z.shape, products.shape[-1])
    values = torch.cat((z.unsqueeze(-1), products), dim=-1)
    return torch.cat((values.real, values.imag), dim=-1).float()


def resolve_layer_data(path: Path, num_tx: int) -> Path:
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"Could not find saved Partial MAP training data at {path}.")

    layer_files = [f"layer_{row}.csv" for row in range(num_tx)]
    missing = [name for name in layer_files if not (path / name).is_file()]
    if not missing:
        return path

    archive = path / "rayleigh_pmap_layers.zip"
    if archive.is_file():
        return archive
    raise FileNotFoundError(
        f"Missing {', '.join(missing)} in {path}. "
        "Provide the layer CSV files or rayleigh_pmap_layers.zip."
    )


def snr_from_path(path: Path) -> float | None:
    """Read the SNR from a folder named like 5dB, or from the folder holding a CSV archive."""
    folder = path.parent if path.suffix == ".zip" else path
    match = re.fullmatch(r"(-?\d+(?:\.\d+)?)dB", folder.resolve().name, re.IGNORECASE)
    return float(match[1]) if match else None


def layer_columns(layer: int, num_tx: int, bits_per_symbol: int) -> tuple[list[str], list[str]]:
    """Return the input and target column names of one Partial MAP layer CSV."""
    inputs = [f"z{layer}_re", f"z{layer}_im"]
    for tx in range(layer, num_tx):
        inputs.extend([f"r{layer}{tx}_re", f"r{layer}{tx}_im"])
    targets = [f"llr_tx{tx}_bit{bit}" for tx in range(layer, num_tx) for bit in range(bits_per_symbol)]
    return inputs, targets


def read_source(path: Path, num_tx: int, bits_per_symbol: int, sample_count: int, seed: int) -> list[np.ndarray]:
    """Read the same randomly selected rows from every layer CSV of one data source."""
    with ExitStack() as stack:
        archive = None if path.is_dir() else stack.enter_context(zipfile.ZipFile(path))

        def open_layer(layer: int):
            name = f"layer_{layer}.csv"
            if archive is None:
                return (path / name).open(encoding="utf-8")
            if name not in archive.namelist():
                raise ValueError(f"{path} is missing {name} at the archive root.")
            return io.TextIOWrapper(archive.open(name), encoding="utf-8")

        with open_layer(0) as stream:
            next(stream, None)
            row_count = sum(1 for _ in stream)
        if row_count < sample_count:
            raise ValueError(
                f"{path} contains {row_count:,} data rows. At least {sample_count:,} are required."
            )

        indices = np.random.default_rng(seed).choice(row_count, size=sample_count, replace=False)
        indices.sort()
        values_by_layer = []
        for layer in range(num_tx):
            name = f"{path / f'layer_{layer}.csv'}"
            inputs, targets = layer_columns(layer, num_tx, bits_per_symbol)
            header = inputs + targets
            values = np.empty((sample_count, len(header)), dtype=np.float32)

            selected = seen = 0
            with open_layer(layer) as stream:
                if next(stream, "").strip().split(",") != header:
                    raise ValueError(f"{name} has an unexpected Partial MAP header.")
                # Parse only the selected rows, since the files can hold millions.
                for seen, line in enumerate(stream, start=1):
                    if selected < sample_count and seen - 1 == indices[selected]:
                        fields = line.split(",")
                        if len(fields) != len(header):
                            raise ValueError(f"{name} has an invalid data row {seen}.")
                        try:
                            values[selected] = fields
                        except ValueError as exc:
                            raise ValueError(f"{name} has a non-numeric value in data row {seen}.") from exc
                        selected += 1

            if seen != row_count:
                raise ValueError(
                    f"{name} has {seen:,} data rows but layer_0.csv has {row_count:,}. "
                    "Check that the simulation has finished writing it."
                )
            if not np.isfinite(values).all():
                raise ValueError(f"{name} has a non-finite feature or LLR.")
            values_by_layer.append(values)
    return values_by_layer


def load_layer_data(
    paths: Sequence[Path],
    noise_vars: Sequence[float],
    num_tx: int,
    constellation: Tensor,
    sample_count: int,
    seed: int,
    device: torch.device,
) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...], Tensor, np.ndarray]:
    """Combine an equal share of sample_count rows from every data source.

    z and R stay as logged. sqrt(N0) is returned per vector for the network's scaling layer.
    """
    bits_per_symbol = len(constellation).bit_length() - 1
    constellation = constellation.to(device)

    share, remainder = divmod(sample_count, len(paths))
    sources, noise_stds = [], []
    for i, path in enumerate(paths):
        count = share + (i < remainder)
        print(f"Loading {count:,} vectors from {path} (N0 = {noise_vars[i]:.4g})", flush=True)
        sources.append(read_source(path, num_tx, bits_per_symbol, count, seed + i))
        noise_stds.append(np.full(count, math.sqrt(noise_vars[i]), dtype=np.float32))
    sqrt_n0 = torch.from_numpy(np.concatenate(noise_stds)).to(device)

    channel_rows, features_by_row, targets_by_row = [], [], []
    for layer, parts in enumerate(zip(*sources)):
        values = np.concatenate(parts)
        input_count = len(layer_columns(layer, num_tx, bits_per_symbol)[0])
        channel_rows.append(values[:, 2:input_count])
        pairs = torch.from_numpy(values[:, :input_count]).reshape(sample_count, -1, 2)
        complex_inputs = torch.complex(pairs[..., 0], pairs[..., 1]).to(device)
        features_by_row.append(pack_features(complex_inputs[:, 0], complex_inputs[:, 1:], constellation))
        targets_by_row.append(torch.from_numpy(values[:, input_count:]).to(device))

    # All transmissions for a channel share its saved triangular R matrix, including
    # those logged at another SNR, so a channel never spans two splits.
    _, channel_ids = np.unique(np.concatenate(channel_rows, axis=1), axis=0, return_inverse=True)
    return tuple(features_by_row), tuple(targets_by_row), sqrt_n0, channel_ids.reshape(-1)


def split_events(channel_ids, args, device):
    rng = np.random.default_rng(args.seed)
    n = len(channel_ids)
    groups, group_index, counts = np.unique(channel_ids, return_inverse=True, return_counts=True)
    channel_ids = group_index.reshape(-1)
    if len(groups) < 2:
        raise ValueError("Unseen-CSI testing requires at least two distinct saved R matrices. "
                         "Select more vectors or generate data with additional channels.")
    groups = rng.permutation(len(groups))
    if len(groups) == 2:
        # Reserve one whole channel for testing. The other must support both remaining splits.
        candidates = [group for group in groups if n - counts[group] >= 2]
        test_group = min(candidates, key=lambda group: abs(counts[group] - n * args.test_fraction))
        test = np.flatnonzero(channel_ids == test_group)
        remaining = rng.permutation(np.flatnonzero(channel_ids != test_group))
        val_count = min(len(remaining) - 1, max(1, round(n * args.validation_fraction)))
        val, train = np.split(remaining, [val_count])
        parts = [train, val, test]
        split_unit = "test by channel; training/validation by event"
    else:
        cumulative = counts[groups].cumsum()
        # Choose the nearest whole-channel boundaries and keep each split nonempty.
        test_end = int(np.abs(cumulative[:-2] - n * args.test_fraction).argmin()) + 1
        validation_target = cumulative[test_end - 1] + n * args.validation_fraction
        val_end = test_end + int(np.abs(cumulative[test_end:-1] - validation_target).argmin()) + 1
        test_mask = np.isin(channel_ids, groups[:test_end])
        val_mask = np.isin(channel_ids, groups[test_end:val_end])
        parts = [np.flatnonzero(mask) for mask in (~(test_mask | val_mask), val_mask, test_mask)]
        split_unit = "channel"

    train, val, test = parts
    if np.intersect1d(channel_ids[test], channel_ids[np.concatenate((train, val))]).size:
        raise RuntimeError("Test CSI overlaps training or validation CSI.")
    return tuple(torch.as_tensor(part, device=device) for part in parts), split_unit


def batch_losses(model, features, targets, sqrt_n0, indices, loss):
    """Return each QR row's loss against the Partial MAP LLRs.

    "bce" compares bit probabilities. LLRs are log(P(bit=0) / P(bit=1)), so
    sigmoid(LLR) is P(bit=0). The loss applies the sigmoid to the predictions,
    which remain LLRs. "mse" compares the LLRs themselves.
    """
    predictions = model(tuple(field[indices] for field in features), sqrt_n0[indices])
    if loss == "mse":
        return torch.stack([
            mse_loss(prediction, target[indices]) for prediction, target in zip(predictions, targets)
        ])
    return torch.stack([
        binary_cross_entropy_with_logits(prediction, torch.sigmoid(target[indices]))
        for prediction, target in zip(predictions, targets)
    ])


@torch.inference_mode()
def evaluate(model, features, targets, sqrt_n0, indices, batch_size, loss):
    model.eval()
    totals = torch.zeros(len(targets), device=indices.device)
    for batch in indices.split(batch_size):
        totals.add_(batch_losses(model, features, targets, sqrt_n0, batch, loss), alpha=len(batch))
    return (totals / len(indices)).tolist()


def fit(model, features, targets, sqrt_n0, train_indices, validation_indices, args, generator):
    """Fit the independent QR-row predictors on the sample-weighted loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    # The paper's implementation section gives this exponential decay.
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: 0.97 ** (step / 500)
    )
    device = features[0].device
    sample_count = len(train_indices)
    history = []
    validation_history = []
    epoch_weights = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = torch.zeros(args.num_tx, device=device)
        shuffled = torch.randperm(sample_count, device=device, generator=generator)
        for indices in train_indices[shuffled].split(args.batch_size):
            losses = batch_losses(model, features, targets, sqrt_n0, indices, args.loss)
            optimizer.zero_grad(set_to_none=True)
            losses.sum().backward()
            optimizer.step()
            scheduler.step()
            totals.add_(losses.detach(), alpha=len(indices))

        row_losses = (totals / sample_count).tolist()
        validation_losses = evaluate(model, features, targets, sqrt_n0, validation_indices, args.batch_size, args.loss)
        if not all(map(math.isfinite, row_losses + validation_losses)):
            raise RuntimeError(f"Non-finite loss at epoch {epoch}.")
        history.append(row_losses)
        validation_history.append(validation_losses)
        # Keep weights in CPU memory so all test evaluation can wait until after fitting.
        epoch_weights.append({name: value.to("cpu", copy=True)
                              for name, value in model.state_dict().items()})
        summary = ", ".join(
            f"row {row} train loss {train:.5g} / validation loss {val:.5g}"
            for row, (train, val) in enumerate(zip(row_losses, validation_losses), 1)
        )
        print(f"Epoch {epoch:3}/{args.epochs}: {summary}", flush=True)
    return history, validation_history, epoch_weights


def save_loss_plot(history, validation_history, test_history, modulation, loss, path):
    figure, axis = plt.subplots(figsize=(6.5, 4.4), layout="constrained")
    epochs = range(1, len(history) + 1)
    marker = "o" if len(history) == 1 else None
    for row, (train, val, test) in enumerate(zip(zip(*history), zip(*validation_history), zip(*test_history)), 1):
        line, = axis.plot(epochs, train, label=f"QR row {row} train", marker=marker)
        axis.plot(epochs, val, "--", color=line.get_color(), marker=marker,
                  label=f"QR row {row} validation")
        axis.plot(epochs, test, ":", color=line.get_color(), marker=marker,
                  label=f"QR row {row} test")
    axis.set(title=modulation.upper(), xlabel="Epoch", ylabel=f"{loss.upper()} loss")
    axis.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    axis.grid(alpha=0.25)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="outside lower center", ncol=3, frameon=False
    )
    figure.savefig(path, dpi=180)
    plt.close(figure)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modulation", choices=("bpsk", "qpsk"), default="bpsk")
    parser.add_argument("--num-rx", type=int, help="Receive antennas in the dataset (defaults to --num-tx).")
    parser.add_argument("--num-tx", type=int, default=4)
    parser.add_argument(
        "--hidden", dest="hidden_multipliers", type=int, nargs="+",
        default=[4, 8, 8, 4], metavar="MULTIPLIER",
        help="Multiply each QR row's input feature count by these factors to get its hidden widths.",
    )
    parser.add_argument("--train-samples", type=int, default=20_000)
    parser.add_argument("--validation-fraction", type=float, default=0.2,
                        help="Fraction of selected vectors held out for validation.")
    parser.add_argument("--test-fraction", type=float, default=0.1,
                        help="Fraction of selected vectors reserved for final testing.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--loss", choices=("bce", "mse"), default="bce",
                        help="bce compares bit probabilities and mse compares LLRs.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument(
        "--layer-data", type=Path, nargs="+", required=True, metavar="PATH",
        help="One or more directories with layer CSVs, or ZIPs exported by the Rayleigh notebook. "
             "--train-samples is divided equally among them.",
    )
    parser.add_argument("--snr-db", type=float, nargs="+", metavar="DB",
                        help="SNR of each data source, in the same order. Defaults to the folder names, such as 5dB.")
    parser.add_argument("--mapping", choices=("project", "sionna"), default="project",
                        help="Bit mapping of the simulation that logged the data.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    if args.num_rx is None:
        args.num_rx = args.num_tx
    if args.num_rx < 1:
        parser.error("Receive antenna count must be positive.")
    if min(args.num_tx, args.train_samples, args.epochs, args.batch_size) < 1:
        parser.error("Transmit streams, sample count, epochs, and batch size must be positive.")
    if args.train_samples < 3:
        parser.error("Select at least three vectors for training, validation, and testing.")
    if args.train_samples < len(args.layer_data):
        parser.error("Select at least one vector per data source.")
    if len({path.resolve() for path in args.layer_data}) != len(args.layer_data):
        parser.error("Each data source can be listed only once.")
    if args.snr_db is None:
        args.snr_db = [snr_from_path(path) for path in args.layer_data]
        if None in args.snr_db:
            parser.error("Pass --snr-db, or name each data folder by its SNR, such as 5dB.")
    if len(args.snr_db) != len(args.layer_data) or not all(map(math.isfinite, args.snr_db)):
        parser.error("Provide one finite SNR per data source.")
    if not (args.validation_fraction > 0 and args.test_fraction > 0
            and args.validation_fraction + args.test_fraction < 1):
        parser.error("Validation and test fractions must be positive and sum to less than one.")
    if min(args.hidden_multipliers) < 1:
        parser.error("Hidden width multipliers must be positive.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive.")
    if not 0 <= args.seed < 2**64 - 1:
        parser.error("Seed must be in the range [0, 2**64 - 2].")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select a GPU runtime in Colab or use --device cpu.")
    if args.output_dir == DEFAULT_OUTPUT_DIR and not Path("/content/drive/MyDrive").is_dir():
        parser.error("Mount Google Drive at /content/drive or pass --output-dir.")
    return args


def main(argv=None) -> Path:
    args = parse_args(argv)
    data_paths = [resolve_layer_data(path, args.num_tx) for path in args.layer_data]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    torch.manual_seed(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    constellation, bit_labels = constellation_for(args.modulation, args.mapping)
    model_kwargs = {
        "num_tx": args.num_tx,
        "modulation_order": len(constellation),
        "hidden_multipliers": args.hidden_multipliers,
        "scale_by_noise": True,
    }
    model = PMAPNet(**model_kwargs).to(device)
    noise_vars = [10 ** (-snr_db / 10) for snr_db in args.snr_db]
    features, targets, sqrt_n0, channel_ids = load_layer_data(
        data_paths, noise_vars, args.num_tx, constellation, args.train_samples, args.seed, device
    )

    model_name = utils.pmapnet_naming(
        args.num_rx, args.num_tx, args.modulation, args.hidden_multipliers
    )
    run_dir = args.output_dir / utils.folder_naming(args.num_rx, args.num_tx, args.modulation)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using {device}. Saving to {run_dir}", flush=True)

    (train_indices, validation_indices, test_indices), split_unit = split_events(channel_ids, args, device)
    print(f"Split by {split_unit}: {len(train_indices):,} training, {len(validation_indices):,} validation, "
          f"{len(test_indices):,} test vectors.", flush=True)
    history, validation_history, epoch_weights = fit(
        model, features, targets, sqrt_n0, train_indices, validation_indices, args, generator
    )
    test_history = []
    for epoch, weights in enumerate(epoch_weights, 1):
        model.load_state_dict(weights)
        losses = evaluate(model, features, targets, sqrt_n0, test_indices, args.batch_size, args.loss)
        if not all(map(math.isfinite, losses)):
            raise RuntimeError(f"Non-finite test loss for epoch {epoch}.")
        test_history.append(losses)
    test_losses = test_history[-1]
    print("Final test loss: " + ", ".join(
        f"QR row {row}: {loss:.5g}" for row, loss in enumerate(test_losses, 1)
    ), flush=True)
    checkpoint = {
        "model_state_dict": model.cpu().state_dict(),
        "model_kwargs": model_kwargs,
        "constellation": constellation,
        "bit_labels": bit_labels,
        "settings": {
            "loss": args.loss,
            "selected_samples": args.train_samples,
            "train_samples": len(train_indices),
            "validation_samples": len(validation_indices),
            "test_samples": len(test_indices),
            "test_fraction": args.test_fraction,
            "split_unit": split_unit,
            "validation_fraction": args.validation_fraction,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "layer_data": ", ".join(map(str, data_paths)),
            "mapping": args.mapping,
            "snr_db": args.snr_db,
        },
        "training_loss_by_epoch": history,
        "validation_loss_by_epoch": validation_history,
        "test_loss_by_epoch": test_history,
        "test_loss_by_row": test_losses,
    }
    torch.save(checkpoint, run_dir / f"{model_name}.pt")
    save_loss_plot(history, validation_history, test_history, args.modulation, args.loss, run_dir / f"{model_name}_loss.png")
    print(f"Saved final model and loss figure in {run_dir}", flush=True)
    return run_dir


if __name__ == "__main__":
    main()
