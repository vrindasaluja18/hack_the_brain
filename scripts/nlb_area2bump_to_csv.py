#!/usr/bin/env python3
"""Convert a Neural Latents Benchmark NWB file to hack_the_brain's long CSV.

The output has columns ``trial,time,neuron,count,context``. Only non-zero
counts are written; the Rust loader fills missing trial/neuron/time cells with
zero, so the file stays small.

Example
-------
python scripts/nlb_area2bump_to_csv.py \
    --nwb area2_bump_train.nwb \
    --out data/area2_bump.csv \
    --bin-ms 5 \
    --context-field target_direction
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def _load_nwb(path: Path) -> tuple[Any, Any, Any]:
    """Return (units, trials, close) using pynwb when available, else h5py."""
    try:
        from pynwb import NWBHDF5IO

        io = NWBHDF5IO(str(path), "r")
        nwb = io.read()
        return nwb.units, nwb.trials, io.close
    except ImportError:
        pass

    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise SystemExit(
            "Install pynwb or h5py to read NWB files: pip install pynwb h5py"
        ) from exc

    f = h5py.File(str(path), "r")
    return f["units"], f["trials"], f.close


def _spike_times(units: Any) -> list[np.ndarray]:
    if hasattr(units, "spike_times"):
        return [np.asarray(x, dtype=float) for x in units.spike_times]
    st = units["spike_times"]
    return [np.asarray(st[i], dtype=float) for i in range(len(st))]


def _column(table: Any, name: str) -> np.ndarray:
    if hasattr(table, name):
        return np.asarray(getattr(table, name)[:])
    if name in table:
        return np.asarray(table[name][:])
    raise KeyError(name)


def _trial_field(trials: Any, requested: str | None) -> tuple[str | None, np.ndarray | None]:
    candidates = []
    if requested:
        candidates.append(requested)
    candidates.extend(["target_direction", "trial_type", "condition", "context"])
    for name in candidates:
        try:
            values = _column(trials, name)
        except (KeyError, TypeError):
            continue
        return name, values
    return None, None


def _iter_trials(
    units: Any,
    trials: Any,
    context_field: str | None,
    max_trials: int | None,
) -> Iterable[tuple[int, float, float, np.ndarray, str]]:
    starts = _column(trials, "start_time")
    stops = _column(trials, "stop_time")
    _field_name, field_values = _trial_field(trials, context_field)
    spikes = _spike_times(units)
    n_trials = len(starts)
    if max_trials is not None:
        n_trials = min(n_trials, max_trials)
    for i in range(n_trials):
        start = float(starts[i])
        stop = float(stops[i])
        if not np.isfinite(start) or not np.isfinite(stop) or stop <= start:
            continue
        if field_values is None:
            context = "all"
        else:
            value = field_values[i]
            if isinstance(value, bytes):
                value = value.decode("utf-8", "replace")
            context = str(value)
        yield i, start, stop, np.asarray(spikes, dtype=object), context


def convert(
    nwb_path: Path,
    out_path: Path,
    bin_ms: float,
    context_field: str | None,
    max_trials: int | None,
) -> None:
    units, trials, close = _load_nwb(nwb_path)
    bin_s = bin_ms / 1000.0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    trials_written = 0
    with out_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["trial", "time", "neuron", "count", "context"])
        for trial_index, start, stop, spikes, context in _iter_trials(
            units, trials, context_field, max_trials
        ):
            edges = np.arange(start, stop + bin_s, bin_s)
            if edges.size < 2:
                continue
            any_row = False
            for neuron, times in enumerate(spikes):
                if times.size == 0:
                    continue
                times = np.asarray(times, dtype=float)
                times = times[(times >= start) & (times < stop)]
                if times.size == 0:
                    continue
                counts, _ = np.histogram(times, bins=edges)
                for k, count in enumerate(counts):
                    if count == 0:
                        continue
                    writer.writerow(
                        [
                            f"trial_{trial_index:04d}",
                            f"{start + k * bin_s:.6f}",
                            neuron,
                            int(count),
                            context,
                        ]
                    )
                    rows += 1
                    any_row = True
            if not any_row:
                writer.writerow(
                    [f"trial_{trial_index:04d}", f"{start:.6f}", 0, 0, context]
                )
                rows += 1
            trials_written += 1
    close()
    print(
        f"wrote {out_path} ({trials_written} trials, {rows} non-zero/placeholder rows)",
        file=sys.stderr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nwb", required=True, type=Path, help="input NWB file")
    parser.add_argument("--out", required=True, type=Path, help="output long CSV")
    parser.add_argument("--bin-ms", type=float, default=5.0, help="bin width in ms")
    parser.add_argument(
        "--context-field",
        default=None,
        help="trial column used as context (default: target_direction, trial_type, ...)",
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=None,
        help="convert only the first N trials",
    )
    args = parser.parse_args()
    convert(args.nwb, args.out, args.bin_ms, args.context_field, args.max_trials)


if __name__ == "__main__":
    main()
