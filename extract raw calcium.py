"""Extract raw calcium traces around OP50 onset (cycle 1) for AVA/AVB.

Purpose
- Export raw (non-normalized) traces in a fixed window from -15s to +15s
  relative to the first OP50 stimulus onset.
- This makes baseline selection flexible downstream (e.g., choose any t<0
  interval), avoiding failures when a particular baseline rule is invalid.

Dataset assumptions (validated on this Dandiset)
- OP50 onset timestamps are in processing['CalciumActivity']['StimulusInfo']
  as an AnnotationSeries with 3 'OP50' entries per file.
- Per-neuron raw activity/fluorescence traces are in
  processing['CalciumActivity']['ActivityTraces'] as a DynamicTable with
  columns: 'neuron' and 'activity'.

Outputs
- raw_traces_window.csv with columns:
    filename, sex, neuron, timepoint, raw
  where timepoint is seconds relative to onset in [-15, +15].

Run
- python extract_raw_calcium_window.py
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO


Sex = Literal["Hermaphrodite", "Male"]

DATA_DIR = Path("/Users/arnlois/wormsdata/000981")
OUT_CSV = Path("raw_traces_window.csv")

PRE_S = 15.0
POST_S = 15.0

NEURONS_REQUIRED = ("AVAL", "AVAR", "AVBL", "AVBR")


@dataclass(frozen=True)
class RawWindow:
    filename: str
    sex: Sex
    time_s: np.ndarray
    ava_raw: np.ndarray
    avb_raw: np.ndarray


def _warn(msg: str) -> None:
    print(msg, file=sys.stderr)


def iter_nwb_files(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Data directory does not exist: {root}")
    return sorted(root.rglob("*.nwb"))


def infer_sex_from_path(path: Path) -> Sex | None:
    text = " ".join([path.name, path.stem] + list(path.parts[-4:]))
    m = re.search(r"-(h|m)\d+", text, flags=re.IGNORECASE)
    if not m:
        return None
    return "Hermaphrodite" if m.group(1).lower() == "h" else "Male"


def get_activity_table(nwb) -> object:
    try:
        calcium_mod = nwb.processing["CalciumActivity"]
        return calcium_mod.data_interfaces["ActivityTraces"]
    except Exception as e:
        raise KeyError("Could not find processing['CalciumActivity']['ActivityTraces']") from e


def get_stimulus_info(nwb) -> object:
    try:
        calcium_mod = nwb.processing["CalciumActivity"]
        return calcium_mod.data_interfaces["StimulusInfo"]
    except Exception as e:
        raise KeyError("Could not find processing['CalciumActivity']['StimulusInfo']") from e


def get_frame_rate_hz(nwb) -> float:
    if "CalciumImageSeries" in nwb.acquisition:
        ts = nwb.acquisition["CalciumImageSeries"]
        if getattr(ts, "rate", None) is not None:
            return float(ts.rate)

    for _, ts in nwb.acquisition.items():
        if getattr(ts, "rate", None) is not None:
            return float(ts.rate)

    raise KeyError("Could not find an acquisition TimeSeries with a sampling 'rate'")


def find_first_op50_onset_s(stimulus_info) -> float:
    ann = stimulus_info.data[:]
    ts = stimulus_info.timestamps[:]
    op50_times: list[float] = []
    for t, a in zip(ts, ann):
        if str(a).strip().upper() == "OP50":
            op50_times.append(float(t))

    if not op50_times:
        raise ValueError("OP50 stimulus timestamp not found")

    op50_times.sort()
    return op50_times[0]


def extract_raw_trace(activity_table, neuron: str) -> np.ndarray:
    if "neuron" not in activity_table.colnames or "activity" not in activity_table.colnames:
        raise KeyError("ActivityTraces table must have columns ['neuron', 'activity']")

    neuron_names = np.asarray(activity_table["neuron"].data[:]).astype(str)
    matches = np.where(neuron_names == neuron)[0]
    if len(matches) == 0:
        raise KeyError(f"Neuron '{neuron}' not found in ActivityTraces")

    idx = int(matches[0])
    return np.asarray(activity_table["activity"].data[idx], dtype=float)


def average_bilateral(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.shape != right.shape:
        raise ValueError("Left/right traces have different lengths")
    return (left + right) / 2.0


def extract_window_around_onset(
    trace: np.ndarray,
    frame_rate_hz: float,
    onset_s: float,
    pre_s: float = PRE_S,
    post_s: float = POST_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice trace around onset using frame index for exact -pre..+post grid.

    We compute idx_onset as the first sample with time >= onset_s, then take
    a fixed number of frames before/after based on the sampling rate.

    Returns (time_rel_s, trace_window).
    """
    if frame_rate_hz <= 0:
        raise ValueError(f"Invalid frame rate: {frame_rate_hz}")

    n = int(trace.shape[0])
    times = np.arange(n, dtype=float) / frame_rate_hz
    idx_onset = int(np.searchsorted(times, onset_s, side="left"))

    pre_frames = int(round(float(pre_s) * frame_rate_hz))
    post_frames = int(round(float(post_s) * frame_rate_hz))

    idx_start = idx_onset - pre_frames
    idx_end = idx_onset + post_frames + 1

    if idx_start < 0 or idx_end > n:
        raise ValueError("Not enough data to extract full -15s..+15s window")

    window = trace[idx_start:idx_end]
    time_rel = (np.arange(window.shape[0], dtype=float) - pre_frames) / frame_rate_hz

    return time_rel, window


def main(data_dir: Path = DATA_DIR) -> int:
    nwb_files = iter_nwb_files(data_dir)
    if not nwb_files:
        _warn(f"No .nwb files found under: {data_dir}")
        return 1

    processed: list[RawWindow] = []
    skipped = 0

    for path in nwb_files:
        sex = infer_sex_from_path(path)
        if sex is None:
            skipped += 1
            _warn(f"SKIP {path.name}: could not infer sex from filename/path")
            continue

        io = None
        try:
            io = NWBHDF5IO(str(path), mode="r", load_namespaces=True)
            nwb = io.read()

            activity_tbl = get_activity_table(nwb)
            stim_info = get_stimulus_info(nwb)
            onset_s = find_first_op50_onset_s(stim_info)
            frame_rate = get_frame_rate_hz(nwb)

            missing = []
            raw: dict[str, np.ndarray] = {}
            for neuron in NEURONS_REQUIRED:
                try:
                    raw[neuron] = extract_raw_trace(activity_tbl, neuron)
                except Exception:
                    missing.append(neuron)

            if missing:
                skipped += 1
                _warn(f"SKIP {path.name}: missing neuron trace(s): {', '.join(missing)}")
                continue

            ava_full = average_bilateral(raw["AVAL"], raw["AVAR"])
            avb_full = average_bilateral(raw["AVBL"], raw["AVBR"])

            t_rel, ava_win = extract_window_around_onset(ava_full, frame_rate, onset_s)
            t_rel2, avb_win = extract_window_around_onset(avb_full, frame_rate, onset_s)

            if not np.allclose(t_rel, t_rel2):
                raise ValueError("Time vectors differ between AVA and AVB")

            processed.append(
                RawWindow(
                    filename=path.name,
                    sex=sex,
                    time_s=np.asarray(t_rel, dtype=float),
                    ava_raw=np.asarray(ava_win, dtype=float),
                    avb_raw=np.asarray(avb_win, dtype=float),
                )
            )

        except Exception as e:
            skipped += 1
            _warn(f"SKIP {path.name}: {type(e).__name__}: {e}")
        finally:
            try:
                if io is not None:
                    io.close()
            except Exception:
                pass

    rows: list[dict[str, object]] = []
    for r in processed:
        for neuron, trace in [("AVA", r.ava_raw), ("AVB", r.avb_raw)]:
            for t, v in zip(r.time_s, trace):
                rows.append(
                    {
                        "filename": r.filename,
                        "sex": r.sex,
                        "neuron": neuron,
                        "timepoint": float(t),
                        "raw": float(v),
                    }
                )

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    herm_n = sum(1 for r in processed if r.sex == "Hermaphrodite")
    male_n = sum(1 for r in processed if r.sex == "Male")
    total = len(nwb_files)
    print(
        f"Summary: total files={total}, processed={len(processed)}, hermaphrodites n={herm_n}, males n={male_n}, files skipped n={skipped}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
