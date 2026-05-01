"""Extract and analyze calcium imaging data from Yemini et al. (2021) NeuroPAL NWB files.

Pipeline (per user spec):
- Iterate over NWB files in /Users/arnlois/wormsdata/000981 (recursively)
- Determine sex from filename/path ("h"=hermaphrodite, "m"=male)
- Find first OP50 stimulus onset time (3 cycles exist; use the first)
- Extract raw fluorescence/activity traces for AVAL, AVAR, AVBL, AVBR
- Compute per-neuron dF/F using 10 frames pre-onset baseline F0
- Average bilateral pairs -> AVA and AVB
- Compute mean dF/F across the 15s stimulus window per animal per neuron
- Write results.csv and traces.csv; generate AVA_response.png and AVB_response.png
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pynwb import NWBHDF5IO
from scipy.stats import sem


Sex = Literal["Hermaphrodite", "Male"]


DATA_DIR = Path("/Users/arnlois/wormsdata/000981")
RESULTS_CSV = Path("results.csv")
TRACES_CSV = Path("traces.csv")
AVA_PNG = Path("AVA_response.png")
AVB_PNG = Path("AVB_response.png")

NEURONS_REQUIRED = ("AVAL", "AVAR", "AVBL", "AVBR")


@dataclass(frozen=True)
class AnimalResult:
	filename: str
	sex: Sex
	time_s: np.ndarray
	ava_dff: np.ndarray
	avb_dff: np.ndarray
	ava_mean_dff: float
	avb_mean_dff: float


def _warn(msg: str) -> None:
	print(msg, file=sys.stderr)


def iter_nwb_files(root: Path) -> list[Path]:
	if not root.exists():
		raise FileNotFoundError(f"Data directory does not exist: {root}")
	files = sorted(root.rglob("*.nwb"))
	return files


def infer_sex_from_path(path: Path) -> Sex | None:
	"""Infer sex from dataset naming convention.

	Observed paths like: sub-YYYYMMDD-h2 / sub-YYYYMMDD-m1 and filenames containing '-h<id>' or '-m<id>'.
	"""
	text = " ".join([path.name, path.stem] + [p for p in path.parts[-4:]])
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
	"""Return the first OP50 stimulus timestamp (seconds)."""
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
	trace = np.asarray(activity_table["activity"].data[idx], dtype=float)
	return trace


def compute_dff_for_window(
	raw_trace: np.ndarray,
	frame_rate_hz: float,
	onset_s: float,
	stim_duration_s: float = 15.0,
	baseline_frames: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
	"""Compute dF/F for a trace in the [onset, onset+stim_duration] window.

	Returns (time_rel_s, dff) where time_rel_s starts at ~0.
	"""
	if frame_rate_hz <= 0:
		raise ValueError(f"Invalid frame rate: {frame_rate_hz}")

	n = int(raw_trace.shape[0])
	times = np.arange(n, dtype=float) / frame_rate_hz

	idx_onset = int(np.searchsorted(times, onset_s, side="left"))
	if idx_onset < baseline_frames:
		raise ValueError("Not enough pre-onset frames to compute baseline")

	baseline = raw_trace[idx_onset - baseline_frames : idx_onset]
	f0 = float(np.mean(baseline))
	if not np.isfinite(f0) or f0 <= 0:
		raise ValueError("Invalid baseline F0 (non-finite or <= 0)")

	end_s = onset_s + float(stim_duration_s)
	idx_end = int(np.searchsorted(times, end_s, side="right"))
	if idx_end <= idx_onset:
		raise ValueError("Stimulus window is empty")

	stim_trace = raw_trace[idx_onset:idx_end]
	dff = (stim_trace - f0) / f0
	time_rel = np.arange(stim_trace.shape[0], dtype=float) / frame_rate_hz

	return time_rel, dff


def average_bilateral(left: np.ndarray, right: np.ndarray) -> np.ndarray:
	if left.shape != right.shape:
		raise ValueError("Left/right traces have different lengths")
	return (left + right) / 2.0


def build_plots(results: list[AnimalResult], out_ava: Path, out_avb: Path) -> None:
	if not results:
		_warn("No results to plot.")
		return
	rows: list[dict[str, object]] = []
	for r in results:
		for neuron, trace in [("AVA", r.ava_dff), ("AVB", r.avb_dff)]:
			for t, v in zip(r.time_s, trace):
				rows.append(
					{
						"filename": r.filename,
						"sex": r.sex,
						"neuron": neuron,
						"time_s": float(t),
						"dFF": float(v),
					}
				)

	df = pd.DataFrame(rows)

	base_time = results[0].time_s
	time_grid = np.asarray(base_time, dtype=float)
	if time_grid.size == 0:
		_warn("Empty time grid; skipping plots")
		return

	def _interp_to_grid(t: np.ndarray, y: np.ndarray) -> np.ndarray:
		t = np.asarray(t, dtype=float)
		y = np.asarray(y, dtype=float)
		if np.allclose(t, time_grid, rtol=0, atol=1e-6):
			return y
		return np.interp(time_grid, t, y)

	def _plot(neuron: str, title: str, out_path: Path) -> None:
		plt.figure(figsize=(7, 4))
		for sex, color in [("Hermaphrodite", "red"), ("Male", "blue")]:
			traces = [
				_interp_to_grid(r.time_s, r.ava_dff if neuron == "AVA" else r.avb_dff)
				for r in results
				if r.sex == sex
			]
			if not traces:
				continue
			mat = np.vstack(traces)
			mean = np.nanmean(mat, axis=0)
			se = sem(mat, axis=0, nan_policy="omit") if mat.shape[0] > 1 else np.zeros_like(mean)

			plt.plot(time_grid, mean, color=color, label=sex)
			plt.fill_between(time_grid, mean - se, mean + se, color=color, alpha=0.2)

		plt.axvline(0.0, color="k", linestyle="--", linewidth=1)
		plt.axvline(15.0, color="k", linestyle="--", linewidth=1)
		plt.xlim(0.0, 15.0)
		plt.xlabel("Time (s)")
		plt.ylabel("Mean ΔF/F")
		plt.title(title)
		plt.legend()
		plt.tight_layout()
		plt.savefig(out_path, dpi=200)
		plt.close()

	_plot("AVA", "AVA ΔF/F Response to OP50", out_ava)
	_plot("AVB", "AVB ΔF/F Response to OP50", out_avb)


def main(data_dir: Path = DATA_DIR) -> int:
	nwb_files = iter_nwb_files(data_dir)
	if not nwb_files:
		_warn(f"No .nwb files found under: {data_dir}")
		return 1

	processed: list[AnimalResult] = []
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

			t_aval, dff_aval = compute_dff_for_window(raw["AVAL"], frame_rate, onset_s)
			t_avar, dff_avar = compute_dff_for_window(raw["AVAR"], frame_rate, onset_s)
			t_avbl, dff_avbl = compute_dff_for_window(raw["AVBL"], frame_rate, onset_s)
			t_avbr, dff_avbr = compute_dff_for_window(raw["AVBR"], frame_rate, onset_s)
			if not (np.allclose(t_aval, t_avar) and np.allclose(t_aval, t_avbl) and np.allclose(t_aval, t_avbr)):
				raise ValueError("Time vectors differ across neuron traces")

			ava = average_bilateral(dff_aval, dff_avar)
			avb = average_bilateral(dff_avbl, dff_avbr)

			ava_mean = float(np.mean(ava))
			avb_mean = float(np.mean(avb))

			processed.append(
				AnimalResult(
					filename=path.name,
					sex=sex,
					time_s=np.asarray(t_aval, dtype=float),
					ava_dff=np.asarray(ava, dtype=float),
					avb_dff=np.asarray(avb, dtype=float),
					ava_mean_dff=ava_mean,
					avb_mean_dff=avb_mean,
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

	results_df = pd.DataFrame(
		[
			{
				"filename": r.filename,
				"sex": r.sex,
				"AVA_mean_dFF": r.ava_mean_dff,
				"AVB_mean_dFF": r.avb_mean_dff,
			}
			for r in processed
		]
	)
	results_df.to_csv(RESULTS_CSV, index=False)
	trace_rows: list[dict[str, object]] = []
	for r in processed:
		for neuron, trace in [("AVA", r.ava_dff), ("AVB", r.avb_dff)]:
			for t, v in zip(r.time_s, trace):
				trace_rows.append(
					{
						"filename": r.filename,
						"sex": r.sex,
						"neuron": neuron,
						"timepoint": float(t),
						"dFF": float(v),
					}
				)
	traces_df = pd.DataFrame(trace_rows)
	traces_df.to_csv(TRACES_CSV, index=False)
	build_plots(processed, AVA_PNG, AVB_PNG)
	herm_n = sum(1 for r in processed if r.sex == "Hermaphrodite")
	male_n = sum(1 for r in processed if r.sex == "Male")
	total = len(nwb_files)
	print(
		f"Summary: total files={total}, processed={len(processed)}, hermaphrodites n={herm_n}, males n={male_n}, files skipped n={skipped}"
	)

	return 0


if __name__ == "__main__":
	raise SystemExit(main())
