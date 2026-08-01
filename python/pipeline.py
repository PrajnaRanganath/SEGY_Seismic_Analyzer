"""
End-to-end pipeline: load SEG-Y -> QC -> export to MATLAB -> (run MATLAB
DSP) -> reload -> visualize before/after.

This repo uses a file-boundary interop between Python and MATLAB rather
than live MATLAB Engine calls, so the pipeline runs in two halves with a
manual step in between:

    python python/pipeline.py export data/synthetic_shot.sgy
        -> writes gather_export.mat

    (in MATLAB, from the matlab/ directory)
        load('../gather_export.mat')
        fk_filtered = fk_filter(traces, dt, dx, 700, 0.3);
        refl_est    = sparse_deconv(fk_filtered, wavelet, 0.05, 200);
        [envelope, inst_phase, inst_freq] = instantaneous_attrs(fk_filtered, dt);
        save('../gather_processed.mat', 'fk_filtered', 'refl_est', ...
             'envelope', 'inst_phase', 'inst_freq');

    python python/pipeline.py visualize gather_processed.mat
        -> reloads results, saves before/after plots

This keeps MATLAB usable by anyone with a MATLAB license and no Python
dependency chain into it, and keeps Python usable by anyone without a
MATLAB license at all (they just won't get past the export step).

.mat interchange contract
  Python -> MATLAB (gather_export.mat):
    traces   n_samples x n_traces, float64  (transposed from Python's
             native n_traces x n_samples -- MATLAB convention is one
             trace per column, see matlab/*.m docstrings)
    dt       scalar, seconds
    dx       scalar, meters (regular trace spacing; the F-K filter
             assumes this)
    offsets  1 x n_traces, meters
    wavelet  column vector -- a Ricker wavelet at the QC-estimated
             dominant frequency, used as the (approximate) known
             wavelet for sparse_deconv. This is a simplification: real
             wavelet estimation (e.g. from the trace autocorrelation)
             is a project of its own and out of scope here -- documented
             as an approximation, not hidden as if it were estimated.

  MATLAB -> Python (gather_processed.mat):
    fk_filtered  n_samples x n_traces
    refl_est     (n_samples + len(wavelet) - 1) x n_traces -- longer
                 than the trace, see matlab/sparse_deconv.m docstring
    envelope, inst_phase, inst_freq   n_samples x n_traces each
"""

import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat, loadmat

from segy_loader import load_segy
from qc import run_qc, plot_qc_summary
import viz


def ricker_wavelet(freq_hz, dt_s, length_s=0.128):
    t = np.arange(-length_s / 2, length_s / 2, dt_s)
    pi2f2t2 = (np.pi ** 2) * (freq_hz ** 2) * (t ** 2)
    return ((1.0 - 2.0 * pi2f2t2) * np.exp(-pi2f2t2)).astype(np.float64)


def infer_trace_spacing(offsets):
    diffs = np.diff(np.sort(offsets))
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        raise ValueError("Cannot infer trace spacing: offsets are not distinct.")
    cv = np.std(diffs) / np.mean(diffs)
    if cv > 0.05:
        print(f"WARNING: offset spacing is irregular (CV={cv:.3f}). "
              f"F-K filtering assumes a regular spatial grid -- results "
              f"may be unreliable until traces are regularized.")
    return float(np.median(diffs))


def export_for_matlab(segy_path, out_path="gather_export.mat"):
    gather = load_segy(segy_path)
    report = run_qc(gather)
    print(report.summary())
    plot_qc_summary(gather, report, save_path="qc_summary.png")
    print("Saved qc_summary.png")

    dx = infer_trace_spacing(gather.offsets)
    wavelet = ricker_wavelet(report.dominant_freq_hz, gather.dt_s)

    savemat(out_path, {
        "traces": gather.traces.T.astype(np.float64),  # -> n_samples x n_traces
        "dt": gather.dt_s,
        "dx": dx,
        "offsets": gather.offsets.reshape(1, -1),
        "wavelet": wavelet.reshape(-1, 1),
    })
    print(f"Exported {out_path} (traces: {gather.n_samples} x {gather.n_traces}, "
          f"dt={gather.dt_s * 1000:.2f} ms, dx={dx:.1f} m, "
          f"wavelet freq={report.dominant_freq_hz:.1f} Hz)\n")
    print("Next: run the MATLAB DSP stage (see this file's module docstring "
          "for the exact commands), then run:\n"
          "  python pipeline.py visualize gather_processed.mat")

    return gather, dx


def visualize_results(processed_mat_path, original_gather=None, dt_s=None, offsets=None):
    data = loadmat(processed_mat_path)

    fk_filtered = data["fk_filtered"].T          # -> n_traces x n_samples
    envelope = data["envelope"].T
    inst_phase = data["inst_phase"].T
    inst_freq = data["inst_freq"].T
    refl_est = data["refl_est"].T                # n_traces x (n_samples + m - 1)

    dt_s = dt_s or float(np.ravel(data.get("dt", [0.002]))[0])
    offsets = offsets if offsets is not None else np.ravel(data.get("offsets", np.arange(fk_filtered.shape[0])))

    if original_gather is not None:
        fig, axes = plt_subplots_section_compare(original_gather.traces, fk_filtered, dt_s, offsets)
        fig.savefig("before_after_fk.png", dpi=150)
        print("Saved before_after_fk.png")

        fig, axes = plt_subplots_fk_compare(original_gather.traces, fk_filtered, dt_s, offsets, dx=None)
        fig.savefig("before_after_fk_spectrum.png", dpi=150)
        print("Saved before_after_fk_spectrum.png")

    # crop the sparse reflectivity estimate to the trace's own length for
    # a side-by-side comparison; it is technically defined over a slightly
    # longer window (see matlab/sparse_deconv.m docstring), so this crop
    # is an approximate alignment, not an exact one
    n_samples = fk_filtered.shape[1]
    refl_cropped = refl_est[:, :n_samples]
    fig, ax = viz.plot_section(refl_cropped, dt_s, offsets, title="Sparse-spike reflectivity estimate",
                                cmap="RdBu_r", clip_percentile=99)
    fig.savefig("sparse_reflectivity.png", dpi=150)
    print("Saved sparse_reflectivity.png")

    fig, axes = viz.plot_attributes(fk_filtered, dt_s, envelope, inst_phase, inst_freq,
                                     offsets=offsets, title_prefix="")
    fig.savefig("instantaneous_attributes.png", dpi=150)
    print("Saved instantaneous_attributes.png")


def plt_subplots_section_compare(before, after, dt_s, offsets):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    viz.plot_section(before, dt_s, offsets, title="Before F-K filter", ax=axes[0])
    viz.plot_section(after, dt_s, offsets, title="After F-K filter", ax=axes[1])
    fig.tight_layout()
    return fig, axes


def plt_subplots_fk_compare(before, after, dt_s, offsets, dx=None):
    import matplotlib.pyplot as plt
    if dx is None:
        dx = infer_trace_spacing(offsets)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    viz.plot_fk_spectrum(before, dt_s, dx, ax=axes[0], title="F-K before")
    viz.plot_fk_spectrum(after, dt_s, dx, ax=axes[1], title="F-K after")
    fig.tight_layout()
    return fig, axes


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    mode = sys.argv[1]
    if mode == "export":
        segy_path = sys.argv[2] if len(sys.argv) > 2 else "../data/synthetic_shot.sgy"
        export_for_matlab(segy_path)
    elif mode == "visualize":
        processed_path = sys.argv[2] if len(sys.argv) > 2 else "gather_processed.mat"
        segy_path = sys.argv[3] if len(sys.argv) > 3 else "../data/synthetic_shot.sgy"
        gather = load_segy(segy_path) if Path(segy_path).exists() else None
        visualize_results(processed_path, original_gather=gather)
    else:
        print(f"Unknown mode '{mode}'. Use 'export' or 'visualize'.")


if __name__ == "__main__":
    main()