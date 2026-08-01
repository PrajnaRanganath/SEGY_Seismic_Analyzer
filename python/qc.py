"""
Data-understanding layer: turning a raw gather into a diagnostic report.

  - Dead traces:  RMS amplitude far below the gather median (median, not
                   mean, so a few genuinely loud traces don't skew the
                   reference level).
  - Noisy/spiky traces: excess kurtosis. A clean band-limited seismic
                   trace is close to Gaussian; impulsive noise (spikes,
                   cable faults) inflates kurtosis well above 3
                   (Gaussian's kurtosis), regardless of the trace's
                   overall RMS -- which is why this check is independent
                   of the dead-trace check rather than a second RMS test.
  - Spectral bandwidth: dominant frequency = spectral peak; bandwidth
                   measured at the -3 dB (half-power) points either side
                   of the peak, which is the standard engineering
                   definition, not just "where the spectrum looks thin."
  - SNR estimate: ratio of energy in a late "noise" window (assumed past
                   the last reflection of interest) to energy in the
                   full trace, expressed in dB. This is a coarse proxy,
                   not a picked-arrival SNR -- documented as such below.
  - Geometry: offset spacing regularity (coefficient of variation of
                   consecutive offset differences) and fold.
"""

from dataclasses import dataclass, field
import numpy as np
from scipy.stats import kurtosis
from scipy.fft import rfft, rfftfreq


@dataclass
class QCReport:
    n_traces: int
    n_samples: int
    dt_s: float
    rms_per_trace: np.ndarray
    dead_trace_idx: np.ndarray
    kurtosis_per_trace: np.ndarray
    noisy_trace_idx: np.ndarray
    dominant_freq_hz: float
    bandwidth_hz: tuple
    snr_db_estimate: float
    offset_min_m: float
    offset_max_m: float
    fold: int
    offset_spacing_cv: float
    notes: list = field(default_factory=list)

    def summary(self):
        lines = [
            f"Traces: {self.n_traces}, Samples: {self.n_samples}, dt: {self.dt_s * 1000:.2f} ms",
            f"Fold: {self.fold}, Offset range: {self.offset_min_m:.0f}-{self.offset_max_m:.0f} m "
            f"(spacing CV: {self.offset_spacing_cv:.3f})",
            f"Dead traces (RMS << median): {len(self.dead_trace_idx)} "
            f"{list(self.dead_trace_idx) if len(self.dead_trace_idx) else ''}",
            f"Noisy/spiky traces (excess kurtosis): {len(self.noisy_trace_idx)} "
            f"{list(self.noisy_trace_idx) if len(self.noisy_trace_idx) else ''}",
            f"Dominant frequency: {self.dominant_freq_hz:.1f} Hz, "
            f"-3dB bandwidth: {self.bandwidth_hz[0]:.1f}-{self.bandwidth_hz[1]:.1f} Hz",
            f"Estimated SNR (late-window proxy): {self.snr_db_estimate:.1f} dB",
        ]
        if self.notes:
            lines.append("Notes: " + "; ".join(self.notes))
        return "\n".join(lines)


def trace_rms(gather):
    return np.sqrt(np.mean(gather.traces.astype(np.float64) ** 2, axis=1))


def detect_dead_traces(rms, ratio_threshold=0.05):
    median_rms = np.median(rms)
    if median_rms == 0:
        return np.array([], dtype=int)
    return np.where(rms < ratio_threshold * median_rms)[0]


def trace_kurtosis(gather):
    return kurtosis(gather.traces.astype(np.float64), axis=1, fisher=False)


def detect_noisy_traces(kurt, z_thresh=2.5):
    """Flag traces whose kurtosis is an outlier relative to the gather's
    own kurtosis distribution (robust z-score using median/MAD, since a
    couple of genuinely spiky traces would otherwise blow out mean/std)."""
    median_k = np.median(kurt)
    mad = np.median(np.abs(kurt - median_k)) or 1e-9
    robust_z = 0.6745 * (kurt - median_k) / mad
    return np.where(robust_z > z_thresh)[0]


def average_amplitude_spectrum(gather):
    n = gather.n_samples
    freqs = rfftfreq(n, d=gather.dt_s)
    spectra = np.abs(rfft(gather.traces.astype(np.float64), axis=1))
    mean_spectrum = spectra.mean(axis=0)
    return freqs, mean_spectrum


def dominant_freq_and_bandwidth(freqs, spectrum):
    peak_idx = np.argmax(spectrum)
    peak_val = spectrum[peak_idx]
    dominant_freq = freqs[peak_idx]

    half_power = peak_val / np.sqrt(2)  # -3 dB point
    above = spectrum >= half_power

    # left edge: last index below half_power before the peak
    left_candidates = np.where(~above[:peak_idx])[0]
    low_freq = freqs[left_candidates[-1] + 1] if len(left_candidates) else freqs[0]

    # right edge: first index below half_power after the peak
    right_candidates = np.where(~above[peak_idx:])[0]
    high_freq = freqs[peak_idx + right_candidates[0] - 1] if len(right_candidates) else freqs[-1]

    return dominant_freq, (low_freq, high_freq)


def estimate_snr_db(gather, noise_frac=0.15):
    """Coarse SNR proxy: energy in the last `noise_frac` of the record
    (assumed post-signal ambient noise) vs. energy in the full trace.
    This is NOT a substitute for a picked-arrival SNR -- it will
    under-estimate SNR if reflections extend to the end of the record,
    which is flagged in QCReport.notes when it looks likely."""
    n = gather.n_samples
    noise_start = int(n * (1 - noise_frac))
    noise = gather.traces[:, noise_start:].astype(np.float64)
    full = gather.traces.astype(np.float64)

    noise_energy = np.mean(noise ** 2)
    full_energy = np.mean(full ** 2)
    signal_energy = max(full_energy - noise_energy, 1e-12)

    return 10 * np.log10(signal_energy / max(noise_energy, 1e-12))


def geometry_summary(gather):
    offsets_sorted = np.sort(gather.offsets)
    spacing = np.diff(offsets_sorted)
    spacing = spacing[spacing > 0]  # ignore exact repeats (e.g. multi-component at same offset)
    cv = float(np.std(spacing) / np.mean(spacing)) if len(spacing) and np.mean(spacing) != 0 else 0.0
    return offsets_sorted.min(), offsets_sorted.max(), cv


def run_qc(gather):
    rms = trace_rms(gather)
    dead_idx = detect_dead_traces(rms)

    kurt = trace_kurtosis(gather)
    noisy_idx = detect_noisy_traces(kurt)

    freqs, spectrum = average_amplitude_spectrum(gather)
    dom_freq, bandwidth = dominant_freq_and_bandwidth(freqs, spectrum)

    snr_db = estimate_snr_db(gather)

    off_min, off_max, spacing_cv = geometry_summary(gather)

    notes = []
    if spacing_cv > 0.1:
        notes.append("irregular offset spacing detected (CV > 0.1) -- check geometry before NMO/stacking")
    late_window_energy = np.mean(gather.traces[:, -int(gather.n_samples * 0.1):].astype(np.float64) ** 2)
    early_window_energy = np.mean(gather.traces[:, :int(gather.n_samples * 0.1)].astype(np.float64) ** 2)
    if late_window_energy > 0.5 * early_window_energy:
        notes.append("late-record energy is not much lower than early-record energy -- "
                     "SNR estimate may be conservative if reflections extend to record end")

    report = QCReport(
        n_traces=gather.n_traces, n_samples=gather.n_samples, dt_s=gather.dt_s,
        rms_per_trace=rms, dead_trace_idx=dead_idx,
        kurtosis_per_trace=kurt, noisy_trace_idx=noisy_idx,
        dominant_freq_hz=float(dom_freq), bandwidth_hz=bandwidth,
        snr_db_estimate=float(snr_db),
        offset_min_m=float(off_min), offset_max_m=float(off_max), fold=gather.n_traces,
        offset_spacing_cv=spacing_cv, notes=notes,
    )
    return report


def plot_qc_summary(gather, report, save_path=None):
    """Two-panel QC figure: per-trace RMS (with dead/noisy traces marked)
    and the gather-averaged amplitude spectrum (with the picked dominant
    frequency and -3dB bandwidth marked) -- the two diagnostics an
    interpreter checks first before trusting a gather."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    trace_idx = np.arange(report.n_traces)
    ax.plot(trace_idx, report.rms_per_trace, color="steelblue", lw=1)
    if len(report.dead_trace_idx):
        ax.scatter(report.dead_trace_idx, report.rms_per_trace[report.dead_trace_idx],
                    color="crimson", zorder=5, label="dead")
    if len(report.noisy_trace_idx):
        ax.scatter(report.noisy_trace_idx, report.rms_per_trace[report.noisy_trace_idx],
                    color="orange", zorder=5, marker="x", label="noisy/spiky")
    ax.set_xlabel("Trace index")
    ax.set_ylabel("RMS amplitude")
    ax.set_title("Per-trace RMS")
    if len(report.dead_trace_idx) or len(report.noisy_trace_idx):
        ax.legend(fontsize=8)

    ax = axes[1]
    freqs, spectrum = average_amplitude_spectrum(gather)
    ax.plot(freqs, spectrum, color="steelblue", lw=1)
    ax.axvline(report.dominant_freq_hz, color="crimson", ls="--", lw=1,
               label=f"peak {report.dominant_freq_hz:.1f} Hz")
    ax.axvspan(report.bandwidth_hz[0], report.bandwidth_hz[1], color="orange", alpha=0.15,
               label="-3dB band")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean amplitude")
    ax.set_title("Gather-averaged spectrum")
    ax.set_xlim(0, min(freqs[-1], report.dominant_freq_hz * 6 + 20))
    ax.legend(fontsize=8)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from segy_loader import load_segy

    path = sys.argv[1] if len(sys.argv) > 1 else "../data/synthetic_shot.sgy"
    gather = load_segy(path)
    report = run_qc(gather)
    print(report.summary())
    plot_qc_summary(gather, report, save_path="qc_summary.png")