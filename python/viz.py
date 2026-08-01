"""
Plotting layer. Three plot types, one per stage of the DSP story:

  plot_section / plot_wiggle  -- raw or processed seismic section
  plot_fk_spectrum            -- frequency-wavenumber spectrum, used to
                                  show *why* the F-K filter's pass region
                                  was chosen (ground roll and primaries
                                  occupy different apparent-velocity fans)
  plot_attributes             -- instantaneous envelope / phase / freq,
                                  the "interpretation" payoff after DSP

All functions take plain numpy arrays (traces, dt_s, offsets) so they
have no dependency on segyio or the SegyGather dataclass -- they work
the same whether the data came from disk or out of a MATLAB .mat file.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft2, fftshift, fftfreq


def plot_section(traces, dt_s, offsets=None, title="Seismic section",
                  clip_percentile=98, ax=None, cmap="Greys"):
    """Variable-density (image) display, the standard way to view a
    gather of more than a couple dozen traces."""
    n_traces, n_samples = traces.shape
    t_axis = np.arange(n_samples) * dt_s
    x_axis = offsets if offsets is not None else np.arange(n_traces)

    clip = np.percentile(np.abs(traces), clip_percentile)
    clip = clip if clip > 0 else 1.0

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
    else:
        fig = ax.figure

    extent = [x_axis[0], x_axis[-1], t_axis[-1], t_axis[0]]
    ax.imshow(traces.T, aspect="auto", cmap=cmap, vmin=-clip, vmax=clip, extent=extent)
    ax.set_xlabel("Offset (m)" if offsets is not None else "Trace index")
    ax.set_ylabel("Time (s)")
    ax.set_title(title)
    return fig, ax


def plot_wiggle(traces, dt_s, offsets=None, skip=1, scale=1.5, ax=None,
                 title="Wiggle-trace display"):
    """Classic variable-area wiggle plot: each trace is drawn along its
    own offset position, positive lobes filled black. Only usable for
    a modest number of traces (`skip` thins them out for larger gathers)."""
    n_traces, n_samples = traces.shape
    t_axis = np.arange(n_samples) * dt_s
    x_axis = offsets if offsets is not None else np.arange(n_traces)

    if n_traces > 1:
        trace_spacing = np.median(np.diff(np.sort(x_axis))) or 1.0
    else:
        trace_spacing = 1.0
    norm = np.max(np.abs(traces)) or 1.0

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))
    else:
        fig = ax.figure

    for i in range(0, n_traces, skip):
        wig = x_axis[i] + scale * trace_spacing * traces[i] / norm
        ax.plot(wig, t_axis, color="black", lw=0.4)
        ax.fill_betweenx(t_axis, x_axis[i], wig, where=(wig >= x_axis[i]),
                          color="black", linewidth=0)

    ax.invert_yaxis()
    ax.set_xlabel("Offset (m)" if offsets is not None else "Trace index")
    ax.set_ylabel("Time (s)")
    ax.set_title(title)
    return fig, ax


def compute_fk_spectrum(traces, dt_s, dx_m):
    """2D FFT of the gather -> amplitude spectrum in frequency-wavenumber
    space, DC-centered. `dx_m` must be the (regular) trace spacing --
    irregular geometry should be regularized before this is meaningful."""
    n_traces, n_samples = traces.shape
    spectrum_2d = fftshift(fft2(traces))
    amp = np.abs(spectrum_2d)

    freqs = fftshift(fftfreq(n_samples, d=dt_s))
    wavenumbers = fftshift(fftfreq(n_traces, d=dx_m))
    return freqs, wavenumbers, amp


def plot_fk_spectrum(traces, dt_s, dx_m, ax=None, title="F-K amplitude spectrum",
                      velocity_guides_mps=None):
    freqs, wavenumbers, amp = compute_fk_spectrum(traces, dt_s, dx_m)
    amp_db = 20 * np.log10(amp / (amp.max() or 1.0) + 1e-6)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.figure

    extent = [wavenumbers[0], wavenumbers[-1], freqs[0], freqs[-1]]
    im = ax.imshow(amp_db.T, aspect="auto", origin="lower", extent=extent,
                    cmap="viridis", vmin=-60, vmax=0)
    ax.set_xlabel("Wavenumber (1/m)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="dB (rel. peak)")

    # Apparent-velocity guide lines: f = v * k. Useful to show where a
    # given noise train (e.g. ground roll at v ~ 500 m/s) sits relative
    # to the F-K filter's intended pass/reject region.
    if velocity_guides_mps:
        k_range = np.array([wavenumbers[0], wavenumbers[-1]])
        for v in velocity_guides_mps:
            ax.plot(k_range, v * k_range, "r--", lw=1, alpha=0.7)
            ax.plot(k_range, -v * k_range, "r--", lw=1, alpha=0.7)

    return fig, ax


def plot_attributes(traces, dt_s, envelope, inst_phase, inst_freq,
                     offsets=None, title_prefix=""):
    """Three-panel comparison: envelope, instantaneous phase, and
    instantaneous frequency -- the standard Hilbert-transform attribute
    triplet used to move from 'processed signal' to 'interpreted signal'."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=True)

    plot_section(envelope, dt_s, offsets, title=f"{title_prefix}Envelope",
                 ax=axes[0], cmap="viridis", clip_percentile=99)
    plot_section(inst_phase, dt_s, offsets, title=f"{title_prefix}Instantaneous phase",
                 ax=axes[1], cmap="twilight", clip_percentile=100)
    plot_section(inst_freq, dt_s, offsets, title=f"{title_prefix}Instantaneous frequency",
                 ax=axes[2], cmap="plasma", clip_percentile=95)

    fig.tight_layout()
    return fig, axes