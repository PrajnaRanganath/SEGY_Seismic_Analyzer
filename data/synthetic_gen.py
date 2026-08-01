"""
Generates a small synthetic SEG-Y shot gather.
 
Physics, not just random traces:
  - Each reflector has a zero-offset time t0. At offset x, its arrival
    follows the standard hyperbolic NMO relation:
        t(x) = sqrt(t0^2 + (x / v_reflector)^2)
    so different reflectors show different moveout curvature, and every
    trace is built by placing the wavelet at each reflector's true
    arrival time -- not a single bulk shift applied to the whole trace.
  - A linear ground-roll noise train arrives at t(x) = x / v_ground_roll,
    with v_ground_roll well below v_reflector. This gives the primaries
    and the ground roll distinct apparent velocities (moveout slopes),
    which is exactly what an F-K filter separates on.
  - Gaussian noise simulates ambient/instrument noise.
 
Output: data/synthetic_shot.sgy
"""
 
import numpy as np
import segyio
from pathlib import Path
 
# ---- Acquisition geometry ----
N_TRACES = 60
N_SAMPLES = 1500
DT_MS = 2.0                       # sample interval in ms
DT_S = DT_MS / 1000.0
TRACE_SPACING_M = 20.0            # receiver spacing
SOURCE_X, SOURCE_Y = 0.0, 0.0
 
# ---- Wavelet / geology ----
DOMINANT_FREQ_HZ = 30.0
N_REFLECTORS = 8
REFLECTOR_VELOCITY_MPS = 2500.0   # controls hyperbolic moveout curvature
 
# ---- Noise ----
GROUND_ROLL_VELOCITY_MPS = 500.0  # much slower -> distinct apparent velocity from primaries
GROUND_ROLL_FREQ_HZ = 8.0
NOISE_STD = 0.03
 
RECORD_LEN_S = N_SAMPLES * DT_S
 
 
def ricker_wavelet(freq_hz, dt_s, length_s=0.128):
    t = np.arange(-length_s / 2, length_s / 2, dt_s)
    pi2f2t2 = (np.pi ** 2) * (freq_hz ** 2) * (t ** 2)
    return (1.0 - 2.0 * pi2f2t2) * np.exp(-pi2f2t2), t
 
 
def build_reflector_events(n_reflectors, rng):
    """Zero-offset times + amplitudes for each reflector, spread through
    the record and kept clear of the edges so moveout at far offset
    doesn't run off the end of the trace."""
    t0s = np.sort(rng.uniform(0.15 * RECORD_LEN_S, 0.65 * RECORD_LEN_S, size=n_reflectors))
    amplitudes = rng.uniform(0.4, 1.0, size=n_reflectors) * rng.choice([-1, 1], size=n_reflectors)
    return t0s, amplitudes
 
 
def offset_for_trace(i):
    return i * TRACE_SPACING_M
 
 
def build_gather(rng):
    wavelet, _ = ricker_wavelet(DOMINANT_FREQ_HZ, DT_S)
    ground_roll_wavelet, _ = ricker_wavelet(GROUND_ROLL_FREQ_HZ, DT_S, length_s=0.3)
    t0s, amplitudes = build_reflector_events(N_REFLECTORS, rng)
 
    gather = np.zeros((N_TRACES, N_SAMPLES), dtype=np.float32)
 
    for i in range(N_TRACES):
        offset = offset_for_trace(i)
        trace = np.zeros(N_SAMPLES, dtype=np.float32)
 
        # Primaries: hyperbolic NMO moveout, one spike series -> convolve once
        reflectivity = np.zeros(N_SAMPLES)
        for t0, amp in zip(t0s, amplitudes):
            t_arrival = np.sqrt(t0 ** 2 + (offset / REFLECTOR_VELOCITY_MPS) ** 2)
            sample = int(round(t_arrival / DT_S))
            if 0 <= sample < N_SAMPLES:
                reflectivity[sample] += amp
        trace += np.convolve(reflectivity, wavelet, mode="same")
 
        # Ground roll: linear moveout at a slower, distinct apparent velocity
        arrival_s = offset / GROUND_ROLL_VELOCITY_MPS
        arrival_sample = int(round(arrival_s / DT_S))
        if 0 <= arrival_sample < N_SAMPLES:
            end = min(N_SAMPLES, arrival_sample + len(ground_roll_wavelet))
            length = end - arrival_sample
            trace[arrival_sample:end] += 0.8 * ground_roll_wavelet[:length]
 
        trace += rng.normal(0, NOISE_STD, size=N_SAMPLES).astype(np.float32)
        gather[i] = trace
 
    return gather
 
 
def write_segy(path, gather):
    n_traces, n_samples = gather.shape
    spec = segyio.spec()
    spec.samples = np.arange(n_samples) * DT_MS
    spec.ilines = [1]
    spec.xlines = list(range(1, n_traces + 1))
    spec.sorting = 2
    spec.format = 5  # IEEE float32
 
    with segyio.create(path, spec) as f:
        for i in range(n_traces):
            offset = offset_for_trace(i)
            f.header[i] = {
                segyio.TraceField.TRACE_SEQUENCE_LINE: i + 1,
                segyio.TraceField.FieldRecord: 1,
                segyio.TraceField.TraceNumber: i + 1,
                segyio.TraceField.offset: int(offset),
                segyio.TraceField.SourceX: int(SOURCE_X),
                segyio.TraceField.SourceY: int(SOURCE_Y),
                segyio.TraceField.GroupX: int(SOURCE_X + offset),
                segyio.TraceField.GroupY: int(SOURCE_Y),
                segyio.TraceField.CDP: i + 1,
                segyio.TraceField.TRACE_SAMPLE_COUNT: n_samples,
                segyio.TraceField.TRACE_SAMPLE_INTERVAL: int(DT_MS * 1000),
            }
            f.trace[i] = gather[i]
        f.bin[segyio.BinField.Interval] = int(DT_MS * 1000)
        f.bin[segyio.BinField.Traces] = n_traces
 
 
def main(seed=42):
    rng = np.random.default_rng(seed)
    gather = build_gather(rng)
    out_path = Path(__file__).parent / "synthetic_shot.sgy"
    write_segy(str(out_path), gather)
    print(f"Wrote synthetic SEG-Y gather: {out_path} "
          f"({N_TRACES} traces x {N_SAMPLES} samples, dt={DT_MS} ms, "
          f"record length={RECORD_LEN_S:.1f}s)")
 
 
if __name__ == "__main__":
    main()