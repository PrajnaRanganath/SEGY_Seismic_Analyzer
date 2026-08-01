"""
Reads a SEG-Y file into plain numpy arrays + a lightweight header dict.

Deliberately does not hand back the raw segyio file handle -- downstream
code (qc.py, viz.py, pipeline.py) works on plain arrays so it has no
dependency on segyio's file-open lifecycle.
"""

from dataclasses import dataclass
import numpy as np
import segyio


@dataclass
class SegyGather:
    traces: np.ndarray          # shape (n_traces, n_samples), float32
    dt_s: float                 # sample interval, seconds
    offsets: np.ndarray         # shape (n_traces,), meters
    source_xy: np.ndarray       # shape (n_traces, 2)
    receiver_xy: np.ndarray     # shape (n_traces, 2)
    cdp: np.ndarray             # shape (n_traces,)

    @property
    def n_traces(self):
        return self.traces.shape[0]

    @property
    def n_samples(self):
        return self.traces.shape[1]

    @property
    def time_axis_s(self):
        return np.arange(self.n_samples) * self.dt_s


def load_segy(path):
    with segyio.open(path, "r", ignore_geometry=True) as f:
        f.mmap()
        traces = np.stack([np.copy(f.trace[i]) for i in range(f.tracecount)]).astype(np.float32)

        dt_us = f.header[0][segyio.TraceField.TRACE_SAMPLE_INTERVAL]
        dt_s = dt_us / 1_000_000.0 if dt_us else segyio.tools.dt(f) / 1_000_000.0

        offsets = np.array(
            [f.header[i][segyio.TraceField.offset] for i in range(f.tracecount)], dtype=np.float64
        )
        source_xy = np.array(
            [[f.header[i][segyio.TraceField.SourceX], f.header[i][segyio.TraceField.SourceY]]
             for i in range(f.tracecount)], dtype=np.float64
        )
        receiver_xy = np.array(
            [[f.header[i][segyio.TraceField.GroupX], f.header[i][segyio.TraceField.GroupY]]
             for i in range(f.tracecount)], dtype=np.float64
        )
        cdp = np.array(
            [f.header[i][segyio.TraceField.CDP] for i in range(f.tracecount)], dtype=np.int64
        )

    return SegyGather(
        traces=traces, dt_s=dt_s, offsets=offsets,
        source_xy=source_xy, receiver_xy=receiver_xy, cdp=cdp,
    )


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "../data/synthetic_shot.sgy"
    gather = load_segy(path)
    print(f"Loaded {gather.n_traces} traces x {gather.n_samples} samples "
          f"(dt={gather.dt_s * 1000:.2f} ms)")
    print(f"Offset range: {gather.offsets.min():.0f} - {gather.offsets.max():.0f} m")