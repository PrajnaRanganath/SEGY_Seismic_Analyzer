# SEG-Y Seismic Analyzer

A lightweight seismic data processing toolkit for **loading, quality controlling, processing, and visualizing SEG-Y datasets**. The project combines **Python** for data handling, diagnostics, and visualization with **MATLAB** for advanced digital signal processing, providing a simple end-to-end workflow for seismic shot gathers.

The toolkit includes a synthetic data generator, allowing the complete pipeline to be tested without requiring proprietary seismic datasets.

---


## Features

* Read and parse SEG-Y seismic gathers
* Automatic quality control and diagnostics

  - Dead trace detection
  - Noisy/spiky trace detection
  - Dominant frequency estimation
  - Bandwidth and SNR analysis
  - Geometry validation
* Synthetic SEG-Y data generation for testing
* Export seismic gathers to MATLAB
* Frequency–wavenumber (F-K) filtering for coherent noise attenuation
* Sparse-spike deconvolution using FISTA
* Instantaneous attribute extraction

  * Envelope
  * Instantaneous phase
  * Instantaneous frequency
* Before/after visualization of processing results

<br>

## Repository Structure

```text
SEGY_Seismic_Analyzer/
│
├── data/
│   └── synthetic_gen.py          # Generate synthetic SEG-Y shot gather
│
├── python/
│   ├── segy_loader.py            # SEG-Y reader
│   ├── qc.py                     # Quality control and diagnostics
│   ├── viz.py                    # Visualization utilities
│   └── pipeline.py               # End-to-end workflow
│
├── matlab/
│   ├── fk_filter.m               # F-K filtering
│   ├── sparse_deconv.m           # Sparse-spike deconvolution
│   └── instantaneous_attrs.m     # Instantaneous seismic attributes
│
└── requirements.txt
```

<br>

## Processing Workflow

```text
SEG-Y Input
      │
      ▼
Load Gather
      │
      ▼
Quality Control
      │
      ▼
Export to MATLAB
      │
      ▼
F-K Filtering
      │
      ▼
Sparse Deconvolution
      │
      ▼
Instantaneous Attributes
      │
      ▼
Visualization & Comparison
```

<br>


## Modules

### Python

**`synthetic_gen.py`:**
Generates a realistic synthetic SEG-Y shot gather containing hyperbolic reflection events, ground-roll noise, and random noise for testing the complete workflow.

**`segy_loader.py`:**
Loads SEG-Y files into a structured gather object containing traces, sampling interval, offsets, and acquisition geometry.

**`qc.py`:**
Performs automated quality control by identifying abnormal traces, estimating spectral characteristics, computing SNR, and validating acquisition geometry.

**`viz.py`:**
Provides seismic visualization utilities including variable-density displays, wiggle plots, F-K spectra, and instantaneous attribute panels.

**`pipeline.py`:**
Coordinates the complete workflow by exporting data to MATLAB and generating comparison figures after processing.

### MATLAB

**`fk_filter.m`:**
Suppresses coherent low-velocity noise using a tapered velocity-fan filter in the frequency–wavenumber domain.

**`sparse_deconv.m`:**
Implements sparse-spike deconvolution using the FISTA optimization algorithm to recover high-resolution reflectivity.

**`instantaneous_attrs.m`:**
Computes Hilbert-transform-based seismic attributes including envelope, instantaneous phase, and instantaneous frequency.

<br>

## Quick Start

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Generate a synthetic SEG-Y dataset:

```bash
python data/synthetic_gen.py
```

Export the gather for MATLAB processing:

```bash
cd python
python pipeline.py export ../data/synthetic_shot.sgy
```

Process the exported data in MATLAB:

```matlab
load('../gather_export.mat')

fk_filtered = fk_filter(traces, dt, dx, 700, 0.3);

refl_est = sparse_deconv( ...
    fk_filtered, wavelet, 0.05, 200);

[envelope, inst_phase, inst_freq] = ...
    instantaneous_attrs(fk_filtered, dt);

save('../gather_processed.mat', ...
    'fk_filtered', ...
    'refl_est', ...
    'envelope', ...
    'inst_phase', ...
    'inst_freq');
```

Generate the final comparison figures:

```bash
python pipeline.py visualize ../gather_processed.mat ../data/synthetic_shot.sgy
```

<br>

## Output

The pipeline produces:

* `qc_summary.png`
* `before_after_fk.png`
* `before_after_fk_spectrum.png`
* `sparse_reflectivity.png`
* `instantaneous_attributes.png`

These outputs provide a complete overview of data quality, processing performance, and extracted seismic attributes.

<br>
<p align="center">
  <img width="400" alt="Synthetic shot gather" src="https://github.com/user-attachments/assets/d239f997-9904-4220-ab62-f813dc09e1b5" />
</p>
<p align="center">
  <em>Reflectors (hyperbolic moveout) crossed by ground-roll noise (linear moveout) — the separation the F-K filter exploits.</em>
</p>

<br>

## Technologies

* Python
* MATLAB
* NumPy
* SciPy
* Matplotlib
* segyio
