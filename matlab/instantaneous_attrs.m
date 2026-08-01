function [envelope, inst_phase, inst_freq] = instantaneous_attrs(traces, dt)
% INSTANTANEOUS_ATTRS  Hilbert-transform attribute triplet: envelope,
% instantaneous phase, instantaneous frequency.
%
%   [envelope, inst_phase, inst_freq] = instantaneous_attrs(traces, dt)
%
% This is the step where the pipeline shifts from *processing* the
% signal to *interpreting* it. The analytic signal z(t) = x(t) + i*H{x(t)}
% (H = Hilbert transform) gives:
%   envelope    |z(t)|          -- reflection strength, independent of
%                                  polarity/phase; highlights where
%                                  reflections are strong regardless of
%                                  wavelet shape
%   inst_phase  unwrap(angle(z))-- continuity of a reflection across
%                                  traces even where amplitude is weak;
%                                  phase discontinuities often mark
%                                  faults/pinch-outs
%   inst_freq   d(phase)/dt / 2pi -- local frequency content; often
%                                  drops sharply beneath gas-charged
%                                  sands or highly attenuative zones
%                                  ("low-frequency shadow")
%
% Inputs
%   traces  n_samples x n_traces matrix, each column one trace
%   dt      sample interval, seconds
%
% Outputs
%   envelope, inst_phase, inst_freq are all n_samples x n_traces,
%   same size as `traces`.
%
% Requires the Signal Processing Toolbox (hilbert, unwrap).
%
% Validated (Python/scipy prototype, since this MATLAB code could not be
% executed directly in the development environment -- see repo README)
% against a linear chirp with known instantaneous frequency f0 + k*t:
% recovered instantaneous frequency matched the analytic answer to well
% under 1 Hz away from the record's edges, where the Hilbert transform
% is intrinsically less reliable (edge effects from the implicit
% periodic extension in the FFT-based implementation).

analytic = hilbert(traces);   % operates along columns (dim 1) for a matrix input

envelope = abs(analytic);
inst_phase = unwrap(angle(analytic), [], 1);

% d(phase)/dt via first difference; pad the leading sample by repeating
% the first computed value rather than zero, since a hard zero at t=0
% is a discretization artifact, not a real instantaneous frequency
dphase = diff(inst_phase, 1, 1) / (2 * pi * dt);
inst_freq = [dphase(1, :); dphase];

end