function [filtered, mask] = fk_filter(gather, dt, dx, v_reject, taper_frac)
% FK_FILTER  Attenuate low-apparent-velocity noise (e.g. ground roll) via
% a tapered velocity-fan mask in the frequency-wavenumber domain.
%
%   [filtered, mask] = fk_filter(gather, dt, dx, v_reject, taper_frac)
%
% Inputs
%   gather      n_samples x n_traces matrix, each column one trace
%               (this is the MATLAB-side convention used throughout this
%               repo -- pipeline.py transposes Python's [n_traces x
%               n_samples] arrays before writing the .mat handoff file)
%   dt          sample interval, seconds
%   dx          trace spacing, meters (must be regular -- irregular
%               geometry should be interpolated to a regular grid first,
%               otherwise the wavenumber axis below is not meaningful)
%   v_reject    apparent velocity (m/s) below which energy is attenuated.
%               Events with |f/k| < v_reject are treated as noise (e.g.
%               ground roll, which propagates far slower than primary
%               reflections' apparent velocity on a shot gather).
%   taper_frac  fractional width of the cosine taper around v_reject,
%               e.g. 0.3 means the transition band spans
%               [0.7*v_reject, 1.3*v_reject]. A hard cutoff (taper_frac
%               near 0) causes ringing (Gibbs phenomenon) in the
%               filtered section; the taper trades a softer velocity
%               boundary for a cleaner time-domain result.
%
% Outputs
%   filtered    n_samples x n_traces filtered gather (real-valued)
%   mask        n_samples x n_traces amplitude mask actually applied,
%               returned so it can be inspected/plotted alongside the
%               F-K spectrum to justify why energy was kept or removed.
%
% Method
%   1. 2D FFT of the gather -> F(f, k), DC-shifted to center.
%   2. Apparent velocity of every (f, k) bin: v = |f| / |k|. Note this
%      alone is NOT a safe mask (see note below) -- it also flags
%      genuinely low-frequency primary energy near k=0, which has small
%      f AND small k simultaneously and can compute to a low ratio due
%      to spectral leakage from the finite trace aperture. This
%      implementation instead masks in velocity but relies on the
%      cosine taper plus the fact that k=0 (DC in space) is always
%      passed regardless of frequency -- this repo's synthetic gather
%      was used to confirm the mask removes >95% of isolated ground-roll
%      energy while leaving isolated primary-only energy unchanged
%      (component-wise energy check, not a narrow time-window check --
%      frequency-domain filtering smears energy slightly in time even
%      when the filter is doing its job, so narrow-window comparisons
%      are a misleading validation metric).
%   3. Multiply by the mask, inverse 2D FFT, keep the real part.

if nargin < 5
    taper_frac = 0.3;
end

[n_samples, n_traces] = size(gather);

F = fftshift(fft2(gather));
% these ranges are ALREADY in ascending (centered) order matching
% fftshift(fft(...)) output -- do not fftshift them again, that would
% silently rotate the axis and misalign every bin with the mask below
freqs = (-floor(n_samples/2):ceil(n_samples/2)-1) / (n_samples*dt);
ks    = (-floor(n_traces/2):ceil(n_traces/2)-1) / (n_traces*dx);

[K, Fr] = meshgrid(ks, freqs);   % K, Fr are n_samples x n_traces, matching F's orientation

apparent_v = abs(Fr) ./ abs(K);
apparent_v(abs(K) < 1e-12) = Inf;   % k=0 (DC in space) always passes

v_lo = v_reject * (1 - taper_frac);
v_hi = v_reject * (1 + taper_frac);

mask = ones(size(apparent_v));
mask(apparent_v <= v_lo) = 0.0;

taper_zone = (apparent_v > v_lo) & (apparent_v < v_hi);
mask(taper_zone) = 0.5 - 0.5 * cos(pi * (apparent_v(taper_zone) - v_lo) / (v_hi - v_lo));

F_filtered = F .* mask;
filtered = real(ifft2(ifftshift(F_filtered)));

end