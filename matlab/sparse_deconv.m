function refl_est = sparse_deconv(traces, wavelet, lambda, n_iter)
% SPARSE_DECONV  Sparse-spike deconvolution via FISTA (Beck & Teboulle,
% 2009), independently per trace.
%
%   refl_est = sparse_deconv(traces, wavelet, lambda, n_iter)
%
% Solves, for each trace (column) b of `traces`:
%
%   minimize_x   0.5 * || A*x - b ||_2^2 + lambda * ||x||_1
%
% where A is convolution with `wavelet` in 'valid' mode. Unlike plain
% least-squares (Wiener) deconvolution, the L1 penalty drives most of
% the reflectivity estimate to exact zero, recovering a small number of
% resolved reflectors rather than a smeared, ringy estimate -- this is
% the standard sparse-spike formulation used when the assumption is a
% blocky, sparse earth reflectivity.
%
% Inputs
%   traces    n_samples x n_traces matrix, each column one trace
%   wavelet   column vector, the (assumed known / estimated) source
%             wavelet, length m
%   lambda    L1 regularization weight. Larger lambda -> sparser,
%             lower-amplitude estimate; too large drives the estimate
%             to all zeros. Start around 0.05x the trace's own RMS
%             amplitude and adjust from there.
%   n_iter    number of FISTA iterations (typically 100-300 for this
%             problem size is enough to converge to a stable support)
%
% Output
%   refl_est  (n_samples + m - 1) x n_traces sparse reflectivity
%             estimate. It is longer than the input trace because the
%             forward model is A*x = conv(x, wavelet, 'valid'), which
%             requires x to extend m-1 samples beyond the trace so the
%             convolution is well-defined at the trace's edges -- this
%             is what makes the adjoint operator below exact (see note).
%
% Implementation note on the forward/adjoint pair
%   The forward operator here is deliberately 'valid' convolution
%   (A*x = conv(x, wavelet, 'valid')), whose exact adjoint is FULL
%   correlation (A'*y = conv(y, flip(wavelet), 'full')) -- this pair
%   satisfies <A*x, y> = <x, A'*y> to machine precision (verified
%   numerically during development). An earlier version of this
%   function used 'same'-mode convolution with a hand-matched 'same'-
%   mode correlation as the adjoint, which is NOT exact due to
%   ambiguous edge-cropping in 'same' mode -- it silently degraded
%   FISTA's convergence guarantees. Use 'valid'/'full', not 'same', if
%   modifying this.

if nargin < 4
    n_iter = 200;
end

wavelet = wavelet(:);
m = length(wavelet);
[n_samples, n_traces] = size(traces);
n_refl = n_samples + m - 1;

A  = @(x) conv_valid_cols(x, wavelet);        % n_refl x n_traces -> n_samples x n_traces
At = @(y) conv_full_cols(y, flipud(wavelet)); % n_samples x n_traces -> n_refl x n_traces

% Lipschitz constant of A'A via power iteration (shared across all
% traces since A is the same convolution operator for each column)
z = randn(n_refl, 1);
for k = 1:30
    z = At(A(z));
    z = z / norm(z);
end
L = norm(At(A(z)));

x = zeros(n_refl, n_traces);
z = x;
t = 1;

for k = 1:n_iter
    grad = At(A(z) - traces);
    x_new = soft_threshold(z - grad / L, lambda / L);

    t_new = (1 + sqrt(1 + 4*t^2)) / 2;
    z = x_new + ((t - 1) / t_new) * (x_new - x);

    x = x_new;
    t = t_new;
end

refl_est = x;

end


function y = soft_threshold(v, thresh)
    y = sign(v) .* max(abs(v) - thresh, 0);
end


function y = conv_valid_cols(x, h)
    % 'valid'-mode convolution applied independently to each column of x
    n_out = size(x, 1) - length(h) + 1;
    y = zeros(n_out, size(x, 2));
    for j = 1:size(x, 2)
        y(:, j) = conv(x(:, j), h, 'valid');
    end
end


function y = conv_full_cols(x, h)
    % 'full'-mode convolution applied independently to each column of x
    n_out = size(x, 1) + length(h) - 1;
    y = zeros(n_out, size(x, 2));
    for j = 1:size(x, 2)
        y(:, j) = conv(x(:, j), h, 'full');
    end
end