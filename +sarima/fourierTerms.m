function F = fourierTerms(t, period, K)
% Sine/cosine pairs for a cycle of length period.
F = zeros(numel(t), 2*K);
for k = 1:K
    F(:, 2*k-1) = sin(2*pi*k*t/period);
    F(:, 2*k)   = cos(2*pi*k*t/period);
end
end