function R = make_results_table(model, split, t, Y, F, origins, seriesNames)
%MAKERESULTSTABLE  Standard long-format results table for any forecasting model.
%
%   R = makeResultsTable(model, split, t, Y, F, origins, seriesNames)
%
%   model       - model name, e.g. "Naive"
%   split       - "val" or "test"
%   t           - datetime column vector (all hours)
%   Y           - actuals, numel(t) x nSeries
%   F           - forecasts, H x nOrigins x nSeries
%                 F(h, i, s) = forecast for series s, made at origin i,
%                 for target hour origins(i) + h - 1
%   origins     - row indices into t of each forecast origin (first target hour)
%   seriesNames - string array of series names (length nSeries)
%
%   One row per (series, origin, horizon) with columns:
%   Model | Split | Series | Origin | Time | Horizon | Actual | Forecast

[H, nO, nS] = size(F);
assert(nO == numel(origins), 'F has %d origins but origins has %d', nO, numel(origins));
assert(nS == numel(seriesNames), 'F has %d series but %d names given', nS, numel(seriesNames));

[hh, oo, ss] = ndgrid(1:H, 1:nO, 1:nS);   % same order as F(:)
origins = origins(:);
seriesNames = string(seriesNames(:));
tgtIdx = origins(oo(:)) + hh(:) - 1;

n = numel(hh);
R = table();
R.Model    = repmat(string(model), n, 1);
R.Split    = repmat(string(split), n, 1);
R.Series   = seriesNames(ss(:));
R.Origin   = t(origins(oo(:)));
R.Time     = t(tgtIdx);
R.Horizon  = hh(:);
R.Actual   = Y(sub2ind(size(Y), tgtIdx, ss(:)));
R.Forecast = F(:);
end