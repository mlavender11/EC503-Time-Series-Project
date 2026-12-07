%% sarimax_hourly.m
% Hourly regression with SARIMA errors (regARIMA), day-ahead rolling forecasts.
%
% Regressors (all calendar-based, so known in advance -> no leakage)
%   - Daily Fourier   (period 24 h,    Kd harmonics)  -> shape of the day
%   - Weekly Fourier  (period 168 h,   Kw harmonics)  -> weekday differences
%   - Yearly Fourier  (period 8766 h,  Ky harmonics)  -> summer/winter level
%   - Off-day dummy   (Sunday or holiday)             -> level shift
%   - Off-day x daily Fourier                         -> different daily
%                                                        shape on off days
% Errors: ARIMA with short AR lags + seasonal AR lags (24 and/or 168)
%
% Protocol
%   1. Tune: for each client, fit each candidate on TRAIN, forecast every
%      validation day (24 h ahead, parameters fixed), score by MASE.
%   2. Refit the best candidate on TRAIN + VAL.
%   3. Forecast every test day with fixed parameters, conditioning on all
%      data before that midnight.
%   4. Save val + test forecasts with makeResultsTable -> results/SARIMAX.mat
%
% Requires the Econometrics Toolbox (regARIMA).
clear; clc; close all;

load('../dataset_loading/selected_clients.mat', 'selected', 'splitIdx');

%% Settings
H = 24;        % forecast horizon (hours)
nPre = 1008;      % presample hours passed to forecast (6 weeks >= max lag 170)

cfg.t0 = datetime(2012,1,1);   % time origin for Fourier terms
cfg.Kd = 4;                    % daily harmonics
cfg.Kw = 3;                    % weekly harmonics (keep < 7: k=7 duplicates daily k=1)
cfg.Ky = 2;                    % yearly harmonics (your daily model's elbow)

% Candidate error models (lags in hours)
candidates = struct( ...
    'name', {"AR(1,2)", "AR(1,2) x SAR(24)", "AR(1,2) x SAR(24,168)"}, ...
    'AR',   {[1 2],     [1 2],               [1 2]}, ...
    'SAR',  {[],        24,                  [24 168]}, ...
    'MA',   {[],        [],                  []});

%% Data and regressors
Y = selected.Variables;
t = selected.Time;
seriesNames = string(selected.Properties.VariableNames);
nS = numel(seriesNames);

X = buildRegressors(t, portugueseHolidays(), cfg);
fprintf('%d regressors\n', size(X, 2));

origVal  = splitIdx.val(hour(t(splitIdx.val)) == 0);
origTest = splitIdx.test(hour(t(splitIdx.test)) == 0);

%% Tune on validation, then refit and forecast test
Fval  = nan(H, numel(origVal),  nS);
Ftest = nan(H, numel(origTest), nS);
tuning = table();
finalModels = cell(nS, 1);
chosen = strings(nS, 1);

for s = 1:nS
    y = Y(:, s);
    fprintf('\n=== %s ===\n', seriesNames(s));

    % ---- Tuning: fit on train, score on validation ----
    tr = splitIdx.train;
    mu = mean(y(tr)); sd = std(y(tr));
    z  = (y - mu) / sd;                                    % normalize w/ train stats
    scale = mean(abs(y(tr(169:end)) - y(tr(1:end-168)))); % MASE denominator
    yA = y(origVal' + (0:H-1)');                           % H x nVal actuals

    bestMASE = Inf;
    for c = 1:numel(candidates)
        tic;
        Mdl = fitRegSARIMA(z(tr), X(tr, :), candidates(c));
        yF  = rollingForecast(Mdl, z, X, origVal, H, nPre) * sd + mu;
        mase = mean(abs(yA(:) - yF(:))) / scale;
        sec = toc;

        fprintf('  %-24s val MASE %.3f  (%.0f s)\n', candidates(c).name, mase, sec);
        tuning = [tuning; table(seriesNames(s), candidates(c).name, mase, sec, ...
            'VariableNames', {'Series', 'Candidate', 'ValMASE', 'Seconds'})]; %#ok<AGROW>

        if mase < bestMASE
            bestMASE = mase; bestC = c; Fval(:, :, s) = yF;
        end
    end
    chosen(s) = candidates(bestC).name;
    fprintf('  -> chosen: %s\n', chosen(s));

    % ---- Final: refit on train + val, forecast test ----
    tv = splitIdx.trainval;
    mu = mean(y(tv)); sd = std(y(tv));
    z  = (y - mu) / sd;
    Mdl = fitRegSARIMA(z(tv), X(tv, :), candidates(bestC));
    Ftest(:, :, s) = rollingForecast(Mdl, z, X, origTest, H, nPre) * sd + mu;
    finalModels{s} = Mdl;
end

%% Save
R = [makeResultsTable("SARIMAX", "val",  t, Y, Fval,  origVal,  seriesNames);
     makeResultsTable("SARIMAX", "test", t, Y, Ftest, origTest, seriesNames)];

info = struct('model', "SARIMAX", 'cfg', cfg, 'chosen', chosen, ...
              'seriesNames', seriesNames, 'created', datetime('now'));
if ~isfolder('results'), mkdir('results'); end
save(fullfile('results', 'SARIMAX.mat'), 'R', 'info');
save('sarimax_tuning.mat', 'tuning', 'finalModels', 'chosen', 'cfg', 'candidates');

disp(' '); disp(tuning);
fprintf('Saved results/SARIMAX.mat (%d rows) and sarimax_tuning.mat\n', height(R));

%% ========================================================================
%  Local functions
%  ========================================================================
function X = buildRegressors(t, holidays, cfg)
    th  = hours(t - cfg.t0);                     % hours since time origin
    Xd  = fourierTerms(th, 24,   cfg.Kd);
    Xw  = fourierTerms(th, 168,  cfg.Kw);
    Xy  = fourierTerms(th, 8766, cfg.Ky);        % 365.25 * 24
    off = double(weekday(t) == 1 | ...
                 ismember(dateshift(t, 'start', 'day'), holidays));
    X = [Xd, Xw, Xy, off, off .* Xd];
end

function F = fourierTerms(tt, m, K)
    F = zeros(numel(tt), 2*K);
    for k = 1:K
        F(:, 2*k-1) = sin(2*pi*k*tt/m);
        F(:, 2*k)   = cos(2*pi*k*tt/m);
    end
end

function hol = portugueseHolidays()
% National holidays 2012-2014, plus Dec 24 and Dec 31 (not official, but
% load drops). Corpus Christi, Oct 5, Nov 1 and Dec 1 were suspended
% 2013-2015, so they only count in 2012.
    md = [1 1; 4 25; 5 1; 6 10; 8 15; 12 8; 12 24; 12 25; 12 31];
    hol = datetime.empty(0, 1);
    for y = 2012:2014
        hol = [hol; datetime(y, md(:,1), md(:,2))]; %#ok<AGROW>
    end
    hol = [hol;
           datetime(2012,4,6); datetime(2013,3,29); datetime(2014,4,18); % Good Friday
           datetime(2012,6,7); datetime(2012,10,5);                      % 2012 only
           datetime(2012,11,1); datetime(2012,12,1)];
end

function EstMdl = fitRegSARIMA(y, X, spec)
    args = {};
    if ~isempty(spec.AR),  args = [args {'ARLags',  spec.AR}];  end
    if ~isempty(spec.MA),  args = [args {'MALags',  spec.MA}];  end
    if ~isempty(spec.SAR), args = [args {'SARLags', spec.SAR}]; end
    Mdl = regARIMA(args{:});                     % intercept included
    EstMdl = estimate(Mdl, y, 'X', X, 'Display', 'off');
end

function yF = rollingForecast(EstMdl, y, X, origins, H, nPre)
% Fixed parameters; for each origin, condition on the nPre hours before it.
% Future regressors are calendar terms, known in advance.
    yF = nan(H, numel(origins));
    for d = 1:numel(origins)
        o   = origins(d);
        pre = (o - nPre):(o - 1);
        yF(:, d) = forecast(EstMdl, H, 'Y0', y(pre), ...
                            'X0', X(pre, :), 'XF', X(o:o+H-1, :));
    end
end