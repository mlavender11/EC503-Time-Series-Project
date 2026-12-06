%% GBT (Gradient-Boosted Trees) model for electricity demand forecasting
% Builds lag + Fourier feature matrix, trains a gradient-boosted ensemble
% (LSBoost), and saves gbt_models.mat for use by RollingEval.m / refit.m.
%
% Features (7 columns):
%   y(t-1), y(t-7), sin(2pi*t/m), cos(2pi*t/m),
%   sin(4pi*t/m), cos(4pi*t/m), isSunday(t)
% Target: y(t), normalized

clear;
clc;
close all;

%% Load & clean data  (same 30-line setup as SARIMA.m)
opts = detectImportOptions('LD2011_2014.txt', ...
                           'Delimiter', ';', 'DecimalSeparator', ',');
opts = setvartype(opts, 1, 'datetime');
opts = setvaropts(opts, 1, 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
T  = readtable('LD2011_2014.txt', opts);
T.Properties.VariableNames{1} = 'Time';
TT = table2timetable(T, 'RowTimes', 'Time');

client = 'MT_103';
x      = TT(:, client);
first  = find(x.(client) > 0, 1);
x      = x(first:end, :);
xd     = retime(x, 'hourly', 'mean');

cutoff    = datetime(2014, 1, 1);
tAll      = xd.Time;
yAll      = xd.(client);
trainIdx  = tAll < cutoff;
testIdx   = tAll >= cutoff;

timeTrain  = tAll(trainIdx);
yTrainRaw = yAll(trainIdx);
timeTest   = tAll(testIdx);
yTestRaw  = yAll(testIdx);

yTrainMean = mean(yTrainRaw);
yTrainStd  = std(yTrainRaw);
yTrain     = (yTrainRaw - yTrainMean) / yTrainStd;
yTest      = (yTestRaw  - yTrainMean) / yTrainStd;

K  = 2;
m  = 24;
t0 = timeTrain(1);

%% Build feature matrix
% min lag = 7 -> start training from day 8
lags    = [1 24];
maxlag  = max(lags);
n       = numel(yTrain);

tTrain  = hours(timeTrain - t0);
Xfour   = fourierX(tTrain, K, m);
Xsun    = double(weekday(timeTrain) == 1);   % 1 = Sunday

N    = n - maxlag;
Xgbt = zeros(N, numel(lags) + 2 * K + 1);
ygbt = zeros(N, 1);
for i = 1:N
    ti              = i + maxlag;
    Xgbt(i, 1:2)   = yTrain(ti - lags);     % lag features
    Xgbt(i, 3:6)   = Xfour(ti, :);          % Fourier features
    Xgbt(i, 7)     = Xsun(ti);              % Sunday indicator
    ygbt(i)        = yTrain(ti);
end

%% Train GBT
fprintf('Training GBT ... ');
gbm = fitrensemble(Xgbt, ygbt, 'Method', 'LSBoost', 'NumLearningCycles', 100);
fprintf('done.\n');

%% Quick test-set sanity check (1-step ahead, in-sample horizon)
nTe   = numel(yTest);
yAll_ = [yTrain; yTest];
tAll_ = [timeTrain; timeTest];
tAllN = hours(tAll_ - t0);
XfAll = fourierX(tAllN, K, m);
XsAll = double(weekday(tAll_) == 1);

Xtest = zeros(nTe, 7);
ytest = zeros(nTe, 1);
for i = 1:nTe
    ti        = n + i;
    Xtest(i, 1:2) = yAll_(ti - lags);
    Xtest(i, 3:6) = XfAll(ti, :);
    Xtest(i, 7)   = XsAll(ti);
    ytest(i)     = yAll_(ti);
end
mse1 = mean((predict(gbm, Xtest) - ytest).^2);
fprintf('Test-set 1-step normalized MSE: %.4f\n', mse1);

%% Save
models = {'GBT (Fourier+Sunday)', ...
          struct('type', 'GBT', 'net', gbm, 'lags', [1 24], 'K', K, 'm', m), ...
          []};

save('gbt_models.mat', 'models', ...
     'yTrain', 'yTest', 'yTrainRaw', 'yTestRaw', ...
     'timeTrain', 'timeTest', 'yTrainMean', 'yTrainStd', 'K', 'm');
fprintf('Saved gbt_models.mat\n');

%% Helper
function X = fourierX(t, K, m)
    t = t(:);
    X = zeros(numel(t), 2 * K);
    for k = 1:K
        X(:, 2 * k - 1) = sin(2 * pi * k * t / m);
        X(:, 2 * k)   = cos(2 * pi * k * t / m);
    end
end
