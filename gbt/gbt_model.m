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

%% Load & clean data  (UPDATES - same as sarimax_live.m - adjusts for DST and other errors)
TT = dataset_loading.load_and_clean();  % cleans and aggregates to hourly
clientName = 'MT_103';
client = TT(:, clientName);

y = client.(clientName);
t = client.Time;

% Trim to client start date
first = find(y > 0, 1);
t = t(first:end, :); 
y = y(first:end, :);

% Train, validate, test split
trainStart = datetime(2012, 1, 1);
trainEnd = datetime(2013, 1, 1);
trainIdx = t >= trainStart & t < trainEnd;
yTrainRaw = y(trainIdx); tTrain = t(trainIdx);

valStart = datetime(2013, 1, 1);
valEnd = datetime(2014, 1, 1);
valIdx = t >= valStart & t < valEnd;
yValRaw = y(valIdx); tVal = t(valIdx);

testStart = datetime(2014, 1, 1);
testEnd = t(end);
testIdx = t >= testStart & t <= testEnd;
yTestRaw = y(testIdx); tTest = t(testIdx);

yTrainMean = mean(yTrainRaw);
yTrainStd  = std(yTrainRaw);
yTrain     = (yTrainRaw - yTrainMean) / yTrainStd;
yTest      = (yTestRaw  - yTrainMean) / yTrainStd;

K  = 2;
m  = 24;
t0 = tTrain(1);

%% Build feature matrix
lags    = [1 24];
maxlag  = max(lags);
n       = numel(yTrain);

tTrainRelative  = hours(tTrain - t0);
Xfour   = fourierX(tTrainRelative, K, m);
Xsun    = double(weekday(tTrain) == 1);   % 1 = Sunday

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
tAll_ = [tTrain; tTest];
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
     'tTrain', 'tTest', 'yTrainMean', 'yTrainStd', 'K', 'm');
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
