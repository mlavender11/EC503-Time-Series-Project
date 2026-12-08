%% LSTM + GRU models for electricity demand forecasting
% Trains two univariate sequence-to-sequence models on normalized daily
% electricity demand and saves lstm_models.mat for use by RollingEval.m.
%
% Architecture (LSTM & GRU):
%   sequenceInputLayer(1) -> lstmLayer/gruLayer(64, 'sequence') ->
%   fullyConnectedLayer(1) -> regressionLayer
%
% Training: Adam, 50 epochs, batch = 1, no shuffle

clear;
clc;
close all;

%% Load & clean data  (same setup as SARIMA.m)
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

cutoff   = datetime(2014, 1, 1);
tAll     = xd.Time;
yAll     = xd.(client);
trainIdx = tAll < cutoff;
testIdx  = tAll >= cutoff;

timeTrain  = tAll(trainIdx);
yTrainRaw = yAll(trainIdx);
timeTest   = tAll(testIdx);
yTestRaw  = yAll(testIdx);

yTrainMean = mean(yTrainRaw);
yTrainStd  = std(yTrainRaw);
yTrain     = (yTrainRaw - yTrainMean) / yTrainStd;
yTest      = (yTestRaw  - yTrainMean) / yTrainStd;

%% Prepare training sequences
% Sliding window: input  y(i:i+window_len-1), target y(i+window_len:i+window_len+horizon-1)
% Stored as [1 x window_len x window_count] / [horizon x window_count] for trainNetwork
window_len   = 168;                       % 1 week of hourly data
horizon      = 24;                        % direct 24-hour forecast
N        = numel(yTrain);
window_count = N - window_len - horizon + 1;

XL = zeros(1, window_len, window_count, 'single');
YL = zeros(horizon, window_count, 'single');
for i = 1:window_count
    XL(1, :, i) = yTrain(i:i + window_len - 1);
    YL(:, i)    = yTrain(i + window_len : i + window_len + horizon - 1);
end

%% Training options
opts_train = trainingOptions('adam', ...
                             'MaxEpochs',    50, ...
                             'MiniBatchSize', 32, ...
                             'Shuffle',      'every-epoch', ...
                             'Verbose',      false, ...
                             'Plots',        'none');

%% LSTM
fprintf('Training LSTM ... ');
lstmLayers = [ ...
              sequenceInputLayer(1)
              lstmLayer(64, 'OutputMode', 'last')
              fullyConnectedLayer(horizon)
              regressionLayer];
lstmNet = trainNetwork(XL, YL, lstmLayers, opts_train);
fprintf('done.\n');

%% GRU
fprintf('Training GRU  ... ');
gruLayers = [ ...
             sequenceInputLayer(1)
             gruLayer(64, 'OutputMode', 'last')
             fullyConnectedLayer(horizon)
             regressionLayer];
gruNet = trainNetwork(XL, YL, gruLayers, opts_train);
fprintf('done.\n');

%% Save
models = { ...
          'LSTM', struct('type', 'LSTM', 'net', lstmNet, 'horizon', horizon, 'window', window_len), []
          'GRU',  struct('type', 'GRU',  'net', gruNet,  'horizon', horizon, 'window', window_len), [] };

save('lstm_models.mat', 'models', ...
     'yTrain', 'yTest', 'yTrainRaw', 'yTestRaw', ...
     'timeTrain', 'timeTest', 'yTrainMean', 'yTrainStd');
fprintf('Saved lstm_models.mat\n');

