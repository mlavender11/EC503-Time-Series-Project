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
% Sliding window: input  y(i:i+window_len-1), target y(i+1:i+window_len)
% Stored as [1 x window_len x window_count] for trainNetwork
window_len   = 168;                       % 1 week of hourly data
N        = numel(yTrain);
window_count = N - window_len;

XL = zeros(1, window_len, window_count, 'single');
YL = zeros(1, window_len, window_count, 'single');
for i = 1:window_count
    XL(1, :, i) = yTrain(i:i + window_len - 1);
    YL(1, :, i) = yTrain(i + 1:i + window_len);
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
              lstmLayer(64, 'OutputMode', 'sequence')
              fullyConnectedLayer(1)
              regressionLayer];
lstmNet = trainNetwork(XL, YL, lstmLayers, opts_train);
fprintf('done.\n');

%% GRU
fprintf('Training GRU  ... ');
gruLayers = [ ...
             sequenceInputLayer(1)
             gruLayer(64, 'OutputMode', 'sequence')
             fullyConnectedLayer(1)
             regressionLayer];
gruNet = trainNetwork(XL, YL, gruLayers, opts_train);
fprintf('done.\n');

%% Quick test-set sanity check (1-step ahead)
L = 28;   % warm-up length used in forecasting
yAll_ = [yTrain; yTest];
nTe   = numel(yTest);

rmse1step = @(net) evalRMSE(net, yTrain, yTest, L);
fprintf('LSTM test 1-step RMSE (norm): %.4f\n', rmse1step(lstmNet));
fprintf('GRU  test 1-step RMSE (norm): %.4f\n', rmse1step(gruNet));

%% Save
models = { ...
          'LSTM', struct('type', 'LSTM', 'net', lstmNet, 'L', 28), []
          'GRU',  struct('type', 'GRU', 'net', gruNet, 'L', 28), [] };

save('lstm_models.mat', 'models', ...
     'yTrain', 'yTest', 'yTrainRaw', 'yTestRaw', ...
     'timeTrain', 'timeTest', 'yTrainMean', 'yTrainStd');
fprintf('Saved lstm_models.mat\n');

%% Helper: 1-step-ahead RMSE on test set
function r = evalRMSE(net, yTrain, yTest, L)
    nTe   = numel(yTest);
    yAll_ = [yTrain; yTest];
    errs  = zeros(nTe, 1);
    for i = 1:nTe
        idx    = numel(yTrain) + i;
        warmup = yAll_(idx - L:idx - 1);
        net2   = resetState(net);
        warmSeq   = reshape(warmup(1:end - 1), 1, 1, L - 1);
        [net2, ~] = predictAndUpdateState(net2, warmSeq);
        [~, yhat] = predictAndUpdateState(net2, reshape(warmup(end), 1, 1, 1));
        errs(i)   = double(yhat) - yAll_(idx);
    end
    r = sqrt(mean(errs.^2));
end
