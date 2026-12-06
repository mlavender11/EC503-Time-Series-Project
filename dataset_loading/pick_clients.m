%% pick_clients.m
% 1. Load raw data (15-min) and aggregate to hourly
% 2. Fix daylight-savings errors
% 3. Keep 2012-01-01 ... 2014-12-31 and split by calendar:
%    train (2012-01..2013-06), val (2013-07..2013-12), test (2014)
% 4. Drop clients with > 1% zero hours (pre-test data only)
% 5. Pick numClientsToKeep clients at random with a fixed seed
clear; clc; close all;
rng(1);
%%
dataFn = '../LD2011_2014.txt';
startDate = datetime(2012,1,1);
trainEnd  = datetime(2013,7,1);   % train: 2012-01-01 .. 2013-06-30
valEnd    = datetime(2014,1,1);   % val:   2013-07-01 .. 2013-12-31
endDate   = datetime(2015,1,1);   % test:  2014-01-01 .. 2014-12-31 (exclusive end)
maxZeroFraction = 0.01; % drop clients with > 1% zero hours
numClientsToKeep = 5; % number of clients to choose
%% Load hourly data
opts = detectImportOptions(dataFn, ...
    'Delimiter', ';', 'DecimalSeparator', ',');
opts = setvartype(opts, 1, 'datetime');
opts = setvaropts(opts, 1, 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
opts = setvartype(opts, 2:numel(opts.VariableNames), 'double');
T = readtable(dataFn, opts);
T.Properties.VariableNames{1} = 'Time';
TT = table2timetable(T, 'RowTimes', 'Time');
clear T
%% Aggregate to hourly
% Timestamps mark the end of each 15-min interval
% Shift to interval start so each hourly bin holds its own four readings.
TT.Time = TT.Time - minutes(15);
TT = retime(TT, 'hourly', 'mean'); % mean kW over the hour = kWh in that hour
%% Fix daylight-saving errors
X = TT.Variables;
t = TT.Time;
% March: the 01:00-02:00 hour is zero for every client -> interpolate
marIdx = find(month(t) == 3 & sum(X, 2) == 0);
for k = marIdx'
    X(k, :) = (X(k-1, :) + X(k+1, :)) / 2;
end
% October: the 01:00-02:00 hour holds two hours of consumption -> halve
for y = unique(year(t))'
    d = datetime(y, 10, 31);
    while weekday(d) ~= 1 % 1 = Sunday; step back to the last Sunday
        d = d - days(1);
    end
    k = find(t == d + hours(1));
    X(k, :) = X(k, :) / 2;
end
TT.Variables = X;
clear X t
%% Keep 2012-2014 and Train/Validate/Test splits
% Many clients are not connected until 2012
TT = TT(timerange(startDate, endDate), :); % [startDate, endDate)
t = TT.Time;
splitIdx = struct( ...
    'train', find(t <  trainEnd), ...
    'val',   find(t >= trainEnd & t < valEnd), ...
    'test',  find(t >= valEnd));
splitIdx.trainval = [splitIdx.train; splitIdx.val];   % refit set for the test
fprintf('Train %d h | Val %d h | Test %d h\n', ...
    numel(splitIdx.train), numel(splitIdx.val), numel(splitIdx.test));
%% Drop clients with too many zeros (pre-test data only)
Xtrain = TT{splitIdx.trainval, :};
zeroFrac = mean(Xtrain == 0, 1);
okIdx = find(zeroFrac <= maxZeroFraction);
fprintf('%d of %d clients kept\n', numel(okIdx), width(TT));
%% Pick Random Clients
selIdx = sort(okIdx(randperm(numel(okIdx), numClientsToKeep)));
selected = TT(:, selIdx);
names = string(selected.Properties.VariableNames(:));
meanKW = mean(Xtrain(:, selIdx))';
cv = std(Xtrain(:, selIdx))' ./ meanKW;
summaryTbl = table(names, meanKW, cv, ...
    'VariableNames', {'Client', 'MeanKW', 'CV'});
disp(summaryTbl);
%% Save
splitRange = struct( ...
    'train',    timerange(startDate, trainEnd), ...   % 2012-01-01 .. 2013-06-30
    'val',      timerange(trainEnd,  valEnd), ...     % 2013-07-01 .. 2013-12-31
    'test',     timerange(valEnd,    endDate));    % 2014-01-01 .. 2014-12-31

save('selected_clients.mat', 'selected', 'splitIdx', 'summaryTbl', ...
    'splitRange', 'trainEnd', 'valEnd')
%% Plot one training week per client
wk = find(selected.Time >= datetime(2013,3,4), 1) + (0:167); % Mon 4 Mar 2013
figure('Color', 'w');
tiledlayout(numClientsToKeep, 1, 'TileSpacing', 'compact');
for s = 1:numClientsToKeep
    nexttile;
    plot(selected.Time(wk), selected{wk, s});
    title(sprintf('%s | mean %.0f kW, CV %.2f', names(s), meanKW(s), cv(s)), ...
        'FontSize', 9, 'Interpreter', 'none');
    ylabel('kW'); grid on;
end
%% Weekly means with split boundaries
W = retime(selected(:, 1:numClientsToKeep), 'weekly', 'mean');
figure; plot(W.Time, W.Variables);
legend(W.Properties.VariableNames, 'Interpreter', 'none');
xline([trainEnd valEnd], 'k--', {'val start', 'test start'}, ...
    'HandleVisibility', 'off');
ylabel('Weekly mean kW'); grid on;