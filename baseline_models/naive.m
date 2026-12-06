%% naive.m
% naive/baseline model, predicts the next day using the same time last week
close all; clear; clc;
load('dataset_loading/selected_clients.mat')

%% Run naive
H = 24;
Y = selected.Variables;
t = selected.Time;
seriesNames = string(selected.Properties.VariableNames);
numClients = size(Y, 2);

testIdx = splitIdx.test;
origins = testIdx(hour(t(testIdx)) == 0);   % midnight rows
numOrigins = numel(origins);

F = nan(H, numOrigins, numClients);
for i = 1:numClients
    vals = Y(:, i);
    for d = 1:numOrigins
        o = origins(d);
        target = o:o+H-1;                % 00:00 .. 23:00 that day
        F(:, d, i) = vals(target - 168); % same hour, one week earlier
    end
end

R = make_results_table("WeeklyNaive", "test", t, Y, F, origins, seriesNames);

if ~isfolder('results'), mkdir('results'); end
save(fullfile('results', 'WeeklyNaive.mat'), 'R');
fprintf('WeeklyNaive: %d rows saved\n', height(R));