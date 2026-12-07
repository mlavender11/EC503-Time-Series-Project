function TT = load_and_clean()
%% Load hourly data
dataFn = 'LD2011_2014.txt';
opts = detectImportOptions(dataFn, ...
    'Delimiter', ';', 'DecimalSeparator', ',');
opts = setvartype(opts, 1, 'datetime');
opts = setvaropts(opts, 1, 'InputFormat', 'yyyy-MM-dd HH:mm:ss');
opts = setvartype(opts, 2:numel(opts.VariableNames), 'double');
T = readtable(dataFn, opts);
T.Properties.VariableNames{1} = 'Time';
TT = table2timetable(T, 'RowTimes', 'Time');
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
end