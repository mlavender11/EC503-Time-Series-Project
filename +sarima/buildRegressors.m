function [Xd, Xw, Xy] = buildRegressors(t, cfg)
% Calendar regressors for the hourly regression model.
th  = hours(t - cfg.t0); % hours since time origin
Xd  = sarima.fourierTerms(th, 24, cfg.Kd);
Xw  = sarima.fourierTerms(th, 168, cfg.Kw); % 7 * 24
Xy  = sarima.fourierTerms(th, 8766, cfg.Ky); % 365.25 * 24
end
