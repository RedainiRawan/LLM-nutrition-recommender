# Glucose Predictor

This module wraps the already-built external glucose prediction model.

## Integration Notes

- The external model accepts: `age`, `gender`, `weight`, `bmi`, `diabetes_duration`, `smoking_years`, and the last 20 CGM readings (5-min intervals).
- It returns predicted glucose at **t+30**, **t+60**, and **t+90** minutes.
- Replace the `raise NotImplementedError` in `glucose_predictor.py::predict()` with the actual call (local function import, REST call, or subprocess).
