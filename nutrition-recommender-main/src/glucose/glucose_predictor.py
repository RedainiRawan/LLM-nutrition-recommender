"""Glucose predictor using the trained Bidirectional-LSTM model."""

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from pydantic import BaseModel

from src.input.patient_profile import PatientProfile

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent.parent / "models"

GlucoseTrend = Literal["rising", "falling", "stable", "severe_hyperglycemia"]


class GlucosePrediction(BaseModel):
    """Predicted postprandial glucose values at three time horizons."""

    glucose_30min: float  # mg/dL
    glucose_60min: float  # mg/dL
    glucose_90min: float  # mg/dL
    trend: GlucoseTrend


def _classify_trend(
    current: float, pred_30: float, pred_60: float, pred_90: float
) -> GlucoseTrend:
    """Classify the glucose trajectory relative to the current reading.

    Priority order:
    1. severe_hyperglycemia — any predicted value ≥ 250 mg/dL
    2. rising / falling    — t+30 delta exceeds ±20 mg/dL
    3. stable              — change within ±20 mg/dL
    """
    if max(pred_30, pred_60, pred_90) >= 250.0:
        return "severe_hyperglycemia"
    delta = pred_30 - current
    if delta > 20.0:
        return "rising"
    if delta < -20.0:
        return "falling"
    return "stable"


@lru_cache(maxsize=1)
def _load_artifacts():
    import tensorflow as tf  # imported lazily so non-LSTM paths don't pay the cost

    model_path = MODELS_DIR / "lstm_glucose_model.keras"
    try:
        model = tf.keras.models.load_model(model_path)
    except TypeError:
        # Keras < 3.14 doesn't know the quantization_config kwarg that newer
        # versions serialize into Dense layer configs. Provide a shim so the
        # saved model can be loaded on older installs without retraining.
        class _CompatDense(tf.keras.layers.Dense):
            def __init__(self, *args, quantization_config=None, **kwargs):
                super().__init__(*args, **kwargs)

        model = tf.keras.models.load_model(
            model_path, custom_objects={"Dense": _CompatDense}
        )
    x_scaler = joblib.load(MODELS_DIR / "standard_scaler_transformer.pkl")
    y_scaler = joblib.load(MODELS_DIR / "y_standard_scaler.pkl")
    logger.info("LSTM model and scalers loaded from %s", MODELS_DIR)
    return model, x_scaler, y_scaler


def predict(patient: PatientProfile) -> GlucosePrediction:
    """Predict glucose at t+30/60/90 min using the trained Bidirectional-LSTM.

    Input layout expected by the ColumnTransformer (27 columns):
      cols  0-19 : CGM window (20 readings, 5-min intervals)
      col  20    : Patient Number placeholder — dropped by the scaler
      cols 21-25 : BMI, Age, Weight, Smoking history, Diabetes duration
      col  26    : Gender code (female=1, male=2)
    """
    model, x_scaler, y_scaler = _load_artifacts()

    # Build the 20-reading CGM window (pad at the front if < 20 readings available)
    readings = list(patient.cgm_readings)
    if len(readings) >= 20:
        window = readings[-20:]
    else:
        pad = [readings[0]] * (20 - len(readings))
        window = pad + readings

    gender_code = 1.0 if patient.gender == "female" else 2.0

    # Assemble the 27-column raw row that matches the training layout
    raw = np.array([[
        *window,                    # cols 0-19  — glucose window
        0.0,                        # col  20    — Patient Number (dropped by scaler)
        patient.bmi,                # col  21
        float(patient.age),         # col  22
        patient.weight,             # col  23
        float(patient.smoking_years),    # col  24
        float(patient.diabetes_duration),  # col  25
        gender_code,                # col  26
    ]])  # shape (1, 27)

    X_transformed = x_scaler.transform(raw)   # shape (1, 27)
    X_seq = X_transformed[:, :20]             # shape (1, 20) — glucose branch
    X_static = X_transformed[:, 20:]          # shape (1, 7)  — static branch

    y_scaled = model.predict([X_seq, X_static], verbose=0)   # shape (1, 3)
    y = y_scaler.inverse_transform(y_scaled)[0]               # real mg/dL values

    def clamp(v: float) -> float:
        return max(40.0, min(400.0, float(v)))

    g30, g60, g90 = clamp(y[0]), clamp(y[1]), clamp(y[2])
    return GlucosePrediction(
        glucose_30min=g30,
        glucose_60min=g60,
        glucose_90min=g90,
        trend=_classify_trend(patient.current_glucose, g30, g60, g90),
    )
