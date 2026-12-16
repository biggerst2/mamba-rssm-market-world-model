"""MWM v2.1 — Decision Model (Component 5).

Decision layer that sits atop the world model. Legacy LightGBM models are still
supported, but new work is moving toward a small neural utility head.

Modules:
    features   — Feature vector assembly from upstream components
    labels     — Triple-barrier + tradability label construction
    thresholds — Ex ante threshold calibration
    model      — Legacy 5-head LightGBM training and inference
    neural_model — Neural utility head training and inference
    backend    — Runtime backend detection and loading
    validation — CPCV, BHY, PBO, DSR validation suite
"""
