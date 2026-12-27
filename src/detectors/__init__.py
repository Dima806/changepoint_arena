"""Detectors, all built from scratch.

moving_average  the late baseline (smoothed line + raw threshold)
cusum           sequential cumulative-sum detector
bocpd           Bayesian online changepoint detection (run-length distribution)
pelt            offline optimal partitioning + binary segmentation

ruptures is used only to VALIDATE pelt (in tests and notebooks), never inside a detector.
"""
