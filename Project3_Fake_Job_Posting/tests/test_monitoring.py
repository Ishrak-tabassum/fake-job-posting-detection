import numpy as np
from src.monitoring import calculate_psi

def test_psi_same_distribution_is_near_zero():
    values = np.array([0, 1] * 100)
    psi = calculate_psi(values, values)
    assert abs(psi) < 1e-8

def test_psi_detects_distribution_change():
    reference = np.array([0] * 90 + [1] * 10)
    current = np.array([0] * 50 + [1] * 50)
    assert calculate_psi(reference, current) > 0.1

def test_psi_returns_nan_for_empty_input():
    assert np.isnan(calculate_psi([], [1, 2, 3]))
