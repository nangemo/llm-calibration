"""Hand-checkable tests for the two metric functions.

Run:  python test_metrics.py
Each expected number below can be worked out on paper.
"""
import numpy as np

from calibration_eval import brier_score, expected_calibration_error


def close(a, b):
    return abs(a - b) < 1e-9


# Brier: certain and right -> 0
assert close(brier_score(np.array([[1.0, 0, 0, 0]]), np.array([0])), 0.0)
# Brier: certain and wrong -> (0-1)^2 + (1-0)^2 = 2
assert close(brier_score(np.array([[0, 1.0, 0, 0]]), np.array([0])), 2.0)
# Brier: uniform guess -> (0.25-1)^2 + 3 * 0.25^2 = 0.5625 + 0.1875 = 0.75
assert close(brier_score(np.array([[0.25] * 4]), np.array([2])), 0.75)
# Brier: average of the first two questions -> (0 + 2) / 2 = 1
assert close(brier_score(np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]]), np.array([0, 0])), 1.0)

# ECE: two questions both at 90% confidence, one right one wrong
# -> one bin, accuracy 0.5, confidence 0.9, gap 0.4, weight 1 -> 0.4
assert close(expected_calibration_error(np.array([0.9, 0.9]), np.array([1.0, 0.0])), 0.4)
# ECE: perfectly calibrated toy case -> 0
assert close(expected_calibration_error(np.array([1.0, 1.0]), np.array([1.0, 1.0])), 0.0)
# ECE: two bins, half the questions each
# bin ~0.3: acc 0, gap 0.3 ; bin ~0.8: acc 1, gap 0.2 -> 0.5*0.3 + 0.5*0.2 = 0.25
assert close(expected_calibration_error(np.array([0.3, 0.8]), np.array([0.0, 1.0])), 0.25)

print("All metric tests passed.")
