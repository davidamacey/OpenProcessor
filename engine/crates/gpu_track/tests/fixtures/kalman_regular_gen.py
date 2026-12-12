"""Writes kalman_regular.json: the oracle of the aspect-ratio filter in tests/kalman.rs.

Usage: python -I kalman_regular_gen.py <output json>

The numbers are those of the DeepSORT Kalman filter (Wojke, Bewley and Paulus, ICIP 2017, arXiv
1703.07402), computed here by a transcription of the equations of its reference file
deep_sort/kalman_filter.py (nwojke/deep_sort, GPL-3.0, commit
f08cf1dc470eeb1cd2add1cbf077d95ac6c48aab, blob 787a76e6a43870a9538647b51fda6a5254ce2d43): the
constants and formulas below follow that file's `initiate`, `predict`, `project`, `update` and
`gating_distance`, in numpy with a Cholesky solve as the reference does. The reference file itself
is neither copied into this tree nor run by this script. To check the transcription against the
reference, run the file from a checkout kept out of this tree and compare its means, covariances
and distances with the fixture's.
"""

import json
import sys
from pathlib import Path

import numpy as np
import scipy.linalg


WEIGHT_POSITION = 1.0 / 20
WEIGHT_VELOCITY = 1.0 / 160
NDIM = 4


def measurement(box):
    """(left, top, width, height) to (centre x, centre y, aspect ratio w/h, height)."""
    left, top, width, height = box
    return np.array([left + width / 2, top + height / 2, width / height, height])


def initiate(z):
    mean = np.r_[z, np.zeros_like(z)]
    std = [
        2 * WEIGHT_POSITION * z[3],
        2 * WEIGHT_POSITION * z[3],
        1e-2,
        2 * WEIGHT_POSITION * z[3],
        10 * WEIGHT_VELOCITY * z[3],
        10 * WEIGHT_VELOCITY * z[3],
        1e-5,
        10 * WEIGHT_VELOCITY * z[3],
    ]
    return mean, np.diag(np.square(std))


def motion_matrix():
    matrix = np.eye(2 * NDIM)
    for i in range(NDIM):
        matrix[i, NDIM + i] = 1.0
    return matrix


def predict(mean, cov):
    std_pos = [
        WEIGHT_POSITION * mean[3],
        WEIGHT_POSITION * mean[3],
        1e-2,
        WEIGHT_POSITION * mean[3],
    ]
    std_vel = [
        WEIGHT_VELOCITY * mean[3],
        WEIGHT_VELOCITY * mean[3],
        1e-5,
        WEIGHT_VELOCITY * mean[3],
    ]
    motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
    f = motion_matrix()
    return f @ mean, f @ cov @ f.T + motion_cov


def project(mean, cov):
    std = [WEIGHT_POSITION * mean[3], WEIGHT_POSITION * mean[3], 1e-1, WEIGHT_POSITION * mean[3]]
    h = np.eye(NDIM, 2 * NDIM)
    return h @ mean, h @ cov @ h.T + np.diag(np.square(std))


def update(mean, cov, z):
    projected_mean, projected_cov = project(mean, cov)
    h = np.eye(NDIM, 2 * NDIM)
    factor = scipy.linalg.cho_factor(projected_cov, lower=True, check_finite=False)
    gain = scipy.linalg.cho_solve(factor, (cov @ h.T).T, check_finite=False).T
    new_mean = mean + (z - projected_mean) @ gain.T
    return new_mean, cov - gain @ projected_cov @ gain.T


def gating_distance(mean, cov, measurements):
    projected_mean, projected_cov = project(mean, cov)
    lower = np.linalg.cholesky(projected_cov)
    d = measurements - projected_mean
    solved = scipy.linalg.solve_triangular(lower, d.T, lower=True, check_finite=False)
    return np.sum(solved * solved, axis=0)


def scenario(name, first, updates, trailing_predicts, gate_boxes):
    mean, cov = initiate(measurement(first))
    steps = [{'op': 'initiate', 'box': first, 'mean': mean.tolist(), 'cov': cov.tolist()}]
    for box in updates:
        mean, cov = predict(mean, cov)
        steps.append({'op': 'predict', 'mean': mean.tolist(), 'cov': cov.tolist()})
        mean, cov = update(mean, cov, measurement(box))
        steps.append({'op': 'update', 'box': box, 'mean': mean.tolist(), 'cov': cov.tolist()})
    for _ in range(trailing_predicts):
        mean, cov = predict(mean, cov)
        steps.append({'op': 'predict', 'mean': mean.tolist(), 'cov': cov.tolist()})
    distances = gating_distance(mean, cov, np.array([measurement(b) for b in gate_boxes]))
    steps.append({'op': 'gate', 'boxes': gate_boxes, 'distances': distances.tolist()})
    return {'name': name, 'steps': steps}


def main() -> None:
    scenarios = [
        scenario(
            'a tall box that drifts right and grows',
            [100.0, 50.0, 40.0, 120.0],
            [[104.0, 52.0, 42.0, 124.0], [109.0, 55.0, 44.0, 129.0], [113.0, 57.0, 45.0, 133.0]],
            2,
            [[121.0, 62.0, 47.0, 142.0], [160.0, 90.0, 47.0, 142.0], [122.0, 62.0, 80.0, 142.0]],
        ),
        scenario(
            'a small wide box that stands still',
            [300.0, 400.0, 30.0, 12.0],
            [[300.5, 400.0, 30.0, 12.5], [300.0, 400.5, 31.0, 12.0]],
            1,
            [[300.0, 400.0, 30.0, 12.0], [310.0, 405.0, 30.0, 12.0]],
        ),
    ]
    document = {
        'provenance': {
            'reference': 'DeepSORT kalman_filter.py (nwojke/deep_sort, GPL-3.0), transcribed, numbers only',
            'commit': 'f08cf1dc470eeb1cd2add1cbf077d95ac6c48aab',
            'blob': '787a76e6a43870a9538647b51fda6a5254ce2d43',
            'paper': 'Wojke, Bewley and Paulus, ICIP 2017, arXiv 1703.07402',
            'generator': 'tests/fixtures/kalman_regular_gen.py',
            'state': '(centre x, centre y, aspect ratio w/h, height) and their velocities',
        },
        'weights': {'position': WEIGHT_POSITION, 'velocity': WEIGHT_VELOCITY},
        'scenarios': scenarios,
    }
    Path(sys.argv[1]).write_text(json.dumps(document, indent=1) + '\n', encoding='utf-8')


main()
