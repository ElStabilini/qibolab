"""Tests the conversion of LabOne Q results back to the qibolab layout."""

import numpy as np
import pytest

pytest.importorskip("laboneq")

from qibolab._core.execution_parameters import (
    AcquisitionType,
    AveragingMode,
    ExecutionParameters,
)
from qibolab._core.instruments.zi.results import parse
from qibolab._core.sweeper import Parameter, Sweeper

SIZES = [2, 3, 4, 5]
"""Points of each qibolab sweeper, all different, so that any swap is visible."""

NSHOTS = 6

AXES = [1, 3, None, 0, 2]
"""Sweepers 1 and 3 in near time, 0 and 2 in real time, as :func:`.sweep.split`
returns them when real-time and near-time sweepers alternate."""


def encode(*indices) -> np.ndarray:
    """A distinct number for each combination of indices."""
    return sum(i * 10**k for k, i in enumerate(indices))


@pytest.mark.parametrize(
    "averaging_mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT]
)
@pytest.mark.parametrize(
    "acquisition_type", [AcquisitionType.INTEGRATION, AcquisitionType.DISCRIMINATION]
)
def test_parse_reorders(averaging_mode, acquisition_type):
    """Every point lands where qibolab expects it, with the shape qibocal reads.

    The raw data has the LabOne Q layout (near-time sweeps, shots, real-time sweeps)
    and each point encodes the qibolab indices (shot, sweeper 0, 1, 2, 3) it belongs
    to; the imaginary part is the opposite, to check the i/q order too.
    """
    options = ExecutionParameters(
        nshots=NSHOTS, averaging_mode=averaging_mode, acquisition_type=acquisition_type
    )
    sweepers = [
        [Sweeper(parameter=Parameter.amplitude, values=np.linspace(0, 1, n), pulses=[])]
        for n in SIZES
    ]
    shots = averaging_mode is AveragingMode.SINGLESHOT
    axes = AXES if shots else [a for a in AXES if a is not None]
    raw_shape = [NSHOTS if a is None else SIZES[a] for a in axes]
    # qibolab index of each raw axis: the shot first, then the sweepers in order
    position = [0 if a is None else a + 1 for a in axes]
    index = np.indices(raw_shape)
    qibolab_index = [np.zeros(raw_shape, int)] * 5
    for raw_axis, qibolab_axis in enumerate(position):
        qibolab_index[qibolab_axis] = index[raw_axis]
    value = encode(*qibolab_index)
    data = value - 1j * value

    result = parse(data, options, axes)

    assert result.shape == options.results_shape(sweepers)
    expected = encode(*np.indices([NSHOTS, *SIZES]))
    if not shots:
        expected = expected[0]
    if acquisition_type is AcquisitionType.DISCRIMINATION:
        np.testing.assert_array_equal(result, expected)
    else:
        np.testing.assert_array_equal(result[..., 0], expected)
        np.testing.assert_array_equal(result[..., 1], -expected)
