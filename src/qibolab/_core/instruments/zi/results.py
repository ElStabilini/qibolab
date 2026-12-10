"""Conversion of LabOne Q results to qibolab ones."""

import numpy as np

from qibolab._core.execution_parameters import (
    AcquisitionType,
    AveragingMode,
    ExecutionParameters,
)
from qibolab._core.identifier import Result
from qibolab._core.pulses.modulation import demodulate

from .sweep import NS, Axes

__all__ = []


def parse(
    data: np.ndarray,
    options: ExecutionParameters,
    axes: Axes,
    frequency: float = 0.0,
    sampling_rate: float = 1.0,
) -> Result:
    """Convert the data of one acquisition to the qibolab shape.

    LabOne Q returns complex data with axes (near-time sweeps, shots, real-time
    sweeps), while qibolab expects (shots, sweeps in their order, i/q). ``axes``
    gives the qibolab sweeper of each LabOne Q axis, as built by
    :func:`.sweep.split`; the shots axis is there only when averaging in single shot.
    Discriminated data has the state in the real part, and no i/q axis: states in
    single shot, probabilities of the excited state when averaged.

    Raw data has the samples of the trace as last axis, before the i/q one. The scope
    records it at the intermediate ``frequency`` of the probe, in Hz, so it is
    demodulated to baseband in software, at the ``sampling_rate`` in GSps.
    """
    shots = options.averaging_mode is AveragingMode.SINGLESHOT
    source = [axis for axis in axes if shots or axis is not None]
    data = np.moveaxis(
        data,
        list(range(len(source))),
        [0 if axis is None else axis + int(shots) for axis in source],
    )
    if options.acquisition_type is AcquisitionType.DISCRIMINATION:
        return np.real(data)
    iq = np.stack([np.real(data), np.imag(data)])
    if options.acquisition_type is AcquisitionType.RAW:
        iq = demodulate(iq, frequency * NS, sampling_rate)
    return np.moveaxis(iq, 0, -1)
