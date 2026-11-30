"""Tests RAW acquisition, replicating the calls of the qibocal protocols.

The emulator fills the scope with ``segment * 10 + channel + 1j * sample``, so the
traces tell which scope channel and segment each acquisition was given. Each sequence
and each real-time sweep point is one segment; all the qubits of a QA channel share
its trace, and each is demodulated at its own intermediate frequency.
"""

import numpy as np
import pytest

pytest.importorskip("laboneq")

from qibolab._core.execution_parameters import AcquisitionType, AveragingMode
from qibolab._core.instruments.zi import results
from qibolab._core.pulses.modulation import demodulate
from qibolab._core.sweeper import Parameter, Sweeper

from .test_calibration import PROBE_LO, channels, configs  # noqa: F401
from .test_play import (  # noqa: F401
    connected,
    drive_pulses,
    frequencies,
    options,
    rabi,
    readouts,
    states,
)

SAMPLING_RATE = 2.0
SAMPLES = 2000
"""Samples of the 1000 ns acquisition of :func:`.test_play.readouts`."""


def raw(opts=None):
    return opts or options(AveragingMode.CYCLIC, AcquisitionType.RAW)


def expected(configs, qubit, segments, channel=0):  # noqa: F811
    """Emulated scope trace of each segment, demodulated at the qubit's IF."""
    trace = np.array([s * 10 + channel + 1j * np.arange(SAMPLES) for s in segments])
    frequency = configs[f"q{qubit}/probe"].frequency - PROBE_LO
    iq = demodulate(np.stack([trace.real, trace.imag]), frequency * 1e-9, SAMPLING_RATE)
    return np.moveaxis(iq, 0, -1)


@pytest.mark.parametrize("phase", [0.0, 1.0, -2.5])
def test_parse_demodulates(phase):
    """A tone at the positive IF, as the scope records ``RF = LO + IF``, comes out as
    a constant baseband point with its phase."""
    frequency = 50e6
    t = np.arange(SAMPLES) / SAMPLING_RATE
    data = 0.3 * np.exp(1j * (2 * np.pi * frequency * 1e-9 * t + phase))
    res = results.parse(data, raw(), [None], frequency, SAMPLING_RATE)
    assert res.shape == (SAMPLES, 2)
    point = res @ [1, 1j]
    np.testing.assert_allclose(point, np.sqrt(2) * 0.3 * np.exp(1j * phase), atol=1e-9)


def test_time_of_flight_readout(connected, configs):  # noqa: F811
    """Multiplexed readouts sharing one QA channel, as ``time_of_flight_readout``."""
    qubits = [0, 1, 2]
    sequence = readouts(qubits)
    res = connected.play(configs, [sequence], raw(), [])
    for q, (_, acquisition) in zip(qubits, sequence.acquisitions):
        assert res[acquisition.id].shape == raw().results_shape([], SAMPLES)
        np.testing.assert_allclose(res[acquisition.id], expected(configs, q, [0])[0])


def test_calibrate_state_discrimination(connected, configs):  # noqa: F811
    """Ground and excited state in one experiment, one segment per sequence."""
    qubits = [0, 1]
    sequences = states(qubits)
    res = connected.play(configs, sequences, raw(), [])
    for segment, sequence in enumerate(sequences):
        for q, (_, acquisition) in zip(qubits, sequence.acquisitions):
            np.testing.assert_allclose(
                res[acquisition.id], expected(configs, q, [segment])[0]
            )


@pytest.mark.parametrize("real_time", [True, False])
def test_sweep(connected, configs, real_time):  # noqa: F811
    """A real-time sweep gives one segment per point; a near-time one runs the
    experiment once per point, each time in the first segment, and is demodulated at
    the configured IF even when the probe frequency is swept."""
    sequence = rabi([0])
    sweeper = (
        Sweeper(
            parameter=Parameter.amplitude,
            values=np.linspace(0, 1, 3),
            pulses=drive_pulses(sequence),
        )
        if real_time
        else frequencies(configs, ["q0/probe"], points=3)[0]
    )
    res = connected.play(configs, [sequence], raw(), [[sweeper]])
    acquisition = sequence.acquisitions[0][1].id
    assert res[acquisition].shape == raw().results_shape([[sweeper]], SAMPLES)
    segments = [0, 1, 2] if real_time else [0, 0, 0]
    np.testing.assert_allclose(res[acquisition], expected(configs, 0, segments))


def test_single_shot_unsupported(connected, configs):  # noqa: F811
    opts = raw().model_copy(update={"averaging_mode": AveragingMode.SINGLESHOT})
    with pytest.raises(NotImplementedError, match="Single-shot RAW"):
        connected.play(configs, [readouts([0])], opts, [])
