"""Tests custom integration kernels, as ``calibrate_state_discrimination`` fits them.

The emulator integrates nothing, so the tests take the weights that LabOne Q would
upload to the SHFQA and integrate with them as ZI's ``zhinst.utils.shfqa`` does,
``np.dot(weights, trace)`` on the scope trace.
"""

import numpy as np
import pytest

pytest.importorskip("laboneq")

from laboneq.controller.recipe_processor import get_wave

from qibolab._core.execution_parameters import AcquisitionType, AveragingMode
from qibolab._core.instruments.zi import results

from .test_calibration import PROBE_LO, channels, configs  # noqa: F401
from .test_play import connected, options, readouts, states  # noqa: F401
from .test_raw import SAMPLES, SAMPLING_RATE, raw

ACQUISITION = "q0/acquisition"
ANGLE = 0.7
KERNEL = 0.5 * np.exp(1j * np.linspace(0, 3, SAMPLES)) * np.linspace(0.2, 1, SAMPLES)
"""Complex kernel of the 1000 ns readout of :func:`.test_play.readouts`."""


def weighted(configs, kernel=KERNEL):  # noqa: F811
    """Configs with a custom kernel and an ``iq_angle`` on :data:`ACQUISITION`."""
    configs[ACQUISITION] = configs[ACQUISITION].model_copy(
        update={"kernel": kernel, "iq_angle": ANGLE, "threshold": 0.0}
    )
    return configs


def uploaded(monkeypatch, controller, configs, sequences, opts):  # noqa: F811
    """Integration weights LabOne Q would upload for :data:`ACQUISITION`.

    The controller conjugates the compiled weights before uploading them.
    """
    compiled = []
    compile = controller.session.compile
    monkeypatch.setattr(
        controller.session,
        "compile",
        lambda experiment: compiled.append(compile(experiment)) or compiled[-1],
    )
    controller.play(configs, sequences, opts, [])
    artifacts = compiled[0].scheduled_experiment.artifacts
    # one kernel object for all the readouts of the channel
    (id,) = {w.id for ws in artifacts.integration_weights.values() for w in ws}
    return np.conjugate(get_wave(id + ".wave", artifacts.waves).samples)


@pytest.mark.parametrize(
    "acquisition_type", [AcquisitionType.INTEGRATION, AcquisitionType.DISCRIMINATION]
)
def test_frame(monkeypatch, connected, configs, acquisition_type):  # noqa: F811
    """A kernel integrates the trace demodulated as RAW data, whenever it starts.

    The two sequences of ``single_shot_classification`` read out at 0 and after the
    drive, and share one kernel. When discriminating, it also rotates by the
    ``iq_angle``, as the constant kernel does.
    """
    configs = weighted(configs)
    opts = options(AveragingMode.SINGLESHOT, acquisition_type)
    weights = uploaded(monkeypatch, connected, configs, states([0]), opts)

    frequency = configs["q0/probe"].frequency - PROBE_LO
    t = np.arange(SAMPLES) / SAMPLING_RATE
    angle = ANGLE if acquisition_type is AcquisitionType.DISCRIMINATION else 0.0
    oscillator = np.exp(-2j * np.pi * frequency * 1e-9 * t)
    np.testing.assert_allclose(weights, KERNEL * np.exp(-1j * angle) * oscillator)

    # a scope trace at +IF, demodulated as RAW data, gives the same integral
    trace = 0.3 * np.exp(1j * (2 * np.pi * frequency * 1e-9 * t + 1.1))
    baseband = results.parse(trace, raw(), [None], frequency, SAMPLING_RATE) @ [1, 1j]
    np.testing.assert_allclose(
        np.dot(weights, trace),
        np.sum(KERNEL * np.exp(-1j * angle) * baseband) / np.sqrt(2),
    )


def test_integration(connected, configs):  # noqa: F811
    """Results with a kernel have the shape of the unit-weight ones."""
    opts = options(AveragingMode.SINGLESHOT)
    sequence = readouts([0, 1])
    res = connected.play(weighted(configs), [sequence], opts, [])
    for _, acquisition in sequence.acquisitions:
        assert res[acquisition.id].shape == opts.results_shape([])


def test_length(connected, configs):  # noqa: F811
    """A kernel must last as long as the acquisition."""
    configs = weighted(configs, KERNEL[:-16])
    with pytest.raises(ValueError, match="kernel of 'q0/acquisition'"):
        connected.play(configs, [readouts([0])], options(AveragingMode.CYCLIC), [])


def test_raw(connected, configs):  # noqa: F811
    """RAW acquisition ignores the kernel, as ``time_of_flight_readout`` reads out
    for its own duration."""
    configs = weighted(configs, KERNEL[:-16])
    sequence = readouts([0])
    res = connected.play(configs, [sequence], raw(), [])
    assert res[sequence.acquisitions[0][1].id].shape == raw().results_shape([], SAMPLES)
