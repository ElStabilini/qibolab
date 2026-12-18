"""Tests the flux filters, applied as HDAWG precompensation."""

import numpy as np
import pytest
import scipy.signal

pytest.importorskip("laboneq")

from qibolab._core.components import ExponentialFilter, FiniteImpulseResponseFilter
from qibolab._core.execution_parameters import AcquisitionType, AveragingMode
from qibolab._core.instruments.zi.controller import (
    calibration,
    precompensation,
)
from qibolab._core.pulses import Delay, Pulse, Rectangular
from qibolab._core.sequence import PulseSequence

from .conftest import INSTRUMENTS
from .test_calibration import channels, configs  # noqa: F401
from .test_flux import flux_pulse, offsets, runs  # noqa: F401
from .test_play import (  # noqa: F401
    RX,
    connected,
    duration,
    options,
    readout,
    rx,
    start,
)

EXPONENTIALS = [
    ExponentialFilter(amplitude=0.1, tau=2000),
    ExponentialFilter(amplitude=-0.05, tau=200),
]
FIR = FiniteImpulseResponseFilter(coefficients=[0.9, 0.05, 0.05])


def filtered(configs, filters, id="q0/flux"):  # noqa: F811
    configs[id] = configs[id].model_copy(update={"filters": filters})
    return configs


def hdawg_outputs(compiled) -> dict:
    """Precompensation of each HDAWG output, from the compiled initializations."""
    (hdawg,) = [
        init
        for init in compiled.scheduled_experiment.artifacts.initializations
        if init.device_uid == "hdawg"
    ]
    return {o.channel: o.precompensation for o in hdawg.outputs}


def test_no_filters(channels, configs):  # noqa: F811
    """Without filters the precompensation is disabled, which clears what was set."""
    calib = calibration(["q0/flux"], channels, INSTRUMENTS, configs)
    assert calib["q0/flux"].precompensation is None


def test_exponentials(channels, configs):  # noqa: F811
    """Time constants go from samples to s, at the instruments' sampling rate."""
    filtered(configs, EXPONENTIALS)
    calib = calibration(["q0/flux"], channels, INSTRUMENTS, configs)

    exps = calib["q0/flux"].precompensation.exponential
    assert [e.timeconstant for e in exps] == pytest.approx([1e-6, 1e-7])
    assert [e.amplitude for e in exps] == [0.1, -0.05]
    assert calib["q0/flux"].precompensation.FIR is None

    # HDAWGs alone run at 2.4 GSps
    (exp,) = precompensation(EXPONENTIALS[:1], 2.4).exponential
    assert exp.timeconstant == pytest.approx(2000 / 2.4e9)


@pytest.mark.parametrize(
    "amplitude,tau", [(0.1, 2000), (-0.05, 200)], ids=["overshoot", "undershoot"]
)
def test_exponential_model(amplitude, tau):
    """An exponential filter undoes the step response 1 + A exp(-t/tau), the model
    of the HDAWG exponential filter, where a positive A is an overshoot."""
    filter = ExponentialFilter(amplitude=amplitude, tau=tau)
    n = np.arange(10 * tau)
    step = 1 + amplitude * np.exp(-n / tau)

    corrected = scipy.signal.lfilter(filter.feedforward, filter.feedback, step)

    np.testing.assert_allclose(corrected, 1, atol=1e-5)


@pytest.mark.parametrize("taps", [3, 8, 9, 20, 72])
def test_fir(taps):
    """The first 8 taps are kept, the next ones averaged in pairs: their sum, the DC
    gain, is unchanged."""
    coefficients = np.random.default_rng(taps).normal(size=taps).tolist()
    fir = FiniteImpulseResponseFilter(coefficients=coefficients)

    hdawg = list(precompensation([fir], 2.0).FIR.coefficients)

    assert hdawg[:8] == coefficients[:8]
    rest = coefficients[8:] + [0.0] * (len(coefficients[8:]) % 2)
    np.testing.assert_allclose(hdawg[8:], np.mean([rest[::2], rest[1::2]], axis=0))
    # each coefficient after the 8th sets two taps
    assert sum(hdawg[:8]) + 2 * sum(hdawg[8:]) == pytest.approx(sum(coefficients))


@pytest.mark.parametrize(
    "filters",
    [
        [FiniteImpulseResponseFilter(coefficients=[0.0] * 73)],
        [ExponentialFilter(amplitude=0.1, tau=100)] * 9,
        [FIR, FIR],
    ],
    ids=["fir-taps", "exponentials", "firs"],
)
def test_limits(filters):
    with pytest.raises((ValueError, NotImplementedError)):
        precompensation(filters, 2.0)


def test_applied(connected, configs, runs):  # noqa: F811
    """The filters reach the HDAWG output of their line only, and a later run without
    filters disables them."""
    sequence = PulseSequence([("q0/flux", flux_pulse())])

    connected.play(
        filtered(dict(configs), [*EXPONENTIALS, FIR]),
        [sequence],
        options(AveragingMode.CYCLIC),
        [],
    )
    connected.play(configs, [sequence], options(AveragingMode.CYCLIC), [])

    first, second = (hdawg_outputs(run) for run in runs)
    assert [e["timeconstant"] for e in first[0]["exponential"]] == pytest.approx(
        [1e-6, 1e-7]
    )
    assert first[0]["FIR"]["coefficients"] == FIR.coefficients
    # the other output of the AWG core gets pass-through filters, with equal delay
    assert {e["amplitude"] for e in first[1]["exponential"]} == {0.0}
    assert all(first[c] is None for c in first if c > 1)
    assert all(p is None for p in second.values())


@pytest.mark.parametrize("filters", [[], EXPONENTIALS[:1], [*EXPONENTIALS, FIR]])
def test_flux_pulse_output(connected, configs, monkeypatch, filters):  # noqa: F811
    """The precompensation delays the HDAWG output, and LabOne Q delays the other
    signals as much: the flux pulse still starts when the drive ends."""
    sequence = PulseSequence([("q0/drive", rx())])
    sequence += [("q0/flux", Delay(duration=RX)), ("q0/flux", flux_pulse(64))]
    compiled = []
    compile = connected.session.compile
    monkeypatch.setattr(
        connected.session,
        "compile",
        lambda experiment: compiled.append(compile(experiment)) or compiled[-1],
    )
    filtered(configs, filters)
    configs["q0/flux"] = configs["q0/flux"].model_copy(update={"offset": 0.0})

    connected.play(configs, [sequence], options(AveragingMode.CYCLIC), [])

    flux = start(compiled[0], connected, "q0/flux")
    drive = start(compiled[0], connected, "q0/drive")
    assert flux - drive == pytest.approx(RX)


def test_offsets_restored(connected, configs, runs):  # noqa: F811
    """After an offset sweep, the restored lines keep their filters."""
    filtered(configs, EXPONENTIALS)
    sequence = PulseSequence([("q0/acquisition", readout())])

    connected.play(
        configs,
        [sequence],
        options(AveragingMode.CYCLIC),
        [offsets(configs, ["q0/flux"])],
    )

    assert len(runs) == 2
    restored = hdawg_outputs(runs[1])
    assert [e["amplitude"] for e in restored[0]["exponential"]] == [0.1, -0.05]


@pytest.mark.parametrize("filters", [[], [*EXPONENTIALS, FIR]], ids=["raw", "filtered"])
def test_cryoscope(connected, configs, filters):  # noqa: F811
    """The call of qibocal's ``cryoscope``: a flux pulse between two pi/2 pulses,
    its duration swept one sample at a time, read out as <X> and <Y>.

    qibocal acquires without the platform filters (``raw``), or with them to assess
    them (``filtered``).
    """
    filtered(configs, filters)
    max_duration = 20
    flux = Pulse(duration=0, amplitude=0.5, envelope=Rectangular())
    separation = max_duration + 100
    sequences = []
    for _ in ["MX", "MY"]:
        ro = readout()
        sequences.append(
            PulseSequence(
                [
                    ("q0/drive", rx()),
                    ("q0/flux", Delay(duration=RX)),
                    ("q0/flux", flux),
                    ("q0/drive", Delay(duration=separation)),
                    ("q0/drive", rx()),
                    ("q0/acquisition", Delay(duration=2 * RX + separation)),
                    ("q0/acquisition", ro),
                ]
            )
        )
    sampling_rate = connected.sampling_rate
    durations = np.arange(1, max_duration * sampling_rate) / sampling_rate
    sweepers = [[duration([flux], durations)]]
    opts = options(AveragingMode.CYCLIC, AcquisitionType.DISCRIMINATION)

    results = connected.play(configs, sequences, opts, sweepers)

    for sequence in sequences:
        ((_, ro),) = sequence.acquisitions
        assert results[ro.id].shape == opts.results_shape(sweepers)
        assert not np.isnan(results[ro.id]).any()
