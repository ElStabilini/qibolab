"""Tests the split of the qibolab sweepers in near-time and real-time groups."""

import numpy as np
import pytest

pytest.importorskip("laboneq")

from qibolab._core.instruments.zi.controller import calibration
from qibolab._core.instruments.zi.sweep import SUPPORTED, Target, split
from qibolab._core.pulses import Delay, Pulse, Readout, Rectangular, VirtualZ
from qibolab._core.sequence import PulseSequence
from qibolab._core.sweeper import Parameter, Sweeper

from .conftest import INSTRUMENTS
from .test_calibration import DRIVE_LO, PROBE_LO, channels, configs  # noqa: F401

IDS = ["q0/drive", "q0/probe", "q0/acquisition"]


def sequence() -> tuple[PulseSequence, Pulse, Readout]:
    """A drive pulse and a delayed readout on ``q0``, as the rabi protocols."""
    drive = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    readout = Readout.from_probe(
        Pulse(duration=1000, amplitude=0.1, envelope=Rectangular())
    )
    return (
        PulseSequence(
            [
                ("q0/drive", drive),
                ("q0/acquisition", Delay(duration=40)),
                ("q0/acquisition", readout),
            ]
        ),
        drive,
        readout,
    )


def test_split(channels, configs):  # noqa: F811
    """Sweeps on the drive go to real time, the ones on the probe to near time."""
    calib = calibration(IDS, channels, INSTRUMENTS, configs)
    _, pulse, _ = sequence()
    drive = Sweeper(
        parameter=Parameter.frequency,
        values=np.array([6.30e9, 6.31e9]),
        channels=["q0/drive"],
    )
    amplitude = Sweeper(
        parameter=Parameter.amplitude, values=np.array([0.1, 0.2]), pulses=[pulse]
    )
    probe = Sweeper(
        parameter=Parameter.frequency,
        values=np.array([7.0e9]),
        channels=["q0/probe"],
    )
    swept = {}
    # the pulse is played on the probe channel, so its amplitude sweep is near time
    probe_sequence = PulseSequence([("q0/probe", pulse)])

    near, real, axes = split(
        [[drive], [amplitude], [probe]],
        [probe_sequence],
        channels,
        configs,
        calib,
        swept,
    )

    # LabOne Q returns the near-time sweeps (1 and 2), the shots, then the drive (0)
    assert axes == [1, 2, None, 0]
    assert len(near) == 2 and len(real) == 1
    # frequencies reach LabOne Q as intermediate frequencies
    assert real[0][0].values == pytest.approx(drive.values - DRIVE_LO)
    assert near[1][0].values == pytest.approx(probe.values - PROBE_LO)
    assert near[0][0].values == pytest.approx(amplitude.values)
    assert swept[pulse.id]["amplitude"] is near[0][0]
    # the swept parameters are the oscillators of the calibration
    assert calib["q0/drive"].oscillator.frequency is real[0][0]
    assert calib["q0/probe"].oscillator.frequency is near[1][0]
    # the acquisition demodulates with the swept probe oscillator
    assert calib["q0/acquisition"].oscillator is calib["q0/probe"].oscillator


ROUTES = [
    (Parameter.frequency, Target.DRIVE, True),
    (Parameter.frequency, Target.PROBE, False),
    (Parameter.offset, Target.FLUX, False),
    (Parameter.amplitude, Target.DRIVE, True),
    (Parameter.amplitude, Target.FLUX, True),
    (Parameter.amplitude, Target.PROBE, False),
    (Parameter.amplitude, Target.READOUT, False),
    (Parameter.duration, Target.DRIVE, True),
    (Parameter.duration, Target.FLUX, True),
    (Parameter.duration, Target.PROBE, False),
    (Parameter.duration, Target.DELAY, True),
    (Parameter.relative_phase, Target.DRIVE, True),
    (Parameter.phase, Target.DRIVE, True),
]
"""Expected execution type of each supported sweep, written out independently."""


def targets() -> tuple[PulseSequence, dict[Target, tuple], dict[Target, tuple]]:
    """One operation of each kind on ``q0``, and a virtual Z on each channel kind."""
    pulse = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    ops = {
        Target.DRIVE: ("q0/drive", pulse.new()),
        Target.PROBE: ("q0/probe", pulse.new()),
        Target.FLUX: ("q0/flux", pulse.new()),
        Target.DELAY: ("q0/acquisition", Delay(duration=40)),
        Target.READOUT: ("q0/acquisition", sequence()[2]),
    }
    vzs = {t: (ops[t][0], VirtualZ(phase=0.0)) for t in [Target.DRIVE, Target.PROBE]}
    return PulseSequence(list(ops.values()) + list(vzs.values())), ops, vzs


def sweeper(parameter, target, ops, vzs) -> Sweeper:
    """Sweeper of ``parameter`` on the operation or channel of kind ``target``.

    A phase is swept on a virtual Z, as qibolab requires.
    """
    id, op = (vzs if parameter is Parameter.phase else ops)[target]
    values = np.array([0.1, 0.2])
    if parameter in (Parameter.frequency, Parameter.offset):
        return Sweeper(parameter=parameter, values=values, channels=[id])
    return Sweeper(parameter=parameter, values=values, pulses=[op])


def test_routes_cover_supported():
    """The routes below are exactly the supported sweeps."""
    supported = {(p, t) for p, targets in SUPPORTED.items() for t in targets}
    assert {(p, t) for p, t, _ in ROUTES} == supported


@pytest.mark.parametrize(
    "parameter,target,real_time",
    ROUTES,
    ids=[f"{p.name}-{t.name.lower()}" for p, t, _ in ROUTES],
)
def test_routing(channels, configs, parameter, target, real_time):  # noqa: F811
    """Each supported sweep alone lands in the expected loop."""
    calib = calibration(IDS + ["q0/flux"], channels, INSTRUMENTS, configs)
    seq, ops, vzs = targets()

    near, real, axes = split(
        [[sweeper(parameter, target, ops, vzs)]], [seq], channels, configs, calib, {}
    )

    assert (len(real), len(near)) == ((1, 0) if real_time else (0, 1))
    assert axes == ([None, 0] if real_time else [0, None])


def test_routing_mixed_group(channels, configs):  # noqa: F811
    """A group mixing a real-time and a near-time sweep goes to near time whole."""
    calib = calibration(IDS, channels, INSTRUMENTS, configs)
    seq, pulse, readout = sequence()
    values = np.array([0.1, 0.5])
    amplitudes = [
        Sweeper(parameter=Parameter.amplitude, values=values, pulses=[pulse]),
        Sweeper(parameter=Parameter.amplitude, values=values, pulses=[readout]),
    ]
    swept = {}

    near, real, axes = split([amplitudes], [seq], channels, configs, calib, swept)

    assert len(real) == 0 and axes == [0, None]
    assert near[0] == [swept[pulse.id]["amplitude"], swept[readout.id]["amplitude"]]


def test_routing_unsupported(channels, configs):  # noqa: F811
    """Sweeps missing from the table raise, naming the parameter and the target."""
    calib = calibration(IDS + ["q0/flux"], channels, INSTRUMENTS, configs)
    seq, ops, vzs = targets()
    for parameter, target in [
        (Parameter.frequency, Target.FLUX),
        (Parameter.offset, Target.DRIVE),
        (Parameter.duration, Target.READOUT),
        (Parameter.relative_phase, Target.PROBE),
        (Parameter.relative_phase, Target.FLUX),
        (Parameter.relative_phase, Target.READOUT),
        (Parameter.phase, Target.PROBE),
    ]:
        match = f"{parameter.name} of a {target.name.lower()}"
        with pytest.raises(NotImplementedError, match=match):
            split(
                [[sweeper(parameter, target, ops, vzs)]],
                [seq],
                channels,
                configs,
                calib,
                {},
            )


def test_split_phases(channels, configs):  # noqa: F811
    """Phases reach LabOne Q with their sign flipped, by operation id."""
    calib = calibration(IDS, channels, INSTRUMENTS, configs)
    seq, pulse, _ = sequence()
    vz = VirtualZ(phase=0.0)
    seq = PulseSequence([("q0/drive", vz)]) + seq
    values = np.array([0.1, -0.5, 2.0])
    swept = {}

    _, real, _ = split(
        [
            [
                Sweeper(
                    parameter=Parameter.relative_phase, values=values, pulses=[pulse]
                ),
                Sweeper(parameter=Parameter.phase, values=values, pulses=[vz]),
            ]
        ],
        [seq],
        channels,
        configs,
        calib,
        swept,
    )

    assert real[0] == [
        swept[pulse.id]["phase"],
        swept[vz.id]["increment_oscillator_phase"],
    ]
    assert real[0][0].values == pytest.approx(-values)
    assert real[0][1].values == pytest.approx(-values)


def _nested(channels, configs, values):  # noqa: F811
    """Split a real-time drive amplitude sweep followed by a drive frequency one."""
    calib = calibration(["q0/drive"], channels, INSTRUMENTS, configs)
    pulse = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    sequence = PulseSequence([("q0/drive", pulse)])
    amplitude = Sweeper(
        parameter=Parameter.amplitude, values=np.array([0.1, 0.5]), pulses=[pulse]
    )
    frequency = Sweeper(
        parameter=Parameter.frequency, values=values, channels=["q0/drive"]
    )
    return split([[amplitude], [frequency]], [sequence], channels, configs, calib, {})


def test_split_uneven_frequency_nested(channels, configs):  # noqa: F811
    """An uneven frequency sweep nested in a real-time sweep goes to near time.

    LabOne Q fails to compile it in real time (``c_freq_osc_0`` already declared).
    """
    values = 6.3e9 + np.array([-1e6, 0, 2e6])
    near, real, axes = _nested(channels, configs, values)

    assert len(near) == 1 and len(real) == 1
    assert axes == [1, None, 0]


@pytest.mark.parametrize(
    "values",
    [np.linspace(6.29e9, 6.31e9, 5), 6.3e9 + np.array([0.0, 1e6])],
    ids=["linspace", "two-points"],
)
def test_split_even_frequency_nested(channels, configs, values):  # noqa: F811
    """Evenly spaced grids (and two-point ones) stay in real time."""
    near, real, axes = _nested(channels, configs, values)

    assert len(near) == 0 and len(real) == 2
    assert axes == [None, 0, 1]


def test_split_uneven_frequency_alone(channels, configs):  # noqa: F811
    """Without an outer real-time sweep an uneven frequency sweep stays in real time."""
    calib = calibration(["q0/drive"], channels, INSTRUMENTS, configs)
    frequency = Sweeper(
        parameter=Parameter.frequency,
        values=6.3e9 + np.array([-1e6, 0, 2e6]),
        channels=["q0/drive"],
    )
    near, real, axes = split([[frequency]], [], channels, configs, calib, {})

    assert len(near) == 0 and len(real) == 1
    assert axes == [None, 0]


def test_split_drive_amplitude(channels, configs):  # noqa: F811
    """The amplitude of a drive pulse is swept in real time, a probe one in near."""
    calib = calibration(IDS, channels, INSTRUMENTS, configs)
    seq, pulse, readout = sequence()
    values = np.array([0.1, 0.5, 1.0])
    sweepers = [
        [Sweeper(parameter=Parameter.amplitude, values=values, pulses=[readout])],
        [Sweeper(parameter=Parameter.amplitude, values=values, pulses=[pulse])],
    ]
    swept = {}

    near, real, axes = split(sweepers, [seq], channels, configs, calib, swept)

    assert axes == [0, None, 1]
    assert swept[readout.id]["amplitude"] is near[0][0]
    assert swept[pulse.id]["amplitude"] is real[0][0]


def test_split_duration(channels, configs):  # noqa: F811
    """Durations of pulses and delays are swept in real time, in seconds.

    A delay is swept in real time on any channel, the probe one included.
    """
    calib = calibration(IDS, channels, INSTRUMENTS, configs)
    seq, pulse, readout = sequence()
    delay = seq[1][1]
    values = np.array([16, 24, 32])
    sweepers = [
        [Sweeper(parameter=Parameter.duration, values=values, pulses=[pulse, delay])]
    ]
    swept = {}

    near, real, axes = split(sweepers, [seq], channels, configs, calib, swept)

    assert axes == [None, 0] and len(near) == 0
    assert real[0] == [swept[pulse.id]["length"], swept[delay.id]["time"]]
    assert swept[pulse.id]["length"].values == pytest.approx(values * 1e-9)
    for parameter, target in [
        (Parameter.duration, readout),
        (Parameter.duration_interpolated, pulse),
    ]:
        sweeper = Sweeper(parameter=parameter, values=values, pulses=[target])
        with pytest.raises(NotImplementedError):
            split([[sweeper]], [seq], channels, configs, calib, {})
