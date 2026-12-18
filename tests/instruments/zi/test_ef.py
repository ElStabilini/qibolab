"""Tests the ef drive, replicating the calls of the qibocal ef protocols.

The ef drive is the ``drive_extra[(1, 2)]`` channel of each qubit, on the same SG port
as the drive, with an oscillator of its own.
"""

import numpy as np
import pytest

pytest.importorskip("laboneq")

from laboneq.core.exceptions import LabOneQException
from laboneq.dsl.experiment.section import AcquireLoopRt
from laboneq.simulator.output_simulator import OutputSimulator

from qibolab._core.execution_parameters import AveragingMode
from qibolab._core.instruments.zi.pulse import NS
from qibolab._core.pulses import Delay, Pulse, Rectangular
from qibolab._core.qubits import Qubit
from qibolab._core.sequence import PulseSequence
from qibolab._core.sweeper import Parameter, Sweeper

from .conftest import NQUBITS
from .test_calibration import channels, configs  # noqa: F401
from .test_play import (
    RX,
    WAITS,
    connected,  # noqa: F401
    duration,
    frequencies,
    loops,
    options,
    readout,
    rx,
)

QUBITS = range(NQUBITS)


@pytest.fixture
def qubits() -> dict[str, Qubit]:
    """Qubits with an ef drive, as in the platform."""
    return {
        f"q{i}": Qubit.default(f"q{i}", drive_extra={(1, 2): f"q{i}/drive12"})
        for i in QUBITS
    }


def rabi_ef() -> tuple[PulseSequence, list[Pulse], list[Delay]]:
    """``RX``, then the ef pulse, then the readout, as ``rabi_amplitude_ef``.

    The ef pulse waits for ``RX`` with a ``Delay`` on the ef drive, and the readout
    for both. The pulses and the delays after them are returned to be swept, as
    ``rabi_length_ef`` does.
    """
    sequence = PulseSequence()
    pulses, delays = [], []
    for q in QUBITS:
        pulse, delay = rx(), Delay(duration=RX)
        sequence.extend(
            [
                (f"q{q}/drive", rx()),
                (f"q{q}/drive12", Delay(duration=RX)),
                (f"q{q}/drive12", pulse),
                (f"q{q}/acquisition", Delay(duration=RX)),
                (f"q{q}/acquisition", delay),
                (f"q{q}/acquisition", readout()),
            ]
        )
        pulses.append(pulse)
        delays.append(delay)
    return sequence, pulses, delays


def qubit_spectroscopy_ef(configs):  # noqa: F811
    """``RX``, a long ef tone and ``MZ`` chained by ``|``; the ef frequency swept."""
    sequence = PulseSequence()
    for q in QUBITS:
        tone = Pulse(duration=2000, amplitude=0.1, envelope=Rectangular())
        seq = PulseSequence([(f"q{q}/drive", rx())])
        seq |= [(f"q{q}/drive12", tone)]
        seq |= [(f"q{q}/acquisition", readout())]
        sequence.extend(seq)
    return sequence, [frequencies(configs, [f"q{q}/drive12" for q in QUBITS])]


def rabi_amplitude_ef(configs):  # noqa: F811
    sequence, pulses, _ = rabi_ef()
    values = np.linspace(0, 1, 4)
    return sequence, [
        [Sweeper(parameter=Parameter.amplitude, values=values, pulses=pulses)]
    ]


def rabi_length_ef(configs):  # noqa: F811
    sequence, pulses, delays = rabi_ef()
    return sequence, [[duration(pulses + delays)]]


def ramsey_ef(configs):  # noqa: F811
    """``RX``, then two ef pi/2 pulses around a ``Delay``; both waits swept."""
    sequence = PulseSequence()
    waits = []
    for q in QUBITS:
        half = rx()
        wait, ro_wait = Delay(duration=0), Delay(duration=0)
        sequence.extend(
            [
                (f"q{q}/drive", rx()),
                (f"q{q}/drive12", Delay(duration=RX)),
                (f"q{q}/drive12", half),
                (f"q{q}/drive12", wait),
                (f"q{q}/drive12", half.new()),
                (f"q{q}/acquisition", Delay(duration=3 * RX)),
                (f"q{q}/acquisition", ro_wait),
                (f"q{q}/acquisition", readout()),
            ]
        )
        waits += [wait, ro_wait]
    return sequence, [[duration(waits, WAITS)]]


@pytest.mark.parametrize(
    "protocol", [qubit_spectroscopy_ef, rabi_amplitude_ef, rabi_length_ef, ramsey_ef]
)
def test_ef_sweep(connected, configs, monkeypatch, protocol):  # noqa: F811
    """Sweeps on the ef drive run in real time, as on the drive."""
    sequence, sweepers = protocol(configs)
    experiments = []
    compile = connected.session.compile
    monkeypatch.setattr(
        connected.session,
        "compile",
        lambda experiment: experiments.append(experiment) or compile(experiment),
    )
    opts = options(AveragingMode.CYCLIC)

    results = connected.play(configs, [sequence], opts, sweepers)

    assert isinstance(loops(experiments[0])[0], AcquireLoopRt)
    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


def test_ge_then_ef(connected, configs, monkeypatch):  # noqa: F811
    """The ef pulse plays on the drive's port, right after ``RX``."""
    sequence = PulseSequence(
        [
            ("q0/drive", Pulse(duration=RX, amplitude=0.5, envelope=Rectangular())),
            ("q0/drive12", Delay(duration=RX)),
            ("q0/drive12", Pulse(duration=RX, amplitude=1.0, envelope=Rectangular())),
            ("q0/acquisition", Delay(duration=2 * RX)),
            ("q0/acquisition", readout()),
        ]
    )
    compiled = []
    compile = connected.session.compile
    monkeypatch.setattr(
        connected.session,
        "compile",
        lambda experiment: compiled.append(compile(experiment)) or compiled[-1],
    )

    connected.play(configs, [sequence], options(AveragingMode.CYCLIC), [])

    channel = connected.session.device_setup.logical_signal_by_uid("q0/drive12")
    assert channel.physical_channel.uid.endswith("sgchannels_0_output")
    snippet = OutputSimulator(compiled[0]).get_snippet(
        channel.physical_channel, start=0, output_length=1e-6
    )
    amplitude = np.abs(snippet.wave)
    start = np.flatnonzero(amplitude > 1e-6)[0]
    samples = round(RX * NS / (snippet.time[1] - snippet.time[0]))
    for i, value in enumerate([0.5, 1.0, 0.0]):
        window = amplitude[start + i * samples : start + (i + 1) * samples]
        assert window == pytest.approx(value)


def test_ge_and_ef_overlap_unsupported(connected, configs):  # noqa: F811
    """Two oscillators can't play at once on one port, as ``two_levels_crossing``."""
    tone = Pulse(duration=RX, amplitude=0.5, envelope=Rectangular())
    sequence = PulseSequence([("q0/drive", tone), ("q0/drive12", tone.new())])
    with pytest.raises(LabOneQException, match="Overlapping HW oscillators"):
        connected.play(configs, [sequence], options(AveragingMode.CYCLIC), [])
