"""Tests emulated execution, replicating the calls of qibocal protocols."""

from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip("laboneq")

from laboneq.dsl.experiment.section import AcquireLoopRt, Section, Sweep
from laboneq.simulator.output_simulator import OutputSimulator

from qibolab._core.execution_parameters import (
    AcquisitionType,
    AveragingMode,
    ExecutionParameters,
)
from qibolab._core.instruments.zi import results as results_module
from qibolab._core.instruments.zi.pulse import NS
from qibolab._core.parameters import update_configs
from qibolab._core.pulses import (
    Custom,
    Delay,
    Gaussian,
    Pulse,
    Readout,
    Rectangular,
    VirtualZ,
)
from qibolab._core.sequence import PulseSequence
from qibolab._core.sweeper import Parameter, Sweeper

from .conftest import NQUBITS
from .test_calibration import channels, configs  # noqa: F401

NSHOTS = 7


@pytest.fixture
def connected(controller, channels):  # noqa: F811
    controller.channels = channels
    controller.connect()
    yield controller
    controller.disconnect()


def readouts(qubits) -> PulseSequence:
    """Multiplexed readout, as the ``MZ`` natives of a platform."""
    probe = Pulse(duration=1000, amplitude=0.1, envelope=Rectangular())
    return PulseSequence(
        [(f"q{q}/acquisition", Readout.from_probe(probe.new())) for q in qubits]
    )


def drives(qubits, duration: int = 200) -> PulseSequence:
    """Drive pulse on each qubit, then a delayed readout, as qubit spectroscopy."""
    drive = Pulse(duration=duration, amplitude=1.0, envelope=Rectangular())
    sequence = PulseSequence()
    for q in qubits:
        sequence.append((f"q{q}/drive", drive.new()))
        sequence.append((f"q{q}/acquisition", Delay(duration=duration)))
    return sequence | readouts(qubits)


def rabi(qubits, rx90: bool = False, duration: int = 48) -> PulseSequence:
    """Drive pulse then delayed readout, as the ``rabi_amplitude_signal`` sequence.

    With ``rx90``, the same pulse is played twice, as qibocal does to calibrate a
    pi/2 pulse, so the same swept amplitude is used by two operations.
    """
    drive = Pulse(duration=duration, amplitude=1.0, envelope=Gaussian(rel_sigma=1 / 6))
    sequence = PulseSequence()
    for q in qubits:
        pulse = drive.new()
        for _ in range(2 if rx90 else 1):
            sequence.append((f"q{q}/drive", pulse))
        sequence.append((f"q{q}/acquisition", Delay(duration=duration)))
    return sequence | readouts(qubits)


def states(qubits) -> list[PulseSequence]:
    """Readout of the ground and of the excited state, as ``single_shot_classification``.

    The second sequence is the ``RX`` natives aligned before the ``MZ`` ones, so it
    carries the ``Align`` that ``|`` inserts.
    """
    drive = Pulse(duration=48, amplitude=1.0, envelope=Gaussian(rel_sigma=1 / 6))
    excited = PulseSequence([(f"q{q}/drive", drive.new()) for q in qubits])
    return [readouts(qubits), excited | readouts(qubits)]


def drive_pulses(sequence: PulseSequence) -> list[Pulse]:
    """The distinct pulses played on the drive channels, as qibocal sweeps them."""
    return list(
        {
            p.id: p
            for id, p in sequence
            if id.endswith("/drive") and isinstance(p, Pulse)
        }.values()
    )


def frequencies(configs, channels, points: int = 5) -> list[Sweeper]:  # noqa: F811
    """Absolute frequency sweeper of each channel, as the qibocal protocols."""
    return [
        Sweeper(
            parameter=Parameter.frequency,
            values=configs[channel].frequency + np.linspace(-2e6, 2e6, points),
            channels=[channel],
        )
        for channel in channels
    ]


def options(
    averaging_mode, acquisition_type=AcquisitionType.INTEGRATION
) -> ExecutionParameters:
    return ExecutionParameters(
        nshots=NSHOTS,
        relaxation_time=1000,
        acquisition_type=acquisition_type,
        averaging_mode=averaging_mode,
    )


def classified(configs) -> dict:  # noqa: F811
    """Configs with the ``iq_angle`` and ``threshold`` of a classification."""
    configs = deepcopy(configs)
    for q in range(NQUBITS):
        id = f"q{q}/acquisition"
        configs[id] = configs[id].model_copy(
            update={"iq_angle": 0.3 * q, "threshold": 1e-3}
        )
    return configs


def check_states(results, opts, sweepers):
    """Discriminated results: real, with no i/q axis.

    The emulator returns a constant instead of states, so whether they are 0/1
    (probabilities when averaged) can only be checked on hardware.
    """
    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert np.isrealobj(result)
        assert not np.isnan(result).any()


@pytest.mark.parametrize(
    "averaging_mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT]
)
def test_resonator_spectroscopy(connected, configs, averaging_mode):  # noqa: F811
    sequence = readouts(range(NQUBITS))
    probes = [f"q{q}/probe" for q in range(NQUBITS)]
    sweepers = [frequencies(configs, probes)]
    opts = options(averaging_mode)

    results = connected.play(configs, [sequence], opts, sweepers)

    assert set(results) == {ro.id for _, ro in sequence.acquisitions}
    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


@pytest.mark.parametrize(
    "averaging_mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT]
)
def test_multiple_sequences(connected, configs, averaging_mode):  # noqa: F811
    sequences = [readouts([0, 1]), readouts([0])]
    opts = options(averaging_mode)

    results = connected.play(configs, sequences, opts, [])

    assert len(results) == 3
    for result in results.values():
        assert result.shape == opts.results_shape([])


def test_resonator_punchout(connected, configs):  # noqa: F811
    sequence = readouts(range(NQUBITS))
    probes = [f"q{q}/probe" for q in range(NQUBITS)]
    amplitude = Sweeper(
        parameter=Parameter.amplitude,
        range=(0.1, 1.0, 0.3),
        pulses=[ro for _, ro in sequence.acquisitions],
    )
    sweepers = [[amplitude], frequencies(configs, probes)]
    opts = options(AveragingMode.CYCLIC)

    results = connected.play(configs, [sequence], opts, sweepers)

    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)


def test_resonator_punchout_attenuation(
    connected,
    channels,  # noqa: F811
    configs,  # noqa: F811
    monkeypatch,
):
    """One execute per attenuation, with the probe LO ``power`` as an update.

    As ``resonator_punchout_attenuation``, which writes ``power = -attenuation`` on
    the probe LO; it must reach the range of every probe on that LO.
    """
    sequence = readouts(range(NQUBITS))
    probes = [f"q{q}/probe" for q in range(NQUBITS)]
    los = {channels[p].lo for p in probes}
    sweepers = [frequencies(configs, probes)]
    opts = options(AveragingMode.CYCLIC)
    experiments = []
    compile = connected.session.compile
    monkeypatch.setattr(
        connected.session,
        "compile",
        lambda experiment: experiments.append(experiment) or compile(experiment),
    )

    for attenuation in range(0, 31, 5):
        updated = deepcopy(configs)
        update_configs(updated, [{lo: {"power": -attenuation}} for lo in los])
        results = connected.play(updated, [sequence], opts, sweepers)

        calib = experiments[-1].get_calibration()
        assert {calib[p].range for p in probes} == {-attenuation}
        for result in results.values():
            assert result.shape == opts.results_shape(sweepers)
            assert not np.isnan(result).any()


@pytest.mark.parametrize(
    "averaging_mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT]
)
def test_qubit_spectroscopy(connected, configs, averaging_mode):  # noqa: F811
    """The drive frequency is swept in real time, inside the acquisition loop."""
    sequence = drives(range(NQUBITS))
    drive = [f"q{q}/drive" for q in range(NQUBITS)]
    sweepers = [frequencies(configs, drive)]
    opts = options(averaging_mode)

    results = connected.play(configs, [sequence], opts, sweepers)

    assert set(results) == {ro.id for _, ro in sequence.acquisitions}
    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


@pytest.mark.parametrize("rx90", [False, True])
def test_rabi_amplitude_signal(connected, configs, rx90):  # noqa: F811
    """The amplitude of the drive pulses is swept in real time."""
    sequence = rabi(range(NQUBITS), rx90=rx90)
    amplitude = Sweeper(
        parameter=Parameter.amplitude,
        range=(0.0, 1.0, 0.25),
        pulses=drive_pulses(sequence),
    )
    sweepers = [[amplitude]]
    opts = options(AveragingMode.CYCLIC)

    results = connected.play(configs, [sequence], opts, sweepers)

    assert set(results) == {ro.id for _, ro in sequence.acquisitions}
    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


def test_rabi_amplitude_with_probe_sweep(connected, configs):  # noqa: F811
    """A real-time drive amplitude nested in a near-time probe one keeps its order."""
    sequence = rabi([0])
    drive = Sweeper(
        parameter=Parameter.amplitude,
        range=(0.0, 1.0, 0.25),
        pulses=drive_pulses(sequence),
    )
    probe = Sweeper(
        parameter=Parameter.amplitude,
        range=(0.1, 0.4, 0.1),
        pulses=[ro for _, ro in sequence.acquisitions],
    )
    sweepers = [[drive], [probe]]
    opts = options(AveragingMode.CYCLIC)

    results = connected.play(configs, [sequence], opts, sweepers)

    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


@pytest.mark.parametrize(
    "averaging_mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT]
)
def test_near_and_real_time_axes(connected, configs, averaging_mode):  # noqa: F811
    """A near-time and a real-time sweep come back in the order qibolab asked.

    The two have different lengths, so a swapped axis changes the shape. The
    real-time drive sweep is given first, although LabOne Q returns it last.
    """
    sequence = drives([0])
    sweepers = [
        frequencies(configs, ["q0/drive"], points=3),
        frequencies(configs, ["q0/probe"], points=5),
    ]
    opts = options(averaging_mode)

    results = connected.play(configs, [sequence], opts, sweepers)

    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


@pytest.mark.parametrize(
    "averaging_mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT]
)
def test_parallel_near_and_real_time(connected, configs, averaging_mode):  # noqa: F811
    """A group mixing a real-time and a near-time sweep runs in near time.

    The drive frequency can be swept in real time, the probe one cannot, so the
    two are swept together in near time, nested in a real-time drive amplitude.
    """
    sequence = rabi([0])
    amplitude = Sweeper(
        parameter=Parameter.amplitude,
        range=(0.0, 1.0, 0.25),
        pulses=drive_pulses(sequence),
    )
    sweepers = [[amplitude], frequencies(configs, ["q0/drive", "q0/probe"], 3)]
    opts = options(averaging_mode)

    results = connected.play(configs, [sequence], opts, sweepers)

    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


@pytest.mark.parametrize(
    "averaging_mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT]
)
def test_result_axes(connected, channels, configs, monkeypatch, averaging_mode):  # noqa: F811
    """The axes map handed to the parser is the layout LabOne Q really returns.

    Real-time and near-time sweeps alternate, so LabOne Q reorders them: each axis
    of its raw result must carry the values of the qibolab sweeper that the map
    assigns to it (the shots for ``None``).
    """
    sequence = rabi([0])
    readout = [ro for _, ro in sequence.acquisitions]
    sweepers = [
        [
            Sweeper(
                parameter=Parameter.amplitude,
                values=np.linspace(0, 1, 2),
                pulses=drive_pulses(sequence),
            )
        ],
        frequencies(configs, ["q0/probe"], 3),
        frequencies(configs, ["q0/drive"], 4),
        [
            Sweeper(
                parameter=Parameter.amplitude,
                values=np.linspace(0.1, 0.5, 5),
                pulses=readout,
            )
        ],
    ]
    raw, maps = [], []
    run, parse = connected.session.run, results_module.parse
    monkeypatch.setattr(
        connected.session, "run", lambda c: raw.append(run(c)) or raw[-1]
    )
    monkeypatch.setattr(
        results_module,
        "parse",
        lambda d, o, axes: maps.append(axes) or parse(d, o, axes),
    )
    opts = options(averaging_mode)

    result = connected.play(configs, [sequence], opts, sweepers)[readout[0].id]

    assert result.shape == opts.results_shape(sweepers)
    grids = raw[0].get_axis(str(readout[0].id))
    # without single shots, the results have no shots axis
    shots = averaging_mode is AveragingMode.SINGLESHOT
    axes = [index for index in maps[0] if shots or index is not None]
    assert len(grids) == len(axes)
    for grid, index in zip(grids, axes):
        if index is None:
            assert len(grid) == NSHOTS
            continue
        (sweeper,) = sweepers[index]
        values = sweeper.values
        if sweeper.parameter is Parameter.frequency:
            values = values - configs[channels[sweeper.channels[0]].lo].frequency
        assert np.ravel(grid) == pytest.approx(values)


def test_single_shot_classification(connected, configs):  # noqa: F811
    """Two sequences, no sweepers, one result per shot."""
    sequences = states(range(NQUBITS))
    opts = options(AveragingMode.SINGLESHOT)

    results = connected.play(configs, sequences, opts, [])

    acquisitions = [ro for sequence in sequences for _, ro in sequence.acquisitions]
    assert set(results) == {ro.id for ro in acquisitions}
    assert len(results) == 2 * NQUBITS
    for result in results.values():
        assert result.shape == (NSHOTS, 2)
        assert not np.isnan(result).any()


def test_dispersive_shift(connected, configs):  # noqa: F811
    """The two states of the classification, with one probe-frequency sweep."""
    sequences = states(range(NQUBITS))
    probes = [f"q{q}/probe" for q in range(NQUBITS)]
    sweepers = [frequencies(configs, probes)]
    opts = options(AveragingMode.CYCLIC)

    results = connected.play(configs, sequences, opts, sweepers)

    assert len(results) == 2 * NQUBITS
    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


RX = 48
"""Duration of the ``RX`` pulse of the duration sweeps, in ns."""

WAITS = np.arange(16, 56, 8)
"""Swept durations, in ns."""


def rx() -> Pulse:
    return Pulse(duration=RX, amplitude=0.5, envelope=Gaussian(rel_sigma=1 / 6))


def readout() -> Readout:
    return Readout.from_probe(
        Pulse(duration=1000, amplitude=0.1, envelope=Rectangular())
    )


def duration(pulses, values=WAITS) -> Sweeper:
    return Sweeper(parameter=Parameter.duration, values=values, pulses=pulses)


def rabi_length(qubits) -> tuple[PulseSequence, list[Pulse | Delay]]:
    """Drive pulse, readout delayed by a ``Delay``, both swept, as ``rabi_length``."""
    sequence = PulseSequence()
    swept = []
    for q in qubits:
        pulse, delay = rx(), Delay(duration=16)
        sequence.append((f"q{q}/drive", pulse))
        sequence.append((f"q{q}/acquisition", delay))
        sequence.append((f"q{q}/acquisition", readout()))
        swept += [pulse, delay]
    return sequence, swept


@pytest.mark.parametrize(
    "averaging_mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT]
)
def test_rabi_length_signal(connected, configs, averaging_mode):  # noqa: F811
    sequence, swept = rabi_length(range(NQUBITS))
    sweepers = [[duration(swept)]]
    opts = options(averaging_mode)

    results = connected.play(configs, [sequence], opts, sweepers)

    assert len(results) == NQUBITS
    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


@pytest.mark.parametrize(
    "averaging_mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT]
)
def test_rabi_length_chunked(connected, configs, averaging_mode):  # noqa: F811
    """A length sweep too big for the waveform memory runs in chunks."""
    sequence, swept = rabi_length(range(NQUBITS))
    sweepers = [[duration(swept, np.linspace(16, 1000, 100) // 8 * 8)]]
    opts = options(averaging_mode)

    results = connected.play(configs, [sequence], opts, sweepers)

    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


def t1(qubits) -> tuple[PulseSequence, list[Delay]]:
    """One ``Delay`` object before the readout of every qubit, as ``t1_sequence``."""
    delay = Delay(duration=0)
    sequence = PulseSequence()
    for q in qubits:
        sequence.append((f"q{q}/drive", rx()))
        sequence.append((f"q{q}/acquisition", Delay(duration=RX)))
        sequence.append((f"q{q}/acquisition", delay))
        sequence.append((f"q{q}/acquisition", readout()))
    return sequence, len(qubits) * [delay]


@pytest.mark.parametrize(
    "averaging_mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT]
)
def test_t1_signal(connected, configs, averaging_mode):  # noqa: F811
    sequence, delays = t1(range(NQUBITS))
    sweepers = [[duration(delays, np.arange(0, 2000, 400))]]
    opts = options(averaging_mode)

    results = connected.play(configs, [sequence], opts, sweepers)

    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


def test_ramsey_signal(connected, configs):  # noqa: F811
    """The same pulse twice around a swept ``Delay``, as ``ramsey_signal``."""
    sequence = PulseSequence()
    delays = []
    for q in range(NQUBITS):
        pulse, wait, ro_wait = rx(), Delay(duration=0), Delay(duration=0)
        sequence.extend([(f"q{q}/drive", pulse), (f"q{q}/drive", wait)])
        sequence.append((f"q{q}/drive", pulse))
        sequence.append((f"q{q}/acquisition", Delay(duration=2 * RX)))
        sequence.append((f"q{q}/acquisition", ro_wait))
        sequence.append((f"q{q}/acquisition", readout()))
        delays += [wait, ro_wait]
    sweepers = [[duration(delays)]]
    opts = options(AveragingMode.CYCLIC)

    results = connected.play(configs, [sequence], opts, sweepers)

    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


def swept_amplitude() -> tuple[PulseSequence, Sweeper]:
    sequence = rabi(range(NQUBITS))
    values = np.linspace(0, 1, 4)
    return sequence, Sweeper(
        parameter=Parameter.amplitude, values=values, pulses=drive_pulses(sequence)
    )


def swept_delay() -> tuple[PulseSequence, Sweeper]:
    sequence, delays = t1(range(NQUBITS))
    return sequence, duration(delays, np.arange(0, 2000, 400))


@pytest.mark.parametrize("sweep", [swept_amplitude, swept_delay])
@pytest.mark.parametrize(
    "averaging_mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT]
)
def test_discrimination(connected, configs, averaging_mode, sweep):  # noqa: F811
    """States per shot, or probabilities of state 1, along a real-time sweep.

    A drive amplitude stands for ``rabi_amplitude``, a ``Delay`` shared by all the
    readouts for ``t1`` and ``ramsey`` (single shot and averaged).
    """
    sequence, sweeper = sweep()
    sweepers = [[sweeper]]
    opts = options(averaging_mode, AcquisitionType.DISCRIMINATION)

    results = connected.play(classified(configs), [sequence], opts, sweepers)

    assert set(results) == {ro.id for _, ro in sequence.acquisitions}
    check_states(results, opts, sweepers)


@pytest.mark.parametrize(
    "acquisition_type", [AcquisitionType.INTEGRATION, AcquisitionType.DISCRIMINATION]
)
def test_two_acquires_per_channel(connected, configs, acquisition_type):  # noqa: F811
    """Two readouts of each qubit in one shot give one result each.

    As ``readout_characterization`` (integration) and ``zeno``: both acquires of a
    channel share one kernel object, rotated when discriminating.
    """
    sequence = PulseSequence()
    for q in range(NQUBITS):
        acquisition = f"q{q}/acquisition"
        sequence.append((f"q{q}/drive", rx()))
        sequence.append((acquisition, Delay(duration=RX)))
        sequence.append((acquisition, readout()))
        sequence.append((acquisition, Delay(duration=200)))
        sequence.append((acquisition, readout()))
    opts = options(AveragingMode.SINGLESHOT, acquisition_type)

    results = connected.play(classified(configs), [sequence], opts, [])

    assert set(results) == {ro.id for _, ro in sequence.acquisitions}
    assert len(results) == 2 * NQUBITS
    if acquisition_type is AcquisitionType.DISCRIMINATION:
        check_states(results, opts, [])
    else:
        for result in results.values():
            assert result.shape == (NSHOTS, 2)
            assert not np.isnan(result).any()


def test_spin_echo_signal(connected, configs):  # noqa: F811
    """The same ``Delay`` object repeated on each channel, as ``spin_echo_signal``."""
    n = 2
    sequence = PulseSequence()
    delays = []
    for q in range(NQUBITS):
        drive, acquisition = f"q{q}/drive", f"q{q}/acquisition"
        rx90, pi = rx(), rx()
        wait, ro_wait = Delay(duration=0), Delay(duration=0)
        sequence.append((drive, rx90))
        for _ in range(n):
            sequence.extend([(drive, wait), (acquisition, ro_wait), (drive, pi)])
            sequence.extend([(drive, wait), (acquisition, ro_wait)])
        sequence.append((drive, rx90))
        sequence.append((acquisition, Delay(duration=(2 + n) * RX)))
        sequence.append((acquisition, readout()))
        delays += 2 * n * [wait] + 2 * n * [ro_wait]
    sweepers = [[duration(delays)]]
    opts = options(AveragingMode.CYCLIC)

    results = connected.play(configs, [sequence], opts, sweepers)

    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


@pytest.mark.parametrize(
    "averaging_mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT]
)
def test_duration_with_probe_sweep(connected, configs, averaging_mode):  # noqa: F811
    """A real-time duration given before a near-time probe frequency.

    The two sweeps have different sizes, so a wrong axis order changes the shape.
    """
    sequence, swept = rabi_length([0])
    sweepers = [[duration(swept, WAITS[:4])], frequencies(configs, ["q0/probe"], 3)]
    opts = options(averaging_mode)

    results = connected.play(configs, [sequence], opts, sweepers)

    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


def test_rabi_length_align(connected, configs):  # noqa: F811
    """A swept pulse aligned with the readout, as ``rabi_length`` with ``use_align``.

    The lengths are off the 8 ns grid: the readout section starts on the grid.
    """
    pulse = rx()
    sequence = PulseSequence([("q0/drive", pulse)])
    sequence.align(["q0/drive", "q0/acquisition"])
    sequence.append(("q0/acquisition", readout()))
    sweepers = [[duration([pulse], np.array([20, 36, 52]))]]
    opts = options(AveragingMode.CYCLIC)

    results = connected.play(configs, [sequence], opts, sweepers)

    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


def start(compiled, controller, signal: str) -> float:
    """Time in ns of the first output sample of ``signal``, in the first shot."""
    channel = controller.session.device_setup.logical_signal_by_uid(signal)
    snippet = OutputSimulator(compiled).get_snippet(
        channel.physical_channel, start=0, output_length=2e-6
    )
    return snippet.time[np.flatnonzero(np.abs(snippet.wave) > 1e-6)[0]] / NS


@pytest.mark.parametrize(
    "length,expected", [(48, 48), (50, 56)], ids=["on-grid", "off-grid"]
)
def test_align(connected, configs, monkeypatch, length, expected):  # noqa: F811
    """A readout aligned to one drive only starts when that drive ends.

    The other drive is longer and not aligned, so it does not delay the readout.
    After a pulse off the 8 ns grid, the readout starts at the next grid point.
    """
    sequence = PulseSequence(
        [
            ("q0/drive", Pulse(duration=length, amplitude=0.5, envelope=Rectangular())),
            ("q1/drive", Pulse(duration=200, amplitude=0.5, envelope=Rectangular())),
        ]
    )
    sequence.align(["q0/drive", "q0/acquisition"])
    sequence.append(("q0/acquisition", readout()))
    compiled = []
    compile = connected.session.compile
    monkeypatch.setattr(
        connected.session,
        "compile",
        lambda experiment: compiled.append(compile(experiment)) or compiled[-1],
    )

    connected.play(configs, [sequence], options(AveragingMode.CYCLIC), [])

    drive = start(compiled[0], connected, "q0/drive")
    probe = start(compiled[0], connected, "q0/probe")
    assert probe - drive == pytest.approx(expected)


def test_unsupported(connected, configs):  # noqa: F811
    sequence = readouts([0])
    opts = options(AveragingMode.CYCLIC)
    drive = Pulse(duration=40, amplitude=0.5, envelope=Rectangular())
    sequence = PulseSequence([("q0/drive", drive)]) | sequence
    for parameter, pulse in [
        (Parameter.duration_interpolated, drive),
        (Parameter.duration, sequence.acquisitions[0][1]),
    ]:
        sweeper = Sweeper(parameter=parameter, values=np.array([40]), pulses=[pulse])
        with pytest.raises(NotImplementedError, match=parameter.name):
            connected.play(configs, [sequence], opts, [[sweeper]])
    # a flux line has no oscillator
    flux = Sweeper(
        parameter=Parameter.frequency, values=np.array([1e6]), channels=["q0/flux"]
    )
    with pytest.raises(NotImplementedError, match="frequency of a flux"):
        connected.play(configs, [sequence], opts, [[flux]])
    # nor a phase to increment
    with pytest.raises(NotImplementedError, match="VirtualZ on channel 'q0/flux'"):
        connected.play(
            configs, [PulseSequence([("q0/flux", VirtualZ(phase=0.1))])], opts, []
        )
    for update in (
        {"averaging_mode": AveragingMode.SEQUENTIAL},
        {"acquisition_type": AcquisitionType.RAW},
    ):
        with pytest.raises(NotImplementedError):
            connected.play(configs, [sequence], opts.model_copy(update=update), [])


def loops(experiment) -> list:
    """Sweeps and acquire loop of an experiment, from the outermost."""
    found = []
    sections = list(experiment.sections)
    while len(sections) > 0:
        section = sections.pop(0)
        if isinstance(section, (AcquireLoopRt, Sweep)):
            found.append(section)
        sections = [s for s in section.children if isinstance(s, Section)] + sections
    return found


@pytest.mark.parametrize("reset", [True, False])
@pytest.mark.parametrize("sweeps", ["none", "rt", "rt_rt", "nt_rt"])
def test_phase_reset(connected, configs, monkeypatch, reset, sweeps):  # noqa: F811
    """Only the innermost real-time loop resets the oscillator phases."""
    sequence, amplitude = swept_amplitude()
    drives = frequencies(configs, [f"q{q}/drive" for q in range(NQUBITS)], 4)
    probes = frequencies(configs, [f"q{q}/probe" for q in range(NQUBITS)], 4)
    sweepers = {
        "none": [],
        "rt": [[amplitude]],
        "rt_rt": [drives, [amplitude]],
        "nt_rt": [probes, [amplitude]],
    }[sweeps]
    experiments = []
    compile = connected.session.compile
    monkeypatch.setattr(
        connected.session,
        "compile",
        lambda experiment: experiments.append(experiment) or compile(experiment),
    )
    connected.reset_oscillator_phase = reset

    connected.play(configs, [sequence], options(AveragingMode.CYCLIC), sweepers)

    flags = [loop.reset_oscillator_phase for loop in loops(experiments[0])]
    assert len(flags) == len(sweepers) + 1
    assert flags == [False] * (len(flags) - 1) + [reset]


PHASES = np.linspace(0, 2 * np.pi, 5, endpoint=False)
"""Swept phases, in rad."""


def check(results, opts, sweepers):
    """Results of either acquisition type: shape, and no NaN."""
    if opts.acquisition_type is AcquisitionType.DISCRIMINATION:
        check_states(results, opts, sweepers)
        return
    for result in results.values():
        assert result.shape == opts.results_shape(sweepers)
        assert not np.isnan(result).any()


def drive_output(connected, configs, monkeypatch, sequences) -> list[np.ndarray]:  # noqa: F811
    """Baseband samples of each pulse played on ``q0/drive`` in the first shot.

    Each sequence must hold a single pulse on ``q0/drive``.
    """
    compiled = []
    compile = connected.session.compile
    monkeypatch.setattr(
        connected.session,
        "compile",
        lambda experiment: compiled.append(compile(experiment)) or compiled[-1],
    )
    connected.play(configs, sequences, options(AveragingMode.CYCLIC), [])
    channel = connected.session.device_setup.logical_signal_by_uid("q0/drive")
    wave = (
        OutputSimulator(compiled[0])
        .get_snippet(channel.physical_channel, start=0, output_length=10e-6)
        .wave
    )
    edges = np.flatnonzero(np.diff((np.abs(wave) > 1e-6).astype(int)))
    starts, ends = edges[::2] + 1, edges[1::2] + 1
    return [wave[s:e] for s, e in zip(starts, ends)][: len(sequences)]


def test_phase_direction(connected, configs, monkeypatch):  # noqa: F811
    """A relative phase rotates as the Q component of the envelope, as in qibolab.

    A phase of pi/2 on a pure I envelope gives the pulse whose Q is that envelope.
    """
    gaussian = Gaussian(rel_sigma=1 / 6)
    samples = int(RX * connected.sampling_rate)
    phased = Pulse(
        duration=RX, amplitude=0.5, envelope=gaussian, relative_phase=np.pi / 2
    )
    quadrature = Pulse(
        duration=RX,
        amplitude=0.5,
        envelope=Custom(i_=np.zeros(samples), q_=gaussian.i(samples)),
    )

    phased, quadrature = drive_output(
        connected,
        configs,
        monkeypatch,
        [PulseSequence([("q0/drive", p)]) for p in (phased, quadrature)],
    )

    np.testing.assert_allclose(phased, quadrature, atol=1e-6)
    assert np.angle(phased[np.argmax(np.abs(phased))]) == pytest.approx(np.pi / 2)


def test_virtual_z(connected, configs, monkeypatch):  # noqa: F811
    """A virtual Z adds its phase to the later pulses of its channel.

    It gives the same pulse as a relative phase, and it does not carry over to the
    next sequence.
    """
    theta = 0.7
    virtual = PulseSequence([("q0/drive", VirtualZ(phase=theta)), ("q0/drive", rx())])
    plain = PulseSequence([("q0/drive", rx())])
    phased = PulseSequence(
        [("q0/drive", rx().model_copy(update={"relative_phase": theta}))]
    )

    virtual, plain, phased = drive_output(
        connected, configs, monkeypatch, [virtual, plain, phased]
    )

    np.testing.assert_allclose(virtual, phased, atol=1e-6)
    assert np.angle(virtual[np.argmax(np.abs(virtual))]) == pytest.approx(theta)
    np.testing.assert_allclose(plain.imag, 0, atol=1e-6)


def second_rotation(qubits) -> tuple[PulseSequence, list[Pulse]]:
    """Two pi/2 pulses per qubit, the second to be swept in phase, as ``qubit_vz``."""
    sequence = PulseSequence()
    second = []
    for q in qubits:
        first, last = rx(), rx()
        second.append(last)
        sequence.append((f"q{q}/drive", first))
        sequence.append((f"q{q}/drive", last))
        sequence.append((f"q{q}/acquisition", Delay(duration=2 * RX)))
        sequence.append((f"q{q}/acquisition", readout()))
    return sequence, second


ACQUISITIONS = [AcquisitionType.INTEGRATION, AcquisitionType.DISCRIMINATION]


@pytest.mark.parametrize("acquisition_type", ACQUISITIONS)
@pytest.mark.parametrize(
    "averaging_mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT]
)
def test_relative_phase_sweep(
    connected,
    configs,  # noqa: F811
    averaging_mode,
    acquisition_type,
):
    """Real-time phase of one pulse per qubit, as ``qubit_vz``."""
    sequence, pulses = second_rotation(range(NQUBITS))
    sweepers = [
        [Sweeper(parameter=Parameter.relative_phase, values=PHASES, pulses=pulses)]
    ]
    opts = options(averaging_mode, acquisition_type)

    results = connected.play(classified(configs), [sequence], opts, sweepers)

    check(results, opts, sweepers)


@pytest.mark.parametrize("acquisition_type", ACQUISITIONS)
@pytest.mark.parametrize(
    "averaging_mode", [AveragingMode.CYCLIC, AveragingMode.SINGLESHOT]
)
def test_virtual_z_sweep(connected, configs, averaging_mode, acquisition_type):  # noqa: F811
    """Many virtual Z's in one group of sweepers, as ``standard_rb_sweeper``.

    Each virtual Z object is shared by the drives of all the qubits, and the same
    pi/2 pulse is repeated on each drive.
    """
    qubits = range(3)
    vzs = [VirtualZ(phase=0.0) for _ in range(9)]
    pulses = {q: rx() for q in qubits}
    sequence = PulseSequence()
    for vz in vzs:
        for q in qubits:
            sequence.append((f"q{q}/drive", vz))
            sequence.append((f"q{q}/drive", pulses[q]))
    sequence = sequence | readouts(qubits)
    sweepers = [
        [
            Sweeper(parameter=Parameter.phase, values=-PHASES * k, pulses=[vz])
            for k, vz in enumerate(vzs)
        ]
    ]
    opts = options(averaging_mode, acquisition_type)

    results = connected.play(classified(configs), [sequence], opts, sweepers)

    check(results, opts, sweepers)


@pytest.mark.parametrize("acquisition_type", ACQUISITIONS)
def test_virtual_z_sweep_across_sequences(
    connected,
    configs,  # noqa: F811
    acquisition_type,
):
    """One sweeper of virtual Z's in several sequences, as ``correct_virtual_z_phases``."""
    vzs = [VirtualZ(phase=0.0) for _ in range(2)]
    sequences = [
        PulseSequence([("q0/drive", rx()), ("q0/drive", vz), ("q0/drive", rx())])
        | readouts([0])
        for vz in vzs
    ]
    sweepers = [[Sweeper(parameter=Parameter.phase, values=-PHASES, pulses=vzs)]]
    opts = options(AveragingMode.CYCLIC, acquisition_type)

    results = connected.play(classified(configs), sequences, opts, sweepers)

    assert len(results) == 2
    check(results, opts, sweepers)


@pytest.mark.parametrize("acquisition_type", ACQUISITIONS)
def test_fixed_phases(connected, configs, acquisition_type):  # noqa: F811
    """Fixed virtual Z's and phases in many sequences, as ``allxy`` and ``standard_rb``.

    The same pulse is also played with phases 0 and pi, with the same id, as
    ``drag_tuning`` does.
    """
    pulse = rx()
    negative = pulse.model_copy(update={"relative_phase": np.pi})
    sequences = [
        PulseSequence(
            [
                ("q0/drive", pulse),
                ("q0/drive", negative),
                ("q0/drive", VirtualZ(phase=phase)),
                ("q0/drive", rx().model_copy(update={"relative_phase": np.pi / 2})),
            ]
        )
        | readouts([0])
        for phase in (0.0, np.pi / 2, -np.pi)
    ]
    opts = options(AveragingMode.SINGLESHOT, acquisition_type)

    results = connected.play(classified(configs), sequences, opts, [])

    assert len(results) == len(sequences)
    check(results, opts, [])


def test_phase_with_probe_sweep(connected, configs):  # noqa: F811
    """A real-time phase given before a near-time probe frequency, of other size."""
    sequence, pulses = second_rotation([0])
    sweepers = [
        [Sweeper(parameter=Parameter.relative_phase, values=PHASES, pulses=pulses)],
        frequencies(configs, ["q0/probe"], points=3),
    ]
    opts = options(AveragingMode.SINGLESHOT)

    results = connected.play(configs, [sequence], opts, sweepers)

    check(results, opts, sweepers)
