"""Conversion of qibolab sweepers to LabOne Q sweep parameters."""

from enum import Enum, auto

import numpy as np
from laboneq.simple import Calibration, ModulationType, SweepParameter

from qibolab._core.components import Channel, Config
from qibolab._core.identifier import ChannelId
from qibolab._core.pulses import Delay, PulseId, PulseLike, Readout
from qibolab._core.sequence import PulseSequence
from qibolab._core.sweeper import ParallelSweepers, Parameter

__all__ = []


class Target(Enum):
    """What a sweep acts on, which decides whether it can run in real time."""

    DRIVE = auto()
    """A channel modulated by the hardware (SHFSG), or a pulse on it."""
    PROBE = auto()
    """A channel modulated by the software (SHFQA probe and acquisition), or a pulse
    on it."""
    FLUX = auto()
    """A channel without oscillator (HDAWG), or a pulse on it."""
    READOUT = auto()
    DELAY = auto()


SUPPORTED = {
    Parameter.frequency: {Target.DRIVE, Target.PROBE},
    Parameter.offset: {Target.FLUX},
    Parameter.amplitude: {Target.DRIVE, Target.FLUX, Target.PROBE, Target.READOUT},
    Parameter.duration: {Target.DRIVE, Target.FLUX, Target.PROBE, Target.DELAY},
    Parameter.relative_phase: {Target.DRIVE},
    Parameter.phase: {Target.DRIVE},
}
"""Targets that each parameter can be swept on."""


def _real_time(parameter: Parameter, target: Target) -> bool:
    """Whether a supported sweep runs in real time, or else in near time.

    An SHFQA generator cannot be swept in real time in integration mode, so the probe
    and the readouts are swept in near time. A DC offset is set when the experiment
    is initialized, so it is swept in near time too.
    """
    return parameter is not Parameter.offset and target in (
        Target.DRIVE,
        Target.FLUX,
        Target.DELAY,
    )


NS = 1e-9
"""Qibolab times are in ns, LabOne Q ones in s."""

Swept = dict[PulseId, dict[str, SweepParameter]]
"""Swept arguments of each operation, by its id and the LabOne Q keyword."""

Axes = list[int | None]
"""Qibolab sweeper of each axis of the LabOne Q results, ``None`` for the shots."""


def _channels_of(sequences: list[PulseSequence]) -> dict[PulseId, ChannelId]:
    """Channel each operation of the sequences is played on, by its id."""
    return {op.id: id for sequence in sequences for id, op in sequence}


def _channel_target(id: ChannelId, calibration: Calibration) -> Target:
    """Target of a channel, from the oscillator built by the calibration."""
    oscillator = calibration[id].oscillator
    if oscillator is None:
        return Target.FLUX
    if oscillator.modulation_type is ModulationType.HARDWARE:
        return Target.DRIVE
    return Target.PROBE


def _pulse_target(
    pulse: PulseLike,
    calibration: Calibration,
    pulse_channels: dict[PulseId, ChannelId],
) -> Target:
    """Target of an operation, from the channel it is played on in the sequences."""
    if isinstance(pulse, Delay):
        return Target.DELAY
    if isinstance(pulse, Readout):
        return Target.READOUT
    return _channel_target(pulse_channels[pulse.id], calibration)


def _parameter(
    parameter: Parameter,
    target: ChannelId | PulseLike,
    values: np.ndarray,
    channels: dict[ChannelId, Channel],
    configs: dict[str, Config],
    calibration: Calibration,
    swept: Swept,
) -> SweepParameter:
    """LabOne Q parameter sweeping ``parameter`` of ``target``, and where it goes.

    - frequency of a channel: it replaces the frequency of the channel's oscillator
      in ``calibration``, as an intermediate frequency;
    - offset of a DC channel: it replaces its ``voltage_offset`` in ``calibration``,
      so the values are absolute;
    - amplitude, duration and phases of an operation: it is recorded in ``swept``, to
      be used when the operation is played; phases with their sign flipped, as in
      :func:`.pulse.play`.
    """
    if parameter is Parameter.frequency:
        lo = configs[channels[target].lo].frequency
        oscillator = calibration[target].oscillator
        oscillator.frequency = SweepParameter(values=values - lo)
        return oscillator.frequency
    if parameter is Parameter.offset:
        calibration[target].voltage_offset = SweepParameter(values=values)
        return calibration[target].voltage_offset
    if parameter is Parameter.amplitude:
        key = "amplitude"
    elif parameter is Parameter.relative_phase:
        key, values = "phase", -values
    elif parameter is Parameter.phase:
        key, values = "increment_oscillator_phase", -values
    else:
        key, values = "time" if isinstance(target, Delay) else "length", values * NS
    swept.setdefault(target.id, {})[key] = SweepParameter(values=values)
    return swept[target.id][key]


def _group(
    group: ParallelSweepers,
    channels: dict[ChannelId, Channel],
    configs: dict[str, Config],
    calibration: Calibration,
    swept: Swept,
    pulse_channels: dict[PulseId, ChannelId],
) -> tuple[list[SweepParameter], bool]:
    """Sweep parameters of one group of parallel sweepers, and whether in real time.

    Each sweep must be in :data:`SUPPORTED`, and :func:`_real_time` tells where it
    runs. The group runs in real time only if all its sweeps can: a group that
    mixes the two runs in near time, where every sweep can run.
    """
    parameters = []
    real_time = []
    for sweeper in group:
        if sweeper.channels is not None:
            targets = [
                (id, _channel_target(id, calibration)) for id in sweeper.channels
            ]
        else:
            pulses = {p.id: p for p in sweeper.pulses}.values()
            targets = [
                (p, _pulse_target(p, calibration, pulse_channels)) for p in pulses
            ]
        for target, kind in targets:
            if kind not in SUPPORTED.get(sweeper.parameter, ()):
                raise NotImplementedError(
                    f"Sweeping the {sweeper.parameter.name} of a "
                    f"{kind.name.lower()} is not supported."
                )
            real_time.append(_real_time(sweeper.parameter, kind))
            parameters.append(
                _parameter(
                    sweeper.parameter,
                    target,
                    sweeper.values,
                    channels,
                    configs,
                    calibration,
                    swept,
                )
            )
    return parameters, all(real_time)


def split(
    sweepers: list[ParallelSweepers],
    sequences: list[PulseSequence],
    channels: dict[ChannelId, Channel],
    configs: dict[str, Config],
    calibration: Calibration,
    swept: Swept,
) -> tuple[list[list[SweepParameter]], list[list[SweepParameter]], Axes]:
    """Split the sweepers in near-time and real-time groups, keeping their order.

    Each group of parallel sweepers becomes one list of sweep parameters, to be
    opened as a single LabOne Q sweep. A group runs in real time if all its sweeps
    can.

    The last element maps the axes of the LabOne Q results, which are the near-time
    sweeps, then the shots, then the real-time ones, back to the qibolab sweepers.
    """
    near: list[list[SweepParameter]] = []
    real: list[list[SweepParameter]] = []
    near_axes: Axes = []
    real_axes: Axes = []
    pulse_channels = _channels_of(sequences)
    for index, group in enumerate(sweepers):
        parameters, real_time = _group(
            group, channels, configs, calibration, swept, pulse_channels
        )
        # LabOne Q cannot compile an unevenly spaced frequency sweep nested in a
        # real-time sweep ("c_freq_osc_0 already declared")
        if real and any(
            s.parameter is Parameter.frequency
            and abs(np.diff(s.values, 2)).max(initial=0) > 1e-4
            for s in group
        ):
            real_time = False
        if real_time:
            real.append(parameters)
            real_axes.append(index)
        else:
            near.append(parameters)
            near_axes.append(index)
    return near, real, near_axes + [None] + real_axes
