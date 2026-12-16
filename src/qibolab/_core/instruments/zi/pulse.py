"""Conversion of qibolab sequences to LabOne Q operations."""

import numpy as np
from laboneq.dsl.experiment import PulseFunctional
from laboneq.simple import Experiment, Section, pulse_library
from pydantic import TypeAdapter

from qibolab._core.components import Channel, Config, DcChannel, IqChannel
from qibolab._core.execution_parameters import AcquisitionType
from qibolab._core.identifier import ChannelId
from qibolab._core.pulses import (
    Align,
    Delay,
    Envelope,
    Pulse,
    Readout,
    Rectangular,
)
from qibolab._core.sequence import PulseSequence

from .sweep import NS, Swept

__all__ = []

Pulses = dict[tuple, PulseFunctional]
"""LabOne Q pulses of one experiment, by the arguments that built them."""


@pulse_library.register_pulse_functional
def qibolab_envelope(x, length, sampling_rate, envelope: dict, **_):
    """Samples of the qibolab ``envelope`` at the points ``x``, in [-1, 1).

    The envelope is sampled at the pulse's actual length, so that it can be swept.
    """
    shape = TypeAdapter(Envelope).validate_python(envelope)
    samples = round(length * sampling_rate)
    index = np.rint((x + 1) / 2 * samples).astype(int)
    return (shape.i(samples) + 1j * shape.q(samples))[index]


def waveform(pulses: Pulses, envelope: Envelope, duration: float) -> PulseFunctional:
    """Unit-amplitude LabOne Q pulse with the shape of a qibolab envelope.

    Equal envelopes give the same object from ``pulses``, since an SHFQA output can
    only hold one waveform.
    """
    key = (envelope, duration)
    if key not in pulses:
        pulses[key] = qibolab_envelope(
            length=duration * NS, envelope=envelope.model_dump(mode="json")
        )
    return pulses[key]


def kernel(pulses: Pulses, duration: float, angle: float) -> PulseFunctional:
    """Integration weights that rotate the signal by ``angle``.

    The SHFQA integrates the signal times the conjugated weights, so the real part of
    the result is the first component of the I/Q point rotated by ``angle``, the one
    the threshold is compared to. Equal weights give the same object from ``pulses``,
    since an acquire signal can only hold one kernel.
    """
    key = (duration, angle)
    if key not in pulses:
        pulses[key] = pulse_library.const(
            length=duration * NS, amplitude=np.exp(-1j * angle)
        )
    return pulses[key]


def custom_kernel(
    pulses: Pulses,
    id: ChannelId,
    weights: np.ndarray,
    duration: float,
    angle: float,
    sampling_rate: float,
):
    """Custom integration ``weights`` of the acquisition channel ``id``.

    They are the qibolab kernel ``k``, applied as ``sum(k * s)`` to the signal ``s``
    demodulated at the probe's intermediate frequency.
    """
    if len(weights) != round(duration * sampling_rate):
        raise ValueError(
            f"Integration kernel of '{id}' has {len(weights)} samples, while the "
            f"acquisition lasts {round(duration * sampling_rate)}."
        )
    key = (id, angle)
    if key not in pulses:
        pulses[key] = pulse_library.sampled_pulse(
            samples=np.asarray(weights) * np.exp(-1j * angle)
        )
    return pulses[key]


def play(
    experiment: Experiment,
    sequence: PulseSequence,
    channels: dict[ChannelId, Channel],
    configs: dict[str, Config],
    swept: Swept,
    pulses: Pulses,
    acquisition_type: AcquisitionType,
    sampling_rate: float,
) -> None:
    """Add the operations of ``sequence`` to the current section of ``experiment``.

    The operations of each channel go into a section of their own, and an
    :class:`Align` starts new sections on its channels, played after the previous
    ones of the same channels. A :class:`Readout` ends the section of its channel, so
    that further operations go into the next one.

    A pulse on a DC channel (flux) has no phase. A :class:`Readout` plays its probe
    pulse and acquires at the same time, integrating with the ``kernel`` of the
    channel, sampled at ``sampling_rate``, or with unit weights when it has none or
    when acquiring RAW traces; when discriminating, the weights also rotate by the
    ``iq_angle`` of the channel. A delay on an acquisition channel also delays its probe
    channel, to keep them aligned. Swept arguments are taken from ``swept``, by the id
    of the operation. LabOne Q pulses are taken from ``pulses``, and added to it when
    missing, so that all the sequences of an experiment share them.
    """
    sections: dict[ChannelId, Section] = {}
    after: dict[ChannelId, list[str]] = {}

    def section(id: ChannelId) -> Section:
        """Current section of the channel ``id``."""
        if id not in sections:
            sections[id] = Section(play_after=after.pop(id, None))
            experiment.add(sections[id])
        return sections[id]

    for id, op in sequence:
        if isinstance(op, Align):
            previous = [section(ch).uid for ch in op.channels]
            for ch in op.channels:
                after[ch] = previous
                del sections[ch]
            continue
        channel = channels[id]
        probe = channel.iqout(id)
        kwargs = swept.get(op.id, {})
        if isinstance(op, Delay):
            for signal in {id, probe} - {None}:
                section(id).delay(signal, **({"time": op.duration * NS} | kwargs))
        elif isinstance(op, Pulse) and isinstance(channel, (IqChannel, DcChannel)):
            phase = (
                {} if isinstance(channel, DcChannel) else {"phase": op.relative_phase}
            )
            section(id).play(
                id,
                pulse=waveform(pulses, op.envelope, op.duration),
                **({"amplitude": op.amplitude} | phase | kwargs),
            )
        elif isinstance(op, Readout):
            section(id).play(
                probe,
                pulse=waveform(pulses, op.probe.envelope, op.probe.duration),
                phase=op.probe.relative_phase,
                **({"amplitude": op.probe.amplitude} | kwargs),
            )
            config, duration = configs[id], op.acquisition.duration
            discriminate = acquisition_type is AcquisitionType.DISCRIMINATION
            angle = (config.iq_angle or 0.0) if discriminate else 0.0
            if (
                config.kernel is not None
                and acquisition_type is not AcquisitionType.RAW
            ):
                weights = custom_kernel(
                    pulses, id, config.kernel, duration, angle, sampling_rate
                )
            elif discriminate:
                weights = kernel(pulses, duration, angle)
            else:
                weights = waveform(pulses, Rectangular(), duration)
            section(id).acquire(id, handle=str(op.id), kernel=weights)
            # a section that acquires may play only once per signal
            after[id] = [sections.pop(id).uid]
        else:
            raise NotImplementedError(
                f"{type(op).__name__} on channel '{id}' is not supported."
            )
