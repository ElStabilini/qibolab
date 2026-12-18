"""Conversion of qibolab sequences to LabOne Q operations."""

import pickle

import numpy as np
from laboneq.dsl.experiment import PulseFunctional
from laboneq.simple import Experiment, Section, pulse_library

from qibolab._core.components import Channel, Config, DcChannel, IqChannel
from qibolab._core.identifier import ChannelId
from qibolab._core.pulses import (
    Align,
    Delay,
    Envelope,
    Pulse,
    Readout,
    Rectangular,
    VirtualZ,
)
from qibolab._core.sequence import PulseSequence

from .sweep import NS, Swept

__all__ = []

Pulses = dict[tuple, PulseFunctional]
"""LabOne Q pulses of one experiment, by the arguments that built them."""


@pulse_library.register_pulse_functional
def qibolab_envelope(x, length, sampling_rate, envelope: bytes, **_):
    """Samples of the pickled qibolab ``envelope`` at the points ``x``, in [-1, 1).

    The envelope is sampled at the pulse's actual length, so that it can be swept.
    """
    shape = pickle.loads(envelope)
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
        # LabOne Q only accepts plain values and bytes as pulse parameters. Pickling
        # keeps the envelope's own class, so envelopes defined outside qibolab (such as
        # qibocal cryoscope's PaddedRectangular) work, whereas the JSON of the envelope
        # can only be read back as one of qibolab's own envelopes.
        # Limit: the envelope's class must be importable where LabOne Q samples it, i.e.
        # a saved experiment can only be compiled where the defining package is installed.
        pulses[key] = qibolab_envelope(
            length=duration * NS,
            envelope=pickle.dumps(envelope),
            can_compress=True,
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


def play(
    experiment: Experiment,
    sequence: PulseSequence,
    channels: dict[ChannelId, Channel],
    configs: dict[str, Config],
    swept: Swept,
    pulses: Pulses,
    discriminate: bool = False,
) -> None:
    """Add the operations of ``sequence`` to the current section of ``experiment``.

    The operations of each channel go into a section of their own, and an
    :class:`Align` starts new sections on its channels, played after the previous
    ones of the same channels. A :class:`Readout` ends the section of its channel, so
    that further operations go into the next one.

    LabOne Q rotates a pulse by ``phase``, and the oscillator by
    ``increment_oscillator_phase``, opposite to the qibolab phases and to the Q
    component of the envelopes, so both are passed with their sign flipped. A
    :class:`VirtualZ` increments the phase of the oscillator of its channel, so it
    applies to all the later pulses of the sequence on it.
    A :class:`Readout` plays its probe
    pulse and acquires at the same time. A delay on an acquisition channel also delays its probe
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
                {} if isinstance(channel, DcChannel) else {"phase": -op.relative_phase}
            )
            section(id).play(
                id,
                pulse=waveform(pulses, op.envelope, op.duration),
                **({"amplitude": op.amplitude} | phase | kwargs),
            )
        elif isinstance(op, VirtualZ) and isinstance(channel, IqChannel):
            section(id).play(
                id,
                pulse=None,
                **({"increment_oscillator_phase": -op.phase} | kwargs),
            )
        elif isinstance(op, Readout) and configs[id].kernel is None:
            # the SHFQA can only move a readout on the 8 ns grid
            if id in sections and any(o.id in swept for o in sequence.channel(id)):
                after[id] = [sections.pop(id).uid]
            section(id).play(
                probe,
                pulse=waveform(pulses, op.probe.envelope, op.probe.duration),
                phase=-op.probe.relative_phase,
                **({"amplitude": op.probe.amplitude} | kwargs),
            )
            section(id).acquire(
                id,
                handle=str(op.id),
                kernel=(
                    kernel(pulses, op.acquisition.duration, configs[id].iq_angle or 0.0)
                    if discriminate
                    else waveform(pulses, Rectangular(), op.acquisition.duration)
                ),
            )
            # a section that acquires may play only once per signal
            after[id] = [sections.pop(id).uid]
        else:
            raise NotImplementedError(
                f"{type(op).__name__} on channel '{id}' is not supported."
            )
