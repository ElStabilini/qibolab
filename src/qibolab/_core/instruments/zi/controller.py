"""Zurich Instruments controller, built on LabOne Q."""

import re
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Literal

import laboneq.simple as lq
import numpy as np
from laboneq.dsl.device import DeviceSetup, create_connection
from laboneq.dsl.device.instruments import HDAWG, PQSC, SHFQA, SHFSG
from laboneq.simple import (
    Calibration,
    Experiment,
    ExperimentSignal,
    ExponentialCompensation,
    FIRCompensation,
    ModulationType,
    Oscillator,
    Precompensation,
    Session,
    SignalCalibration,
)
from pydantic import Field

from qibolab._core.components import (
    AcquisitionChannel,
    Channel,
    Config,
    DcChannel,
    ExponentialFilter,
    FiniteImpulseResponseFilter,
    IqChannel,
)
from qibolab._core.components.filters import Filter
from qibolab._core.execution_parameters import (
    AcquisitionType,
    AveragingMode,
    ExecutionParameters,
)
from qibolab._core.identifier import ChannelId, Result
from qibolab._core.instruments.abstract import Controller
from qibolab._core.pulses import PulseId
from qibolab._core.sequence import PulseSequence
from qibolab._core.sweeper import ParallelSweepers, Parameter

from . import pulse, results, sweep

__all__ = ["ZiController", "ZiInstrument"]

SAMPLING_RATE = 2.0
"""Sampling rate in GSps of SHFSG and SHFQA, and of an HDAWG set up with them."""

HDAWG_SAMPLING_RATE = 2.4
"""Sampling rate in GSps of an HDAWG in a setup without SHF instruments."""

EXPONENTIALS = 8
"""Exponential filters of an HDAWG output."""

FIR_SINGLE_TAPS = 8
"""Taps of the HDAWG FIR filter set one by one; each further coefficient sets a pair."""

FIR_TAPS = 72
"""Taps of the HDAWG FIR filter, from 40 coefficients."""

PQSC_UID = "pqsc"
"""Uid of the PQSC in the LabOne Q device setup."""

InstrumentKind = Literal["HDAWG", "SHFSG", "SHFQA"]

_AVERAGING = {
    AveragingMode.CYCLIC: lq.AveragingMode.CYCLIC,
    AveragingMode.SINGLESHOT: lq.AveragingMode.SINGLE_SHOT,
}

_ACQUISITION = {
    AcquisitionType.INTEGRATION: lq.AcquisitionType.INTEGRATION,
    AcquisitionType.DISCRIMINATION: lq.AcquisitionType.DISCRIMINATION,
}

_INSTRUMENT_CLASSES = {"HDAWG": HDAWG, "SHFSG": SHFSG, "SHFQA": SHFQA}


@dataclass(frozen=True)
class ZiInstrument:
    """User-facing description of one instrument of the rack."""

    kind: InstrumentKind
    """Instrument type."""
    serial: str
    """Device serial, e.g. ``DEV12345``.

    The LabOne data server identifies its instruments by serial.
    """
    options: str | None = None
    """Installed device options, e.g. ``SHFSG8/RTR``.

    The first option names the model (``SHFSG8``, ``SHFQA2``, ``HDAWG4``, ...), which
    fixes the number of ports and, on an SHFSG8, the synthesizer pairs.
    """

    @property
    def model(self) -> str | None:
        """Model named in :attr:`options`, e.g. ``SHFSG8``, if any."""
        if self.options is None:
            return None
        for option in self.options.split("/"):
            if re.fullmatch(rf"{self.kind}\d", option):
                return option
        return None

    @property
    def nports(self) -> int:
        """Number of ports, numbered from 0.

        It follows from :attr:`model`, as in LabOne Q: the number in the model name,
        or 8 on an SHFSG4 or SHFSG2 with the ``RTR`` option, whose internal channels
        are addressed as further ports. Without a model, it is the largest one of the
        kind.
        """
        model = self.model
        if model is None or self.options is None:
            return _MAX_PORTS[self.kind]
        if self.kind == "SHFSG" and "RTR" in self.options.split("/"):
            return 8
        return int(model[-1])


_MAX_PORTS: dict[InstrumentKind, int] = {"HDAWG": 8, "SHFSG": 8, "SHFQA": 4}
"""Number of ports of the largest model of each instrument kind."""


def _check_port(name: str, instrument: ZiInstrument, port: int) -> None:
    """Check that ``port`` exists on the instrument called ``name``."""
    if not 0 <= port < instrument.nports:
        raise ValueError(
            f"Port {port} does not exist on '{name}' "
            f"({instrument.model or instrument.kind}, "
            f"ports 0-{instrument.nports - 1})."
        )


def _logical_signal(id: ChannelId) -> ChannelId:
    """Check that a channel id can be used as a LabOne Q logical signal path.

    LabOne Q logical signals are addressed as ``group/name``, which is the form of the
    :meth:`qibolab.Qubit.default` channel ids (e.g. ``q1/drive``).
    """
    parts = id.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError(
            f"Channel id '{id}' is not of the form 'group/name', "
            "which is required to use it as a LabOne Q logical signal."
        )
    return id


_PORTS: dict[tuple[type[Channel], InstrumentKind], str] = {
    (IqChannel, "SHFSG"): "SGCHANNELS/{}/OUTPUT",
    (IqChannel, "SHFQA"): "QACHANNELS/{}/OUTPUT",
    (AcquisitionChannel, "SHFQA"): "QACHANNELS/{}/INPUT",
    (DcChannel, "HDAWG"): "SIGOUTS/{}",
}
"""LabOne Q port templates, by channel type and instrument kind."""


def _port(id: ChannelId, channel: Channel, instrument: ZiInstrument) -> str:
    """LabOne Q port of a channel, from its type and the instrument kind."""
    template = _PORTS.get((type(channel), instrument.kind))
    if template is None:
        raise ValueError(
            f"Channel '{id}' of type {type(channel).__name__} "
            f"cannot be connected to a {instrument.kind}."
        )
    assert channel.device is not None
    _check_port(channel.device, instrument, channel.port)
    return template.format(channel.port)


def device_setup(
    address: str,
    instruments: dict[str, ZiInstrument],
    pqsc: str | None,
    channels: dict[ChannelId, Channel],
) -> DeviceSetup:
    """Build the LabOne Q device setup from the qibolab channels.

    The data server is reached at ``address``, of the form ``IP:port``. Each
    instrument is added under its name as uid. Each channel becomes a logical signal,
    with the channel id as path, connected to the port given by
    :attr:`Channel.device` and :attr:`Channel.path`.
    """
    host, port = address.split(":")
    setup = DeviceSetup()
    setup.add_dataserver(host=host, port=int(port))

    for name, instrument in instruments.items():
        cls = _INSTRUMENT_CLASSES[instrument.kind]
        setup.add_instruments(
            cls(uid=name, address=instrument.serial, device_options=instrument.options)
        )
    if pqsc is not None:
        setup.add_instruments(PQSC(uid=PQSC_UID, address=pqsc))

    for id, channel in channels.items():
        if channel.device not in instruments:
            raise ValueError(
                f"Channel '{id}' refers to the unknown instrument '{channel.device}'."
            )
        instrument = instruments[channel.device]
        setup.add_connections(
            channel.device,
            create_connection(
                to_signal=_logical_signal(id), ports=_port(id, channel, instrument)
            ),
        )
    return setup


def signals(
    channels: dict[ChannelId, Channel], sequences: list[PulseSequence]
) -> list[ChannelId]:
    """Channels to be mapped to the signals of an experiment.

    Other than the channels used in ``sequences``, they include the probe channels of
    the used acquisition ones, and all the DC channels: the offset of a DC channel
    only reaches the instrument if its signal is part of the experiment.
    """
    used = {id for sequence in sequences for id in sequence.channels}
    probes = {channels[id].iqout(id) for id in used} - {None}
    dc = {id for id, ch in channels.items() if isinstance(ch, DcChannel)}
    return sorted(used | probes | dc)


def sampling_rate(instruments: dict[str, ZiInstrument]) -> float:
    """Sampling rate of the instruments in GSps.

    As LabOne Q does, all the instruments run at the SHF rate when any SHF instrument
    is present; HDAWGs on their own run at their native rate.
    """
    if all(i.kind == "HDAWG" for i in instruments.values()):
        return HDAWG_SAMPLING_RATE
    return SAMPLING_RATE


def _fir(coefficients: list[float]) -> list[float]:
    """HDAWG FIR coefficients closest to the taps ``coefficients``.

    The first :data:`FIR_SINGLE_TAPS` taps are set one by one; each further
    coefficient sets two consecutive taps, so those taps are averaged in pairs. The sum
    of the taps (the DC gain) is unchanged.
    """
    if len(coefficients) > FIR_TAPS:
        raise ValueError(
            f"The HDAWG FIR filter has {FIR_TAPS} taps, {len(coefficients)} given."
        )
    pairs = coefficients[FIR_SINGLE_TAPS:]
    pairs = np.reshape(pairs + [0.0] * (len(pairs) % 2), (-1, 2)).mean(axis=1)
    return coefficients[:FIR_SINGLE_TAPS] + pairs.tolist()


def precompensation(
    filters: list[Filter], sampling_rate: float
) -> Precompensation | None:
    """HDAWG precompensation applying ``filters``, ``None`` without filters.

    The HDAWG exponential filter is the same as :class:`ExponentialFilter`, with its
    time constant in s instead of samples at ``sampling_rate`` (GSps). The FIR taps
    are mapped by :func:`_fir`. The HDAWG has up to :data:`EXPONENTIALS` exponential
    filters and one FIR filter.
    """
    exponentials = [f for f in filters if isinstance(f, ExponentialFilter)]
    firs = [f for f in filters if isinstance(f, FiniteImpulseResponseFilter)]
    if len(exponentials) > EXPONENTIALS or len(firs) > 1:
        raise NotImplementedError(
            f"An HDAWG output has up to {EXPONENTIALS} exponential filters and 1 FIR "
            f"filter: {len(exponentials)} and {len(firs)} given."
        )
    if len(filters) == 0:
        return None
    return Precompensation(
        exponential=[
            ExponentialCompensation(
                timeconstant=f.tau / sampling_rate * pulse.NS, amplitude=f.amplitude
            )
            for f in exponentials
        ]
        or None,
        FIR=FIRCompensation(coefficients=_fir(firs[0].coefficients)) if firs else None,
    )


def calibration(
    ids: list[ChannelId],
    channels: dict[ChannelId, Channel],
    instruments: dict[str, ZiInstrument],
    configs: dict[str, Config],
) -> Calibration:
    """Build the LabOne Q calibration of the channels ``ids`` from their configs.

    Channels with the same LO name share the LO, and its ``power`` is their output
    range.
    """
    los: dict[str, Oscillator] = {}
    oscillators: dict[ChannelId, Oscillator] = {}

    def lo(id: ChannelId) -> Oscillator:
        name = channels[id].lo
        if name is None:
            raise ValueError(f"Channel '{id}' has no LO.")
        return los.setdefault(name, Oscillator(frequency=configs[name].frequency))

    def oscillator(id: ChannelId) -> Oscillator:
        software = instruments[channels[id].device].kind == "SHFQA"
        return oscillators.setdefault(
            id,
            Oscillator(
                frequency=configs[id].frequency - lo(id).frequency,
                modulation_type=(
                    ModulationType.SOFTWARE if software else ModulationType.HARDWARE
                ),
            ),
        )

    calib = Calibration()
    for id in ids:
        channel, config = channels[id], configs[id]
        if isinstance(channel, DcChannel):
            calib[id] = SignalCalibration(
                voltage_offset=config.offset,
                range=config.power_range,
                precompensation=precompensation(
                    config.filters, sampling_rate(instruments)
                ),
            )
        elif isinstance(channel, AcquisitionChannel):
            calib[id] = SignalCalibration(
                oscillator=oscillator(channel.probe),
                port_delay=config.delay * pulse.NS,
                range=config.power_range,
                threshold=config.threshold,
            )
        else:
            calib[id] = SignalCalibration(
                oscillator=oscillator(id),
                local_oscillator=lo(id),
                range=configs[channels[id].lo].power,
            )
    return calib


class ZiController(Controller):
    """Controller for a Zurich Instruments rack, driven through LabOne Q.

    The qibolab channels are the source of truth for the wiring: each channel has the
    instrument name as :attr:`Channel.device` and the 0-based port number as
    :attr:`Channel.path`. The LabOne Q device setup is built from them on
    :meth:`connect`.
    """

    address: str
    """IP address and port of the LabOne data server.

    Has the form XXX.XXX.XXX.XXX:XXX.
    """
    instruments: dict[str, ZiInstrument] = Field(default_factory=dict)
    """Instruments carrying the channels, by name."""
    pqsc: str | None = None
    """Serial of the PQSC synchronizing the instruments, if any."""
    emulation: bool = False
    """Run on the LabOne Q emulator, without hardware."""
    keep_dc_offsets_on: bool = True
    """Keep the DC offsets on after disconnecting.

    With ``False``, :meth:`disconnect` sets the offset of every DC channel to 0.
    """
    reset_oscillator_phase: bool = True
    """Reset the oscillator phases at every shot and real-time sweep point.

    It is LabOne Q's ``reset_oscillator_phase``, set on the innermost real-time loop.
    The phase of the LOs can't be reset.
    """

    _session: Session | None = None

    @property
    def sampling_rate(self) -> float:
        """Sampling rate of the instruments in GSps, see :func:`sampling_rate`."""
        return sampling_rate(self.instruments)

    @property
    def is_connected(self) -> bool:
        """Determine connection status."""
        return self._session is not None

    @property
    def session(self) -> Session:
        """LabOne Q session, available while connected."""
        assert self._session is not None
        return self._session

    def connect(self) -> None:
        """Build the device setup and connect to the instruments."""
        if self.is_connected:
            return
        setup = device_setup(self.address, self.instruments, self.pqsc, self.channels)
        session = Session(setup)
        session.connect(do_emulation=self.emulation)
        self._session = session

    def disconnect(self) -> None:
        """Disconnect from the instruments.

        DC offsets are zeroed first, unless :attr:`keep_dc_offsets_on` is set.
        """
        if not self.is_connected:
            return
        if not self.keep_dc_offsets_on:
            self._set_dc_offsets(
                {
                    id: SignalCalibration(voltage_offset=0.0)
                    for id, ch in self.channels.items()
                    if isinstance(ch, DcChannel)
                }
            )
        self.session.disconnect()
        self._session = None

    def _experiment(self, ids: list[ChannelId], calib: Calibration) -> Experiment:
        """Experiment with the channels ``ids`` as signals, calibrated by ``calib``."""
        experiment = Experiment(signals=[ExperimentSignal(id) for id in ids])
        for id in ids:
            experiment.map_signal(
                id, self.session.device_setup.logical_signal_by_uid(id)
            )
        experiment.set_calibration(calib)
        return experiment

    def _set_dc_offsets(self, offsets: dict[ChannelId, SignalCalibration]) -> None:
        """Apply the calibrations ``offsets`` of DC channels: offset and precompensation.

        A mapped signal's calibration is applied when the experiment is initialized,
        so an experiment with an empty real-time loop is enough.
        """
        if len(offsets) == 0:
            return
        calib = Calibration()
        for id, signal in offsets.items():
            calib[id] = signal
        experiment = self._experiment(list(offsets), calib)
        with experiment.acquire_loop_rt(count=1):
            pass
        self.session.run(self.session.compile(experiment))

    def play(
        self,
        configs: dict[str, Config],
        sequences: list[PulseSequence],
        options: ExecutionParameters,
        sweepers: list[ParallelSweepers],
    ) -> dict[PulseId, Result]:
        """Execute the sequences in a single LabOne Q experiment.

        Each sequence starts with the phase reset of the hardware oscillators, and is followed by the relaxation time.
        Sweeps on a
        hardware-modulated channel and of delays run in real time, the outermost one split in chunks when it does not fit in
        the instruments' memory; the ones on a software-modulated channel (probe) and
        on a DC channel run in near time, around it. After an offset
        sweep, the swept DC channels are set back to their configured offsets.
        """

        if options.acquisition_type not in _ACQUISITION:
            raise NotImplementedError(f"{options.acquisition_type} is not supported.")
        if options.averaging_mode not in _AVERAGING:
            raise NotImplementedError(f"{options.averaging_mode} is not supported.")

        ids = signals(self.channels, sequences)
        calib = calibration(ids, self.channels, self.instruments, configs)
        experiment = self._experiment(ids, calib)
        swept: sweep.Swept = {}
        near, real, axes = sweep.split(
            sweepers, sequences, self.channels, configs, calib, swept
        )
        with ExitStack() as stack:
            for group in near:
                stack.enter_context(experiment.sweep(parameter=group))
            stack.enter_context(
                experiment.acquire_loop_rt(
                    count=options.nshots,
                    averaging_mode=_AVERAGING[options.averaging_mode],
                    acquisition_type=_ACQUISITION[options.acquisition_type],
                    reset_oscillator_phase=self.reset_oscillator_phase
                    and len(real) == 0,
                )
            )
            for i, group in enumerate(real):
                # LabOne Q splits the outermost sweep when it exceeds the memory
                stack.enter_context(
                    experiment.sweep(
                        parameter=group,
                        auto_chunking=i == 0,
                        reset_oscillator_phase=self.reset_oscillator_phase
                        and i == len(real) - 1,
                    )
                )
            pulses: pulse.Pulses = {}
            for sequence in sequences:
                with experiment.section():
                    for id in ids:
                        experiment.reserve(id)
                    # virtual Z phases apply within one sequence only
                    with experiment.section():
                        for id in ids:
                            experiment.reserve(id)
                            if sweep._channel_target(id, calib) is sweep.Target.DRIVE:
                                experiment.reset_oscillator_phase(id)
                    pulse.play(
                        experiment,
                        sequence,
                        self.channels,
                        configs,
                        swept,
                        pulses,
                        options.acquisition_type is AcquisitionType.DISCRIMINATION,
                    )
                with experiment.section():
                    for id in ids:
                        experiment.delay(id, time=options.relaxation_time * pulse.NS)

        data = self.session.run(self.session.compile(experiment))
        self._set_dc_offsets(
            {
                id: SignalCalibration(
                    voltage_offset=configs[id].offset,
                    precompensation=calib[id].precompensation,
                )
                for group in sweepers
                for sweeper in group
                if sweeper.parameter is Parameter.offset
                for id in sweeper.channels
            }
        )
        return {
            acquisition.id: results.parse(
                data.get_data(str(acquisition.id)), options, axes
            )
            for sequence in sequences
            for _, acquisition in sequence.acquisitions
        }
