"""Configuration kinds for Zurich Instruments channels.

Register them in a platform with ``ConfigKinds.extend([ZiConfigs])``.

The output range of a drive or probe channel is the ``power`` of its LO, in dBm: -30 to 10, in steps of
5 dB; at 10 dBm the full scale is 1 V peak. Channels sharing an LO share the range.

The input range of an acquisition channel and the output range of a DC channel
are per channel. Channels on the same physical port must hold the same ``power_range``; LabOne Q reports a
mismatch.
"""

from typing import Literal

from qibolab._core.components import AcquisitionConfig, DcConfig

__all__ = ["ZiAcquisitionConfig", "ZiConfigs", "ZiDcConfig"]


class ZiDcConfig(DcConfig):
    """DC channel config for an HDAWG output."""

    kind: Literal["zi-dc"] = "zi-dc"

    power_range: float
    """Output range in V."""


class ZiAcquisitionConfig(AcquisitionConfig):
    """Acquisition channel config for an SHFQA input."""

    kind: Literal["zi-acquisition"] = "zi-acquisition"

    power_range: float
    """Input range in dBm.

    Possible values are -50 to 10, in steps of 5 dB.
    """


ZiConfigs = ZiDcConfig | ZiAcquisitionConfig
