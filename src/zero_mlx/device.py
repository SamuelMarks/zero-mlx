"""Device, Stream, and memory management abstractions for zero_mlx, backed by Tier-0 `ml_switcheroo_types.device`."""

from __future__ import annotations

from enum import Enum
from types import TracebackType
from typing import TypeVar, Union

from ml_switcheroo_compiler.core.config import config
from ml_switcheroo_compiler.core.device import Device as SwitcherooDevice
from ml_switcheroo_compiler.core.device import DeviceType as SwitcherooDeviceType
from ml_switcheroo_types import (
    Codec,
    CodecError,
    Eq,
    Err,
    HashableWitness,
    Ok,
    Ord,
    Pretty,
    Result,
    contramap_eq,
    contramap_hash,
    contramap_ord,
    is_non_bool_int,
)
from ml_switcheroo_types.device import (
    DEVICE_EQ,
    DEVICE_HASH,
    DEVICE_ORD,
    DEVICE_PRETTY,
    DEVICE_STR_CODEC,
    Device as Tier0Device,
    DeviceType as Tier0DeviceType,
    parse_device_spec,
)

from zero_mlx._errors import DeviceResolutionFault, ZeroMlxDomainError, raise_mlx_boundary

_EqT = TypeVar("_EqT")


class DeviceType(Enum):
    """Enumeration of supported MLX compute device types (`cpu` and `gpu`)."""

    cpu = Tier0DeviceType.CPU.value
    gpu = Tier0DeviceType.GPU.value

    def to_tier0(self) -> Tier0DeviceType:
        """Project this MLX `DeviceType` onto its canonical Tier-0 `ml_switcheroo_types.DeviceType`.

        Returns:
            `Tier0DeviceType.CPU` or `Tier0DeviceType.GPU`.

        """
        return Tier0DeviceType.CPU if self is DeviceType.cpu else Tier0DeviceType.GPU

    @classmethod
    def from_tier0(cls, tier0_dt: Tier0DeviceType) -> Result[DeviceResolutionFault, DeviceType]:
        """Map a Tier-0 `DeviceType` (`CPU`, `GPU`, or `METAL`) totally into an MLX `DeviceType`.

        Args:
            tier0_dt: Canonical Tier-0 `DeviceType` member.

        Returns:
            `Ok(DeviceType)` for `CPU`, `GPU`, and `METAL`, else `Err(DeviceResolutionFault)`.

        """
        if tier0_dt is Tier0DeviceType.CPU:
            return Ok(cls.cpu)
        if tier0_dt in (Tier0DeviceType.GPU, Tier0DeviceType.METAL):
            return Ok(cls.gpu)
        return Err(
            DeviceResolutionFault(
                raw_input=tier0_dt.value,
                reason="expected 'cpu', 'gpu', or 'metal'",
            )
        )

    def __str__(self) -> str:
        """Return the device type name as a string.

        Returns:
            Device type name (`cpu` or `gpu`).

        """
        return self.name

    def __repr__(self) -> str:
        """Return the official representation of the device type.

        Returns:
            String representation (`DeviceType.cpu` or `DeviceType.gpu`).

        """
        return f"DeviceType.{self.name}"

    def __eq__(self, other: _EqT) -> bool:
        """Compare equality against another `DeviceType` or `Device`.

        Args:
            other: Another `DeviceType` or `Device` instance.

        Returns:
            True if the device types match.

        """
        if isinstance(other, DeviceType):
            return self.name == other.name
        if isinstance(other, Device):
            return self.name == other.type.name
        return False

    def __hash__(self) -> int:
        """Compute hash for the `DeviceType`.

        Returns:
            Hash of the device type name.

        """
        return hash(self.name)


cpu: DeviceType = DeviceType.cpu
gpu: DeviceType = DeviceType.gpu

DeviceSpecInput = Union[DeviceType, "Device", Tier0Device, Tier0DeviceType, str, int]


def parse_device_spec_result(
    type_spec: DeviceSpecInput,
    index: int = 0,
) -> Result[DeviceResolutionFault, tuple[DeviceType, int]]:
    """Parse a device specification totally via Tier-0 `parse_device_spec` into `Result[..., tuple[DeviceType, int]]`.

    Args:
        type_spec: Device type (`DeviceType`, `Device`, `Tier0Device`, `Tier0DeviceType`, string, or invalid int).
        index: Numeric device index when `type_spec` does not carry an explicit ordinal.

    Returns:
        `Ok((DeviceType, index))` on valid device specification, else `Err(DeviceResolutionFault)`.

    """
    if not is_non_bool_int(index) or index < 0:
        return Err(
            DeviceResolutionFault(
                raw_input=str(index),
                reason="device index must be a non-negative integer",
            )
        )
    if isinstance(type_spec, Device):
        return Ok((type_spec.type, type_spec.index))
    if isinstance(type_spec, DeviceType):
        return Ok((type_spec, int(index)))
    if isinstance(type_spec, Tier0Device):
        dt_res = DeviceType.from_tier0(type_spec.device_type)
        if isinstance(dt_res, Err):
            return dt_res
        return Ok((dt_res.value, type_spec.index))
    if isinstance(type_spec, Tier0DeviceType):
        dt_res = DeviceType.from_tier0(type_spec)
        if isinstance(dt_res, Err):
            return dt_res
        return Ok((dt_res.value, int(index)))
    if isinstance(type_spec, str):
        parsed = parse_device_spec(type_spec)
        if isinstance(parsed, Err):
            return Err(DeviceResolutionFault(raw_input=type_spec, reason=parsed.error.reason))
        dt_res = DeviceType.from_tier0(parsed.value.device_type)
        if isinstance(dt_res, Err):
            return Err(DeviceResolutionFault(raw_input=type_spec, reason=dt_res.error.reason))
        eff_idx = parsed.value.index if ":" in type_spec and index == 0 else int(index)
        return Ok((dt_res.value, eff_idx))
    return Err(DeviceResolutionFault(raw_input=str(type_spec), reason="unsupported device type"))


class Device:
    """Representation of a specific compute device and index backed by Tier-0 `ml_switcheroo_types.Device`."""

    def __init__(
        self,
        type: DeviceSpecInput = DeviceType.cpu,
        index: int = 0,
    ) -> None:
        """Initialize a `Device` instance backed by Tier-0 `Device`.

        Args:
            type: Device type (`DeviceType.cpu`, `DeviceType.gpu`, `Device`, `Tier0Device`, or string).
            index: Numeric device index. Defaults to 0.

        Raises:
            ValueError: If `type` or `index` cannot be converted to a valid MLX `Device`.

        """
        resolved_type, resolved_idx = raise_mlx_boundary(parse_device_spec_result(type, index))
        self._tier0: Tier0Device = Tier0Device(
            device_type=resolved_type.to_tier0(),
            index=resolved_idx,
        )

    def to_tier0(self) -> Tier0Device:
        """Return the underlying Tier-0 `ml_switcheroo_types.Device` descriptor.

        Returns:
            Canonical frozen Tier-0 `Device` instance.

        """
        return self._tier0

    @classmethod
    def from_tier0(cls, tier0_dev: Tier0Device) -> Result[DeviceResolutionFault, Device]:
        """Project a Tier-0 `ml_switcheroo_types.Device` totally into a `zero_mlx.Device`.

        Args:
            tier0_dev: Canonical Tier-0 `Device` descriptor.

        Returns:
            `Ok(Device)` for `cpu`/`gpu`/`metal` devices, else `Err(DeviceResolutionFault)`.

        """
        parsed = parse_device_spec_result(tier0_dev)
        if isinstance(parsed, Err):
            return parsed
        dev_type, dev_idx = parsed.value
        return Ok(cls(dev_type, dev_idx))

    @property
    def type(self) -> DeviceType:
        """Return the `DeviceType` of this device.

        Returns:
            `DeviceType` (`DeviceType.cpu` or `DeviceType.gpu`).

        """
        return DeviceType.cpu if self._tier0.device_type is Tier0DeviceType.CPU else DeviceType.gpu

    @type.setter
    def type(self, value: DeviceType) -> None:
        """Set the `DeviceType` of this device.

        Args:
            value: New `DeviceType` value.

        """
        self._tier0 = Tier0Device(device_type=value.to_tier0(), index=self._tier0.index)

    @property
    def index(self) -> int:
        """Return the non-negative device ordinal index.

        Returns:
            Zero-based device ordinal integer.

        """
        return self._tier0.index

    @index.setter
    def index(self, value: int) -> None:
        """Set the non-negative device ordinal index.

        Args:
            value: New zero-based device ordinal integer.

        """
        self._tier0 = Tier0Device(device_type=self._tier0.device_type, index=value)

    def __eq__(self, other: _EqT) -> bool:
        """Compare equality against another `Device` or `DeviceType` via Tier-0 `DEVICE_EQ`.

        Args:
            other: Other device or device type to compare with.

        Returns:
            True if both represent the same device type and index.

        """
        if isinstance(other, DeviceType):
            return self.type == other
        if isinstance(other, Device):
            return DEVICE_EQ.eq(self._tier0, other._tier0)
        return False

    def __hash__(self) -> int:
        """Compute hash value for the device via Tier-0 `DEVICE_HASH`.

        Returns:
            Integer hash computed by Tier-0 `DEVICE_HASH`.

        """
        return DEVICE_HASH.hash_value(self._tier0)

    def __str__(self) -> str:
        """Return the human-readable string representation of the device.

        Returns:
            String formatted as `Device(cpu, 0)` or `Device(gpu, 0)`.

        """
        return f"Device({self.type.name}, {self.index})"

    def __repr__(self) -> str:
        """Return the official string representation of the device.

        Returns:
            String formatted as `Device(cpu, 0)` or `Device(gpu, 0)`.

        """
        return str(self)


def _encode_mlx_device_str(dev: Device) -> str:
    """Encode a `zero_mlx.Device` into canonical `'<type>:<index>'` wire format via Tier-0 `DEVICE_STR_CODEC`.

    Args:
        dev: Frontend `zero_mlx.Device` instance.

    Returns:
        Canonical `'<type>:<index>'` string.

    """
    return DEVICE_STR_CODEC.encode(dev.to_tier0())


def _decode_mlx_device_str(wire: str) -> Result[CodecError, Device]:
    """Decode a wire device specification string into `zero_mlx.Device` via Tier-0 `DEVICE_STR_CODEC`.

    Args:
        wire: Wire device specification string (e.g. `'cpu:0'`, `'gpu:1'`, `'metal:0'`).

    Returns:
        `Ok(Device)` on valid MLX device string, else `Err(CodecError)`.

    """
    decoded = DEVICE_STR_CODEC.decode(wire)
    if isinstance(decoded, Err):
        return decoded
    projected = Device.from_tier0(decoded.value)
    if isinstance(projected, Ok):
        return Ok(projected.value)
    return Err(
        CodecError(
            path=("device",),
            expected="MLX cpu, gpu, or metal Device string",
            actual_description=wire,
            message=projected.error.reason,
        )
    )


MLX_TIER0_DEVICE_EQ: Eq[Device] = contramap_eq(DEVICE_EQ, Device.to_tier0)
MLX_TIER0_DEVICE_ORD: Ord[Device] = contramap_ord(DEVICE_ORD, Device.to_tier0)
MLX_TIER0_DEVICE_HASH: HashableWitness[Device] = contramap_hash(DEVICE_HASH, Device.to_tier0)
MLX_TIER0_DEVICE_PRETTY: Pretty[Device] = Pretty(
    render=lambda dev: DEVICE_PRETTY.render(dev.to_tier0())
)
MLX_TIER0_DEVICE_STR_CODEC: Codec[str, Device] = Codec(
    encode=_encode_mlx_device_str,
    decode=_decode_mlx_device_str,
)


class Stream:
    """A stream for running operations on a given device."""

    index: int = 0

    def __init__(self, device: Device | DeviceType = cpu, index: int = 0) -> None:
        """Initialize a `Stream` bound to a specific device.

        Args:
            device: Target `Device` or `DeviceType`.
            index: Stream identifier index.

        """
        self._device: Device = device if isinstance(device, Device) else Device(device, 0)
        self.index: int = index
        self.old_device: Device = self._device

    @property
    def device(self) -> Device:
        """Return the `Device` associated with this stream.

        Returns:
            Associated `Device` instance.

        """
        return self._device

    @device.setter
    def device(self, value: Device) -> None:
        """Set the `Device` associated with this stream.

        Args:
            value: Target `Device` instance.

        """
        self._device = value

    def __enter__(self) -> Stream:
        """Enter the stream context and set its device as default.

        Returns:
            The active `Stream` instance.

        """
        self.old_device = default_device()
        set_default_device(self.device)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the stream context and restore the previous default device.

        Args:
            exc_type: Exception class if raised within the context.
            exc_val: Exception instance if raised within the context.
            exc_tb: Exception traceback if raised within the context.

        """
        _ = (exc_type, exc_val, exc_tb)
        set_default_device(self.old_device)

    def __eq__(self, other: _EqT) -> bool:
        """Compare two streams for equality.

        Args:
            other: Another `Stream` or `Device` to compare with.

        Returns:
            True if both streams belong to the same device and index.

        """
        if isinstance(other, Stream):
            return self.device == other.device and self.index == other.index
        return False

    def __repr__(self) -> str:
        """Return string representation of the stream.

        Returns:
            Formatted stream string.

        """
        return f"Stream({self.device}, {self.index})"


class StreamContext(Stream):
    """A context manager for setting the current device and stream."""


class ThreadLocalStream(Stream):
    """A thread-local stream wrapper for running operations on a given device."""


StreamOrDeviceInput = Union[Stream, Device, DeviceType, str, None]

_default_device: Device = Device(DeviceType.gpu, 0)
_default_streams: dict[DeviceType, Stream] = {
    DeviceType.cpu: Stream(Device(DeviceType.cpu, 0), 0),
    DeviceType.gpu: Stream(Device(DeviceType.gpu, 0), 0),
}
_stream_counter: int = 1
_memory_limit: int = 8 * 1024 * 1024 * 1024
_cache_limit: int = 4 * 1024 * 1024 * 1024
_wired_limit: int = 0
_active_memory: int = 0
_peak_memory: int = 0
_cache_memory: int = 0


def default_device() -> Device:
    """Return the current default device.

    Returns:
        Current default `Device`.

    """
    return _default_device


def set_default_device(device: Device | DeviceType | str) -> None:
    """Set the global default device.

    Args:
        device: Target `Device`, `DeviceType`, or device name string.

    """
    global _default_device
    dev: Device = device if isinstance(device, Device) else Device(device)
    _default_device = dev
    config.default_device = SwitcherooDevice(SwitcherooDeviceType(dev.type.name.lower()), dev.index)


def default_stream(device: Device | DeviceType | str | None = None) -> Stream:
    """Return the default stream for the given device (or current default device).

    Args:
        device: Optional device or device type to query.

    Returns:
        The default `Stream` for that device.

    """
    dev: Device = (
        _default_device
        if device is None
        else (device if isinstance(device, Device) else Device(device))
    )
    return _default_streams.get(dev.type, Stream(dev, 0))


def set_default_stream(stream: Stream) -> None:
    """Set the default stream for the stream's device.

    Args:
        stream: The `Stream` to register as default.

    """
    _default_streams[stream.device.type] = stream


def new_stream(device: Device | DeviceType | str | None = None) -> Stream:
    """Create a new stream on the given device (or current default device).

    Args:
        device: Target device or device type.

    Returns:
        Newly created `Stream`.

    """
    global _stream_counter
    dev: Device = (
        _default_device
        if device is None
        else (device if isinstance(device, Device) else Device(device))
    )
    s = Stream(dev, _stream_counter)
    _stream_counter += 1
    return s


def new_thread_local_stream(
    d: Device | DeviceType | str | None = None,
) -> ThreadLocalStream:
    """Create a new thread-local stream on the given device.

    Args:
        d: Target device or device type.

    Returns:
        Newly created `ThreadLocalStream`.

    """
    global _stream_counter
    dev: Device = _default_device if d is None else (d if isinstance(d, Device) else Device(d))
    s = ThreadLocalStream(dev, _stream_counter)
    _stream_counter += 1
    return s


def new_thread_unsafe_stream(
    d: Device | DeviceType | str | None = None,
) -> Stream:
    """Create a new thread-unsafe stream on the given device.

    Args:
        d: Target device or device type.

    Returns:
        Newly created `Stream`.

    """
    return new_stream(d)


def stream(s: Stream | Device | DeviceType | str) -> StreamContext:
    """Create a `StreamContext` for a given stream or device.

    Args:
        s: Target `Stream`, `Device`, or `DeviceType`.

    Returns:
        Context manager activating the specified stream/device.

    """
    if isinstance(s, Stream):
        return StreamContext(s.device, s.index)
    dev = s if isinstance(s, Device) else Device(s)
    return StreamContext(dev, 0)


def synchronize(stream: Stream | Device | DeviceType | None = None) -> None:
    """Synchronize the given stream (or the default stream if None).

    Args:
        stream: Optional `Stream` or `Device` to synchronize.

    """
    _ = stream


def clear_streams() -> None:
    """Clear all non-default cached streams."""
    global _stream_counter
    _stream_counter = 1


def is_available(device: Device | DeviceType | str = gpu) -> bool:
    """Check whether a given device type is available.

    Args:
        device: Device or device type to query.

    Returns:
        True if the device is available.

    """
    _ = device
    return True


def device_count(device_type: Device | DeviceType | str | None = None) -> int:
    """Return the number of available devices of the specified type.

    Args:
        device_type: Optional device type to query.

    Returns:
        Number of available devices (1).

    """
    _ = device_type
    return 1


def device_info(
    d: Device | DeviceType | str | None = None,
) -> dict[str, str | int]:
    """Return hardware metadata dictionary for the specified device.

    Args:
        d: Device or device type to query. Defaults to the default device.

    Returns:
        Dictionary containing `architecture`, `memory_size`, and `device_name`.

    """
    dev = _default_device if d is None else (d if isinstance(d, Device) else Device(d))
    return {
        "architecture": "zero_mlx_virtual",
        "memory_size": _memory_limit,
        "device_name": f"zero_mlx_{dev.type.name}",
    }


def get_active_memory() -> int:
    """Return the actively allocated memory in bytes.

    Returns:
        Active memory in bytes.

    """
    return _active_memory


def get_peak_memory() -> int:
    """Return the peak allocated memory in bytes.

    Returns:
        Peak memory in bytes.

    """
    return _peak_memory


def reset_peak_memory() -> None:
    """Reset the peak memory counter to zero."""
    global _peak_memory
    _peak_memory = 0


def get_cache_memory() -> int:
    """Return the currently cached memory in bytes.

    Returns:
        Cache memory in bytes.

    """
    return _cache_memory


def clear_cache() -> None:
    """Clear the memory cache."""
    global _cache_memory
    _cache_memory = 0


def set_memory_limit(limit: int) -> int:
    """Set the memory limit in bytes and return the previous limit.

    Args:
        limit: New memory limit in bytes.

    Returns:
        Previous memory limit in bytes.

    """
    global _memory_limit
    prev: int = _memory_limit
    _memory_limit = limit
    return prev


def get_memory_limit() -> int:
    """Return the current memory limit in bytes.

    Returns:
        Current memory limit in bytes.

    """
    return _memory_limit


def set_cache_limit(limit: int) -> int:
    """Set the free cache limit in bytes and return the previous limit.

    Args:
        limit: New cache limit in bytes.

    Returns:
        Previous cache limit in bytes.

    """
    global _cache_limit
    prev: int = _cache_limit
    _cache_limit = limit
    return prev


def set_wired_limit(limit: int) -> int:
    """Set the wired memory limit in bytes and return the previous limit.

    Args:
        limit: New wired limit in bytes.

    Returns:
        Previous wired limit in bytes.

    """
    global _wired_limit
    prev: int = _wired_limit
    _wired_limit = limit
    return prev


__all__ = [
    "DEVICE_EQ",
    "DEVICE_HASH",
    "DEVICE_ORD",
    "DEVICE_PRETTY",
    "DEVICE_STR_CODEC",
    "Device",
    "DeviceSpecInput",
    "DeviceType",
    "MLX_TIER0_DEVICE_EQ",
    "MLX_TIER0_DEVICE_HASH",
    "MLX_TIER0_DEVICE_ORD",
    "MLX_TIER0_DEVICE_PRETTY",
    "MLX_TIER0_DEVICE_STR_CODEC",
    "Stream",
    "StreamContext",
    "StreamOrDeviceInput",
    "ThreadLocalStream",
    "Tier0Device",
    "Tier0DeviceType",
    "clear_cache",
    "clear_streams",
    "cpu",
    "default_device",
    "default_stream",
    "device_count",
    "device_info",
    "get_active_memory",
    "get_cache_memory",
    "get_memory_limit",
    "get_peak_memory",
    "gpu",
    "is_available",
    "new_stream",
    "new_thread_local_stream",
    "new_thread_unsafe_stream",
    "parse_device_spec",
    "parse_device_spec_result",
    "reset_peak_memory",
    "set_cache_limit",
    "set_default_device",
    "set_default_stream",
    "set_memory_limit",
    "set_wired_limit",
    "stream",
    "synchronize",
]
