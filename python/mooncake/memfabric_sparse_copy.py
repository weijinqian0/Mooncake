"""Local MemFabric sparse copy with an independent, TRANS-visible Host region.

This adapter uses Acc Offload for the Host mapping and device-side copy. TENT
MemFabric TRANS is used only to publish the same Host region to remote peers;
TENT's GVA transport mode is not involved. The caller must wait for any remote
WRITE to finish before submitting a sparse copy from that region.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from threading import Lock
from typing import Any

_REGISTRATION_ALIGNMENT = 2 * 1024 * 1024
_LEGACY_OFFLOAD_LOCK = Lock()


@dataclass
class MemFabricHostRegion:
    """A logical Host span backed by one Acc Offload allocation."""

    tensor: Any
    cpu_address: int
    device_address: int
    size: int
    registered_size: int
    _owner: Any = field(repr=False)
    _registered: bool = field(default=False, repr=False)
    _closed: bool = field(default=False, repr=False)

    def mapped_address(self, offset: int, length: int) -> int:
        """Return the NPU-visible address of a checked logical subrange."""
        if self._closed or offset < 0 or length < 0 or offset > self.size:
            raise ValueError("Host region is closed or offset is out of bounds")
        if length > self.size - offset:
            raise ValueError("Host region subrange exceeds its logical size")
        return self.device_address + offset


class MemFabricSparseCopy:
    """Own an Acc Offload arena and optionally register its Host spans in TENT.

    ``config`` is a configured, single-rank
    ``memfabric_hybrid.offload.OffloadConfig``. Shared multi-rank mapping is a
    separate integration step and is rejected here.
    If ``transfer_engine`` is supplied, it must be a native ``tent.TransferEngine``
    with the ordinary, non-GVA MemFabric transport installed. Registration is
    strict: it selects ``tent.TransportType.MEMFABRIC`` explicitly.

    ``sparse_copy`` enqueues device work. The caller owns the dependency from
    the remote WRITE to this call and from this call to consumers. All remote
    WRITEs must finish before ``close``. That method synchronizes the whole NPU
    before releasing any mapping.
    """

    def __init__(
        self,
        config: Any,
        transfer_engine: Any = None,
        *,
        _offload: Any = None,
        _tent: Any = None,
        _torch: Any = None,
    ) -> None:
        if int(getattr(config, "world_size", 1)) != 1:
            raise NotImplementedError(
                "Multi-rank Acc Offload Host mapping is not implemented"
            )
        self._device_id = int(config.device_id)
        self._offload = _offload or import_module("memfabric_hybrid").offload
        self._legacy = not hasattr(self._offload, "Offload")
        if self._legacy and not _LEGACY_OFFLOAD_LOCK.acquire(blocking=False):
            raise RuntimeError(
                "This MemFabric SDK supports one Offload session per process"
            )
        try:
            self._arena = self._offload if self._legacy else self._offload.Offload()
            status = self._arena.initialize(config)
            if status not in (None, 0):
                raise RuntimeError(
                    f"MemFabric Acc Offload initialization failed: {status}"
                )
        except BaseException:
            if self._legacy:
                _LEGACY_OFFLOAD_LOCK.release()
            raise
        self._tent = _tent
        self._torch = _torch
        self._transfer_engine = transfer_engine
        self._regions: list[MemFabricHostRegion] = []
        self._copy_submitted = False
        self._closed = False

    def _torch_module(self) -> Any:
        if self._torch is None:
            self._torch = import_module("torch")
        return self._torch

    def allocate_host_region(self, size: int) -> MemFabricHostRegion:
        """Allocate a 2 MiB-aligned region and optionally publish it via TRANS.

        TRANS rounds native registrations to 2 MiB boundaries. The padded
        allocation keeps the widened range wholly within this region's owner.
        ``config.reserve_size`` must have room for the alignment padding.
        """
        if self._closed:
            raise RuntimeError("MemFabric sparse-copy session is closed")
        if size <= 0:
            raise ValueError("Host region size must be positive")
        torch = self._torch_module()
        registered_size = (
            (size + _REGISTRATION_ALIGNMENT - 1)
            // _REGISTRATION_ALIGNMENT
            * _REGISTRATION_ALIGNMENT
        )
        owner = self._arena.empty(
            [registered_size + _REGISTRATION_ALIGNMENT - 1],
            dtype=torch.uint8,
            pin_memory=True,
        )
        if owner.device.type != "cpu" or not owner.is_contiguous():
            raise RuntimeError("Acc Offload did not return contiguous Host memory")
        base = int(owner.data_ptr())
        offset = (-base) % _REGISTRATION_ALIGNMENT
        tensor = owner[offset : offset + registered_size]
        cpu_address = int(tensor.data_ptr())
        base_device_address = int(self._arena.get_dva(base) or 0)
        if not base_device_address:
            raise RuntimeError("Acc Offload did not map the Host region to the NPU")
        # Acc Offload maps this contiguous allocation as one device span.
        device_address = base_device_address + offset
        region = MemFabricHostRegion(
            tensor, cpu_address, device_address, size, registered_size, owner
        )
        if self._transfer_engine is not None:
            tent = self._tent or import_module("tent")
            options = tent.MemoryOptions()
            options.type = tent.TransportType.MEMFABRIC
            options.perm = tent.Permission.GlobalReadWrite
            options.location = "cpu"
            self._transfer_engine.register_local_memory_ex(
                cpu_address, registered_size, options
            )
            region._registered = True
        self._regions.append(region)
        return region

    def sparse_copy(
        self,
        source_addresses: Any,
        destination_addresses: Any,
        lengths: Any,
        count: Any,
    ) -> None:
        """Submit local sparse copy from NPU-resident descriptor tensors.

        Source addresses for Host pages must use ``region.mapped_address``;
        CPU addresses are not device-accessible sparse-copy inputs. The caller
        must keep every referenced allocation live and ensure the device-side
        count never exceeds the descriptor capacities; checking that count on
        the CPU would add a synchronization to the decode path.
        """
        if self._closed:
            raise RuntimeError("MemFabric sparse-copy session is closed")
        torch = self._torch_module()
        for name, value, dtype in (
            ("source_addresses", source_addresses, torch.int64),
            ("destination_addresses", destination_addresses, torch.int64),
            ("lengths", lengths, torch.int32),
            ("count", count, torch.int32),
        ):
            if (
                value.device.type != "npu"
                or value.device.index not in (None, self._device_id)
                or value.dtype != dtype
                or not value.is_contiguous()
                or value.ndim != 1
            ):
                raise ValueError(f"{name} must be a contiguous 1-D NPU {dtype} tensor")
        if (
            source_addresses.numel() != destination_addresses.numel()
            or source_addresses.numel() != lengths.numel()
            or count.numel() != 1
        ):
            raise ValueError("Sparse-copy descriptor lengths do not match")
        copy = getattr(self._arena, "sparse_copy", None) or self._offload.sparse_copy
        self._copy_submitted = True
        status = copy(
            source_addresses,
            destination_addresses,
            lengths,
            count,
            torch.device("npu", self._device_id),
        )
        if status not in (None, 0):
            raise RuntimeError(f"MemFabric sparse copy failed: {status}")

    def close(self) -> None:
        """Drain local device work, unregister Host spans, and end Offload."""
        if self._closed:
            return
        if self._copy_submitted:
            self._torch_module().npu.synchronize(self._device_id)
            self._copy_submitted = False
        for region in reversed(self._regions):
            if region._registered:
                self._transfer_engine.unregister_local_memory(
                    region.cpu_address, region.registered_size
                )
                region._registered = False
        self._arena.uninitialize()
        if self._legacy:
            _LEGACY_OFFLOAD_LOCK.release()
        for region in self._regions:
            region._closed = True
            region.tensor = None
            region._owner = None
        self._regions.clear()
        self._closed = True

    def __enter__(self) -> MemFabricSparseCopy:  # noqa: PYI034 - Python 3.10
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
