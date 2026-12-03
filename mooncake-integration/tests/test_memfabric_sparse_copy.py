"""CPU-only contract tests for the optional MemFabric sparse-copy adapter."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from mooncake.memfabric_sparse_copy import MemFabricSparseCopy


class FakeTensor:
    def __init__(self, address, size, *, device="cpu", dtype="uint8"):
        self.address = address
        self.size = size
        self.device = SimpleNamespace(type=device, index=0 if device == "npu" else None)
        self.dtype = dtype
        self.ndim = 1

    def __getitem__(self, span):
        return FakeTensor(self.address + span.start, span.stop - span.start)

    def data_ptr(self):
        return self.address

    def is_contiguous(self):
        return True

    def numel(self):
        return self.size


class FakeOffload:
    def __init__(self, calls):
        self.calls = calls

    def initialize(self, config):
        self.calls.append(("initialize", config.device_id))
        return 0

    def empty(self, shape, *, dtype, pin_memory):
        self.calls.append(("empty", shape[0], dtype, pin_memory))
        return FakeTensor(0x1001, shape[0])

    def get_dva(self, address):
        self.calls.append(("get_dva", address))
        return address + 0x100000000

    def sparse_copy(self, sources, destinations, lengths, count, device):
        self.calls.append(
            ("sparse_copy", sources, destinations, lengths, count, device)
        )
        return 0

    def uninitialize(self):
        self.calls.append(("uninitialize",))


class FakeEngine:
    def __init__(self, calls):
        self.calls = calls
        self.fail_unregister = False

    def register_local_memory_ex(self, address, size, options):
        self.calls.append(("register", address, size, options.type, options.perm))

    def unregister_local_memory(self, address, size):
        self.calls.append(("unregister", address, size))
        if self.fail_unregister:
            raise RuntimeError("unregister failed")


class FakeMemoryOptions:
    pass


class FakeTorch:
    uint8 = "uint8"
    int64 = "int64"
    int32 = "int32"

    def __init__(self, calls):
        self.npu = SimpleNamespace(
            synchronize=lambda device: calls.append(("sync", device))
        )

    @staticmethod
    def device(kind, index):
        return (kind, index)


class MemFabricSparseCopyTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.offload = FakeOffload(self.calls)
        self.engine = FakeEngine(self.calls)
        self.torch = FakeTorch(self.calls)
        self.tent = SimpleNamespace(
            MemoryOptions=FakeMemoryOptions,
            TransportType=SimpleNamespace(MEMFABRIC="memfabric"),
            Permission=SimpleNamespace(GlobalReadWrite="global_rw"),
        )

    def session(self):
        return MemFabricSparseCopy(
            SimpleNamespace(device_id=0),
            self.engine,
            _offload=self.offload,
            _tent=self.tent,
            _torch=self.torch,
        )

    def test_independent_region_registers_memfabric_and_drains_before_release(self):
        session = self.session()
        region = session.allocate_host_region(4096)
        self.assertEqual(region.cpu_address, 0x200000)
        self.assertEqual(region.device_address, 0x100200000)
        self.assertEqual(region.mapped_address(128, 64), 0x100200080)
        self.assertEqual(region.registered_size, 2 * 1024 * 1024)
        self.assertEqual(
            next(call for call in self.calls if call[0] == "register"),
            ("register", 0x200000, 2 * 1024 * 1024, "memfabric", "global_rw"),
        )
        sources = FakeTensor(1, 2, device="npu", dtype="int64")
        destinations = FakeTensor(2, 2, device="npu", dtype="int64")
        lengths = FakeTensor(3, 2, device="npu", dtype="int32")
        count = FakeTensor(4, 1, device="npu", dtype="int32")
        session.sparse_copy(sources, destinations, lengths, count)
        session.close()
        names = [call[0] for call in self.calls]
        self.assertLess(names.index("sparse_copy"), names.index("sync"))
        self.assertLess(names.index("sync"), names.index("unregister"))
        self.assertLess(names.index("unregister"), names.index("uninitialize"))
        with self.assertRaises(ValueError):
            region.mapped_address(0, 1)

    def test_rejects_invalid_device_descriptors_before_submission(self):
        session = self.session()
        source = FakeTensor(1, 2, device="cpu", dtype="int64")
        destination = FakeTensor(2, 2, device="npu", dtype="int64")
        lengths = FakeTensor(3, 2, device="npu", dtype="int32")
        count = FakeTensor(4, 1, device="npu", dtype="int32")
        with self.assertRaises(ValueError):
            session.sparse_copy(source, destination, lengths, count)
        self.assertNotIn("sparse_copy", [call[0] for call in self.calls])
        session.close()

    def test_failed_unregister_retains_allocation_for_retry(self):
        session = self.session()
        region = session.allocate_host_region(128)
        self.engine.fail_unregister = True
        with self.assertRaisesRegex(RuntimeError, "unregister failed"):
            session.close()
        self.assertIsNotNone(region.tensor)
        self.assertNotIn("uninitialize", [call[0] for call in self.calls])
        self.engine.fail_unregister = False
        session.close()
        self.assertIn("uninitialize", [call[0] for call in self.calls])

    def test_legacy_offload_rejects_a_second_live_session(self):
        session = self.session()
        with self.assertRaisesRegex(RuntimeError, "one Offload session"):
            self.session()
        session.close()
        replacement = self.session()
        replacement.close()

    def test_multi_rank_mapping_is_rejected_before_initialization(self):
        with self.assertRaisesRegex(NotImplementedError, "Multi-rank"):
            MemFabricSparseCopy(
                SimpleNamespace(device_id=0, world_size=2),
                self.engine,
                _offload=self.offload,
                _tent=self.tent,
                _torch=self.torch,
            )
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
