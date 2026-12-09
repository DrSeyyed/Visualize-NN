"""Run frozen preflight tests in their intended provider/pre-run filesystem state.

The original test file is provenance-bound and stays unchanged. Only the
authorization guard's output-existence fixture is adapted after a real run.
CPU-specific checks run in the original CPU build, not a CUDA build pretending
to be CPU-only. This adapter never hides source/cache files or creates outputs.
"""
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import four_patch_transformer_cuda as c
import test_four_patch_transformer_cuda as frozen


def output_absent_fixture():
    original = Path.exists
    output = c.OUTPUT.absolute()

    def exists(path):
        return False if path.absolute() == output else original(path)

    return patch.object(Path, 'exists', exists)


@unittest.skipUnless(torch.version.cuda is None, 'Run CPU-specific preflight in original CPU-only interpreter')
class PostRunCPUPreflight(frozen.PatchTransformerCPU):
    def setUp(self):
        super().setUp()
        if self._testMethodName == 'test_guards_run_before_data_cuda_queries_or_writes':
            fixture = output_absent_fixture()
            fixture.start()
            self.addCleanup(fixture.stop)


class PostRunGPUPreflight(frozen.PatchTransformerCUDA):
    def setUp(self):
        super().setUp()
        if self._testMethodName == 'test_synthetic_update_cpu_snapshot_and_portable_kv_replay':
            fixture = output_absent_fixture()
            fixture.start()
            self.addCleanup(fixture.stop)


if __name__ == '__main__':
    unittest.main()
