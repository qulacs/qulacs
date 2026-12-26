from typing import Generator

import numpy as np
import pytest

import qulacs
from qulacs import QuantumState
from qulacs.gate import H


class TestQuantumState:
    @pytest.fixture
    def init_state(self) -> Generator[None, None, None]:
        self.n = 4
        self.dim = 2**self.n
        self.state = QuantumState(self.n)

        yield
        del self.state

    def test_state_dim(self, init_state) -> None:
        vector = self.state.get_vector()
        assert len(vector) == self.dim, "check vector size"

    def test_zero_state(self, init_state) -> None:
        self.state.set_zero_state()
        vector = self.state.get_vector()
        vector_ans = np.zeros(self.dim)
        vector_ans[0] = 1.0
        assert ((vector - vector_ans) < 1e-10).all(), "check set_zero_state"

    def test_comp_basis(self, init_state) -> None:
        pos = 0b0101
        self.state.set_computational_basis(pos)
        vector = self.state.get_vector()
        vector_ans = np.zeros(self.dim)
        vector_ans[pos] = 1.0
        assert ((vector - vector_ans) < 1e-10).all(), "check set_computational_basis"


class TestQuantumStateGpu:
    def test_device_pointer(self) -> None:
        if not hasattr(qulacs, "QuantumStateGpu"):
            pytest.skip("qulacs is built without GPU support")
        cupy = pytest.importorskip("cupy")
        if not cupy.is_available():
            pytest.skip("no GPU is available")

        n = 10
        dim = 2**n
        state = qulacs.QuantumStateGpu(n)
        state.set_Haar_random_state(0)

        # passing state as the owner keeps it alive as long as the array
        memory = cupy.cuda.UnownedMemory(state.get_device_pointer(), 16 * dim, state)
        array = cupy.ndarray(dim, cupy.complex128, cupy.cuda.MemoryPointer(memory, 0))
        assert (array.get() == state.get_vector()).all(), "check values"

        before = state.get_vector()
        H(0).update_quantum_state(state)
        assert (array.get() == state.get_vector()).all(), "check after a gate"
        assert (array.get() != before).any(), "check the gate changed the state"

        array[:] = 0
        array[5] = 1
        cupy.cuda.get_current_stream().synchronize()
        vector_ans = np.zeros(dim)
        vector_ans[5] = 1.0
        assert (state.get_vector() == vector_ans).all(), "check writing"
