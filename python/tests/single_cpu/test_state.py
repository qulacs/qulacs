from typing import Generator

import numpy as np
import pytest

from qulacs import QuantumState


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

    def test_sampling_counts_comp_basis(self, init_state) -> None:
        nshot = 1000000
        pos = 0b0101
        self.state.set_computational_basis(pos)
        counts = self.state.sampling_counts(nshot)
        assert len(counts) == self.dim, "check counts length"
        assert sum(counts) == nshot, "check total counts"
        assert counts[pos] == nshot, "check all shots on comp basis"
        for i in range(self.dim):
            if i != pos:
                assert counts[i] == 0, f"check zero count for state {i}"

    def test_sampling_counts_superposition(self, init_state) -> None:
        nshot = 100000
        # Haar random state: all basis states should have nonzero probability
        self.state.set_Haar_random_state()
        counts = self.state.sampling_counts(nshot)
        assert len(counts) == self.dim, "check counts length"
        assert sum(counts) == nshot, "check total counts"
        for i in range(self.dim):
            assert counts[i] >= 0, f"check nonnegative count for state {i}"

    def test_sampling_counts_large_shots(self, init_state) -> None:
        nshot = 10**12  # 10^12 shots
        self.state.set_zero_state()
        counts = self.state.sampling_counts(nshot)
        assert len(counts) == self.dim, "check counts length"
        assert sum(counts) == nshot, "check total counts"
        assert counts[0] == nshot, "check all shots on |0>"
        for i in range(1, self.dim):
            assert counts[i] == 0, f"check zero count for state {i}"

    def test_sampling_counts_reproducible(self, init_state) -> None:
        nshot = 10000
        seed = 42
        state1 = QuantumState(self.n)
        state2 = QuantumState(self.n)
        state1.set_Haar_random_state()
        state2.load(state1)
        counts1 = state1.sampling_counts(nshot, seed)
        counts2 = state2.sampling_counts(nshot, seed)
        assert counts1 == counts2, "check reproducibility with same seed"
