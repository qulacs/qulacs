import numpy as np

from qulacs import GeneralQuantumOperator, Observable, PauliOperator


class TestObservable:
    def test_add_general_quantum_operators_with_repeated_terms(self) -> None:
        a = GeneralQuantumOperator(1)
        a.add_operator(1, "Z 0")
        a.add_operator(2, "Z 0")
        b = GeneralQuantumOperator(1)
        b.add_operator(2, "X 0")
        b.add_operator(3, "X 0")
        b.add_operator(4, "Z 0")
        a_matrix = a.get_matrix().toarray()
        b_matrix = b.get_matrix().toarray()
        expected = np.array([[7, 5], [5, -7]], dtype=np.complex128)

        np.testing.assert_allclose((a + b).get_matrix().toarray(), expected)
        np.testing.assert_allclose((b + a).get_matrix().toarray(), expected)
        np.testing.assert_allclose(a.get_matrix().toarray(), a_matrix)
        np.testing.assert_allclose(b.get_matrix().toarray(), b_matrix)

        pauli = PauliOperator("Z 0", 4)
        pauli_expected = np.array([[7, 0], [0, -7]], dtype=np.complex128)
        np.testing.assert_allclose((a + pauli).get_matrix().toarray(), pauli_expected)
        pauli_sum = a.copy()
        pauli_sum += pauli
        np.testing.assert_allclose(pauli_sum.get_matrix().toarray(), pauli_expected)

        np.testing.assert_allclose((a + a).get_matrix().toarray(), 2 * a_matrix)
        self_sum = a.copy()
        self_sum += self_sum
        np.testing.assert_allclose(self_sum.get_matrix().toarray(), 2 * a_matrix)

        reverse_sum = b.copy()
        reverse_sum += a
        np.testing.assert_allclose(reverse_sum.get_matrix().toarray(), expected)
        a += b
        np.testing.assert_allclose(a.get_matrix().toarray(), expected)
        np.testing.assert_allclose(b.get_matrix().toarray(), b_matrix)

    def test_subtract_general_quantum_operators_with_repeated_terms(self) -> None:
        a = GeneralQuantumOperator(1)
        a.add_operator(1, "Z 0")
        a.add_operator(2, "Z 0")
        b = GeneralQuantumOperator(1)
        b.add_operator(2, "X 0")
        b.add_operator(3, "X 0")
        b.add_operator(4, "Z 0")
        a_matrix = a.get_matrix().toarray()
        b_matrix = b.get_matrix().toarray()
        expected = np.array([[-1, -5], [-5, 1]], dtype=np.complex128)

        np.testing.assert_allclose((a - b).get_matrix().toarray(), expected)
        np.testing.assert_allclose((b - a).get_matrix().toarray(), -expected)
        np.testing.assert_allclose(
            (a - b).get_matrix().toarray(), (a + b * -1).get_matrix().toarray()
        )
        np.testing.assert_allclose(a.get_matrix().toarray(), a_matrix)
        np.testing.assert_allclose(b.get_matrix().toarray(), b_matrix)

        pauli = PauliOperator("Z 0", 4)
        pauli_expected = np.array([[-1, 0], [0, 1]], dtype=np.complex128)
        np.testing.assert_allclose((a - pauli).get_matrix().toarray(), pauli_expected)
        pauli_diff = a.copy()
        pauli_diff -= pauli
        np.testing.assert_allclose(pauli_diff.get_matrix().toarray(), pauli_expected)

        np.testing.assert_allclose((a - a).get_matrix().toarray(), np.zeros((2, 2)))

        reverse_diff = b.copy()
        reverse_diff -= a
        np.testing.assert_allclose(reverse_diff.get_matrix().toarray(), -expected)
        a -= b
        np.testing.assert_allclose(a.get_matrix().toarray(), expected)
        np.testing.assert_allclose(b.get_matrix().toarray(), b_matrix)

    def test_get_matrix_from_observable(self) -> None:
        n_qubits = 3
        obs = Observable(n_qubits)
        obs.add_operator(0.5, "Z 2")
        obs.add_operator(1.0, "X 0 X 1 X 2")
        obs.add_operator(1.0, "Y 1")
        ans = np.array(
            [
                [0.5, 0, -1j, 0, 0, 0, 0, 1],
                [0, 0.5, 0, -1j, 0, 0, 1, 0],
                [1j, 0, 0.5, 0, 0, 1, 0, 0],
                [0, 1j, 0, 0.5, 1, 0, 0, 0],
                [0, 0, 0, 1, -0.5, 0, -1j, 0],
                [0, 0, 1, 0, 0, -0.5, 0, -1j],
                [0, 1, 0, 0, 1j, 0, -0.5, 0],
                [1, 0, 0, 0, 0, 1j, 0, -0.5],
            ],
            dtype=np.complex128,
        )
        assert np.linalg.norm(ans - obs.get_matrix().todense()) <= 1e-6  # type: ignore

    def test_get_matrix_from_general_quantum_operator(self) -> None:
        n_qubits = 3
        obs = GeneralQuantumOperator(n_qubits)
        obs.add_operator(0.5j, "Z 2")
        obs.add_operator(1.0, "X 0 X 1 X 2")
        obs.add_operator(1.0, "Y 1")
        ans = np.array(
            [
                [0.5j, 0, -1j, 0, 0, 0, 0, 1],
                [0, 0.5j, 0, -1j, 0, 0, 1, 0],
                [1j, 0, 0.5j, 0, 0, 1, 0, 0],
                [0, 1j, 0, 0.5j, 1, 0, 0, 0],
                [0, 0, 0, 1, -0.5j, 0, -1j, 0],
                [0, 0, 1, 0, 0, -0.5j, 0, -1j],
                [0, 1, 0, 0, 1j, 0, -0.5j, 0],
                [1, 0, 0, 0, 0, 1j, 0, -0.5j],
            ],
            dtype=np.complex128,
        )
        assert np.linalg.norm(ans - obs.get_matrix().todense()) <= 1e-6  # type: ignore
