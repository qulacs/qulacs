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

    def test_inplace_operators_with_pauli_operator(self) -> None:
        n_qubits = 2
        op = GeneralQuantumOperator(n_qubits)
        op.add_operator(1.0, "Z 0")
        alias = op

        alias += PauliOperator("X 1", 2.0)
        assert alias is op
        assert op.get_term_count() == 2

        alias -= PauliOperator("Z 0", 1.0)
        assert alias is op
        assert op.get_term_count() == 2
        assert abs(op.get_term(0).get_coef()) <= 1e-12

        alias *= PauliOperator("Z 1", 1.0)
        assert alias is op
        assert op.get_term(1).get_pauli_string() == "Y 1"
        assert op.get_term(1).get_coef() == -2.0j

        alias *= 3.0
        assert alias is op
        assert op.get_term(1).get_coef() == -6.0j

    def test_inplace_multiply_by_self(self) -> None:
        op = GeneralQuantumOperator(1)
        op.add_operator(1.0, "Z 0")
        op.add_operator(2.0, "X 0")
        expected = (op * op).get_matrix().toarray()
        op *= op
        assert np.allclose(op.get_matrix().toarray(), expected)

    def test_inplace_operators_on_observable(self) -> None:
        obs = Observable(1)
        obs.add_operator(1.0, "Z 0")
        alias = obs

        alias += PauliOperator("X 0", 2.0)
        assert alias is obs
        assert isinstance(obs, Observable)
        assert obs.get_term_count() == 2

    def test_pauli_operator_inplace_mul_by_scalar(self) -> None:
        pauli = PauliOperator("X 0", 1.0)
        alias = pauli
        alias *= 2.0
        assert alias is pauli
        assert pauli.get_coef() == 2.0
