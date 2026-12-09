import numpy as np

from qulacs import GeneralQuantumOperator, Observable, PauliOperator


class TestObservable:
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
