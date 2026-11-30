"""Binary-tableau synthesis checked against independent small dense matrices."""

import itertools
import random
import unittest
from functools import lru_cache
from unittest.mock import patch

import numpy as np

import pyzx as zx
from pyzx.circuit import PauliExponential
from pyzx.circuit.gates import HAD, SWAP, InitAncilla
from pyzx.tableau import CliffordTableau


I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)


def pauli_matrix(row):
    """Dense tensor convention, independent of the packed implementation."""
    m = (len(row)-1)//2
    result = np.array([[(-1)**int(row[-1])]], dtype=complex)
    for q in range(m):
        result = np.kron(result, (I, X, Z, Y)[int(row[q]) + 2*int(row[m+q])])
    return result


def local_pauli(n, q, axis):
    result = np.array([[1]], dtype=complex)
    for j in range(n):
        result = np.kron(result, axis if j == q else I)
    return result


@lru_cache(None)
def pauli_basis(m):
    result = []
    for bits in itertools.product((0, 1), repeat=2*m):
        row = list(bits) + [0]
        result.append((row, pauli_matrix(row)))
    return result


def tableau_from_dense(unitary, n_inputs, ancillas):
    """Test oracle: identify conjugated generators by Hilbert-Schmidt overlaps."""
    m = n_inputs + len(ancillas)
    generators = [(q, X, 1) for q in range(n_inputs)]
    generators += [(q, Z, 1) for q in range(n_inputs)]
    generators += [(q, X if state in ('+', '-') else Z, -1 if state in ('-', '1') else 1)
                   for q, state in enumerate(ancillas, n_inputs)]
    rows = []
    for q, axis, sign in generators:
        image = sign * unitary @ local_pauli(m, q, axis) @ unitary.conj().T
        for row, pauli in pauli_basis(m):
            coefficient = np.vdot(pauli, image)/(1 << m)
            if np.isclose(abs(coefficient), 1):
                rows.append(row[:-1] + [int(coefficient.real < 0)])
                break
        else:
            raise AssertionError('source circuit was not Clifford')
    return CliffordTableau(np.array(rows, dtype=np.uint8).reshape(n_inputs+m, 2*m+1))


class TestCliffordTableau(unittest.TestCase):
    def assert_same(self, expected, actual):
        self.assertEqual(expected.shape, actual.shape)
        scale = np.vdot(expected, actual)/np.vdot(expected, expected)
        self.assertGreater(abs(scale), 1e-10)
        np.testing.assert_allclose(actual, scale*expected, atol=1e-9, rtol=0)

    def check_relations(self, tableau, matrix):
        n, m = tableau.n_inputs, tableau.n_outputs
        rows = tableau.matrix
        for q in range(n):
            for row, axis in ((rows[q], X), (rows[n+q], Z)):
                np.testing.assert_allclose(pauli_matrix(row) @ matrix,
                                           matrix @ local_pauli(n, q, axis), atol=1e-9, rtol=0)
        for row in rows[2*n:]:
            np.testing.assert_allclose(pauli_matrix(row) @ matrix, matrix, atol=1e-9, rtol=0)

    def test_public_scope_and_empty_map(self):
        self.assertIs(zx.CliffordTableau, CliffordTableau)
        self.assertFalse(hasattr(zx, 'PauliString'))
        self.assertFalse(hasattr(zx, 'CliffordMap'))
        self.assertFalse(hasattr(CliffordTableau, 'from_circuit'))
        self.assertFalse(hasattr(CliffordTableau, 'to_matrix'))
        self.assertFalse(hasattr(PauliExponential, 'from_pauli_string'))
        tableau = CliffordTableau(np.empty((0, 1), dtype=np.uint8))
        self.assertEqual((tableau.n_inputs, tableau.n_outputs), (0, 0))
        self.assertEqual(tableau.matrix.shape, (0, 1))
        self.assertEqual(tableau.to_circuit().gates, [])

    def test_matrix_input_and_output_are_copies(self):
        original = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.uint8)
        tableau = CliffordTableau(original)
        original[:] = 0
        view = tableau.matrix
        view[:] = 1
        np.testing.assert_array_equal(tableau.matrix, [[1, 0, 0], [0, 1, 0]])
        boolean = CliffordTableau(np.eye(2, 3, dtype=bool))
        np.testing.assert_array_equal(boolean.matrix, tableau.matrix)

    def test_all_signed_single_qubit_tableaux(self):
        paulis = [(1, 0), (0, 1), (1, 1)]
        for xp, zp in itertools.permutations(paulis, 2):
            for signs in itertools.product((0, 1), repeat=2):
                with self.subTest(x=xp, z=zp, signs=signs):
                    tableau = CliffordTableau([list(xp)+[signs[0]], list(zp)+[signs[1]]])
                    circuit = tableau.to_circuit()
                    self.assertEqual(circuit.qubits, 1)
                    matrix = circuit.to_matrix()
                    np.testing.assert_allclose(matrix.conj().T @ matrix, I, atol=1e-9, rtol=0)
                    self.check_relations(tableau, matrix)

    def test_two_qubit_unitary(self):
        tableau = CliffordTableau([
            [0, 0, 1, 0, 0],  # X0 -> ZI
            [0, 1, 0, 0, 0],  # X1 -> IX
            [1, 1, 0, 0, 0],  # Z0 -> XX
            [0, 0, 1, 1, 0],  # Z1 -> ZZ
        ])
        expected = zx.Circuit(2)
        expected.add_gate('HAD', 0)
        expected.add_gate('CNOT', 0, 1)
        actual = tableau.to_circuit().to_matrix()
        self.assert_same(expected.to_matrix(), actual)
        self.check_relations(tableau, actual)

    def test_encoder_and_signed_bell_preparation(self):
        encoder = CliffordTableau([[1, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 1, 1, 0]])
        state = CliffordTableau([[1, 1, 0, 0, 1], [0, 0, 1, 1, 0]])
        for tableau, expected in [
            (encoder, np.array([[1, 0], [0, 0], [0, 0], [0, 1]], dtype=complex)),
            (state, np.array([[1], [0], [0], [-1]], dtype=complex)/np.sqrt(2)),
        ]:
            with self.subTest(inputs=tableau.n_inputs):
                circuit = tableau.to_circuit()
                extra = tableau.n_outputs-tableau.n_inputs
                self.assertEqual(circuit.qubits, tableau.n_inputs)
                self.assertEqual([g.label for g in circuit.gates[:extra]],
                                 list(range(tableau.n_inputs, tableau.n_outputs)))
                self.assertTrue(all(isinstance(g, InitAncilla) and g.state == '+'
                                    for g in circuit.gates[:extra]))
                actual = circuit.to_matrix()
                self.assert_same(expected, actual)
                self.check_relations(tableau, actual)

    def test_all_single_qubit_preparations(self):
        examples = [([1, 0, 0], [1, 1]), ([1, 0, 1], [1, -1]),
                    ([0, 1, 0], [1, 0]), ([0, 1, 1], [0, 1])]
        for row, vector in examples:
            with self.subTest(row=row):
                tableau = CliffordTableau([row])
                actual = tableau.to_circuit().to_matrix()
                expected = np.array(vector, dtype=complex).reshape(2, 1)
                self.assert_same(expected, actual)
                self.check_relations(tableau, actual)

    def test_random_unitaries_and_isometries_against_dense_oracle(self):
        rng = random.Random(20261130)
        states = {'+': np.array([1, 1])/np.sqrt(2), '-': np.array([1, -1])/np.sqrt(2),
                  '0': np.array([1, 0]), '1': np.array([0, 1])}
        for m in range(1, 4):
            for n in range(m+1):
                for _ in range(3):
                    source = zx.Circuit(m)
                    for _ in range(15):
                        name = rng.choice(('HAD', 'S', 'NOT', 'Z')
                                          + (('CNOT', 'CZ', 'SWAP') if m > 1 else ()))
                        if name in ('CNOT', 'CZ', 'SWAP'):
                            source.add_gate(name, *rng.sample(range(m), 2))
                        elif name == 'S':
                            source.add_gate(name, rng.randrange(m), adjoint=rng.choice((False, True)))
                        else:
                            source.add_gate(name, rng.randrange(m))
                    unitary = source.to_matrix()
                    ancillas = [rng.choice(('+', '-', '0', '1')) for _ in range(m-n)]
                    tableau = tableau_from_dense(unitary, n, ancillas)
                    embedding = np.eye(1 << n, dtype=complex)
                    for state in ancillas:
                        embedding = np.kron(embedding, states[state].reshape(2, 1))
                    with self.subTest(inputs=n, outputs=m, ancillas=ancillas):
                        actual = tableau.to_circuit().to_matrix()
                        self.assert_same(unitary @ embedding, actual)
                        self.check_relations(tableau, actual)

    def test_large_register_without_dense_synthesis(self):
        m = 70
        matrix = np.zeros((2*m, 2*m+1), dtype=np.uint8)
        for q in range(m):
            target = 69 if q == 0 else 0 if q == 69 else q
            matrix[q, m+target if target == 69 else target] = 1
            matrix[m+q, target if target == 69 else m+target] = 1
        tableau = CliffordTableau(matrix)
        with patch.object(zx.Circuit, 'to_matrix', side_effect=AssertionError('dense synthesis')):
            circuit = tableau.to_circuit()
        self.assertEqual(circuit.gates, [SWAP(69, 0), HAD(69)])
        np.testing.assert_array_equal(tableau.matrix, matrix)

    def test_invalid_dimensions_and_entries(self):
        cases = [[], [1, 0, 0], [[1, 0]], [[0]], np.zeros((1, 5), dtype=int),
                 np.zeros((3, 3), dtype=int), [[1.0, 0, 0], [0, 1, 0]],
                 [[2, 0, 0], [0, 1, 0]], [[-1, 0, 0], [0, 1, 0]],
                 [['1', '0', '0'], ['0', '1', '0']], [[1, 0, 0], [0, 1]]]
        for matrix in cases:
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                CliffordTableau(matrix)

    def test_invalid_commutation_and_stabilizer_rank(self):
        cases = [
            [[1, 0, 0], [1, 0, 0]],
            [[0, 0, 0]],
            [[0, 0, 1]],
            [[1, 0, 0, 0, 0], [1, 0, 0, 0, 1]],
            [[1, 0, 0, 0, 0], [0, 0, 1, 0, 0]],
            [[1, 0, 0, 0, 0], [0, 0, 1, 0, 0], [1, 0, 0, 0, 0]],
        ]
        for matrix in cases:
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                CliffordTableau(matrix)


if __name__ == '__main__':
    unittest.main()
