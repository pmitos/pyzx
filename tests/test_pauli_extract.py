"""Simmons extraction checked against circuit and ZX-diagram matrices."""

import itertools
import random
import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np

import pyzx as zx

from pyzx import Circuit, Graph, simplify
from pyzx.circuit import PauliExponential
from pyzx.circuit.gates import InitAncilla, Reset
from pyzx.flow import PackedFlow, gflow, pauli_flow
from pyzx.graph.base import BaseGraph
from pyzx.pauli_extract import (
    PauliCircuit, PauliExtractionError,
    _pauli_supports, extract_circuit_pauli, extract_pauli,
)
from pyzx.symbolic import new_var
from pyzx.tableau import CliffordTableau
from pyzx.utils import EdgeType, VertexType


def open_graph(
    phases: tuple[Fraction | int, ...], edges: tuple[tuple[int, int], ...],
    inputs: tuple[int, ...], outputs: tuple[int, ...],
) -> BaseGraph[int, tuple[int, int]]:
    """Build a graph-like ZX diagram from spiders and boundary positions."""
    g = Graph()
    spiders = [g.add_vertex(VertexType.Z, phase=phase) for phase in phases]
    for u, v in edges:
        g.add_edge((spiders[u], spiders[v]), EdgeType.HADAMARD)
    boundaries = []
    for wires in (inputs, outputs):
        boundary = []
        for i in wires:
            b = g.add_vertex(VertexType.BOUNDARY)
            g.add_edge((b, spiders[i]))
            boundary.append(b)
        boundaries.append(tuple(boundary))
    g.set_inputs(boundaries[0])
    g.set_outputs(boundaries[1])
    return g


class TestPauliExtract(unittest.TestCase):
    def assert_same(self, expected: np.ndarray, actual: np.ndarray) -> None:
        self.assertEqual(expected.shape, actual.shape)
        index = np.unravel_index(np.abs(expected).argmax(), expected.shape)
        self.assertGreater(abs(expected[index]), 1e-10)
        self.assertGreater(abs(actual[index]), 1e-10)
        np.testing.assert_allclose(actual / actual[index], expected / expected[index],
                                   atol=1e-9, rtol=0)

    def test_random_circuits_and_rewritten_diagrams(self):
        rng = random.Random(20261019)
        for case in range(20):
            qubits = 1 + case % 4
            circuit = Circuit(qubits)
            for _ in range(15):
                choices = ("HAD", "S", "T", "ZPhase", "CNOT", "CZ", "SWAP") if qubits > 1 else ("HAD", "S", "T", "ZPhase")
                name = rng.choice(choices)
                if name in ("CNOT", "CZ", "SWAP"):
                    circuit.add_gate(name, *rng.sample(range(qubits), 2))
                elif name == "ZPhase":
                    circuit.add_gate(name, rng.randrange(qubits), phase=Fraction(rng.randrange(-5, 6), 5))
                else:
                    circuit.add_gate(name, rng.randrange(qubits))
            expected = circuit.to_matrix()
            for mode in ("graphlike", "clifford", "full"):
                with self.subTest(case=case, mode=mode):
                    graph = circuit.to_graph()
                    simplify.to_graph_like(graph)
                    if mode == "clifford":
                        simplify.clifford_simp(graph, quiet=True)
                    elif mode == "full":
                        simplify.full_reduce(graph, quiet=True)
                    original = graph.to_json()
                    flow = pauli_flow(graph)
                    self.assertIsNotNone(flow)
                    result = extract_pauli(graph, flow=flow)
                    self.assert_same(expected, result.to_matrix())
                    self.assert_same(expected, result.to_circuit().to_matrix())
                    self.assertEqual(graph.to_json(), original)

    def test_focused_sets_and_signed_boundaries(self):
        # The negative Y measurement gives -Y on output 1. The isolated
        # output 2 contributes +X, conjugated to +Z by its boundary edge.
        graph = open_graph((Fraction(1, 2), 0, 0), ((0, 1),), (), (2, 1))
        graph.set_edge_type(graph.edge(2, graph.outputs()[0]), EdgeType.HADAMARD)
        with patch("pyzx.pauli_extract._pauli_supports", side_effect=AssertionError("signs")):
            basis = zx.focused_sets(graph)
        self.assertEqual(basis, (frozenset({0, 1}), frozenset({2})))
        expected = [[0, 1, 0, 1, 1], [0, 0, 1, 0, 0]]
        stabilizers = zx.extract_stabilizers(graph)
        self.assertEqual(stabilizers.dtype, np.uint8)
        np.testing.assert_array_equal(stabilizers, expected)
        np.testing.assert_array_equal(zx.extract_clifford(graph).matrix, expected)

    def test_packed_focused_sets_reused_by_all_extractors(self):
        graph = open_graph((Fraction(1, 3), 0, Fraction(1, 2), 0),
                           ((0, 1), (2, 3)), (0,), (1, 3))
        flow = pauli_flow(graph, packed=True)
        assert flow is not None
        expected = extract_pauli(graph, flow=flow)
        with patch("pyzx.pauli_extract.pauli_flow", side_effect=AssertionError("another solve")):
            basis = zx.focused_sets(graph, flow=flow, packed=True)
            self.assertEqual(basis, zx.PackedFocusedSets(flow.vertices, (0b1100,)))
            with patch("pyzx.pauli_extract._FocusedFlow.focused_masks",
                       side_effect=AssertionError("another kernel calculation")):
                rows = zx.extract_stabilizers(graph, basis=basis)
                np.testing.assert_array_equal(rows, expected.clifford.matrix[2:])
                tableau = zx.extract_clifford(graph, flow=flow, basis=basis)
                np.testing.assert_array_equal(tableau.matrix, expected.clifford.matrix)
                for extractor in (extract_pauli, extract_circuit_pauli):
                    self.assertEqual(extractor(graph, flow=flow, basis=basis), expected)

    def test_reordered_and_recombined_packed_basis(self):
        graph = open_graph((0, 0), ((0, 1),), (), (0, 1))
        # In reverse vertex order, 11 gives (XZ)(ZX) = YY and 01 gives ZX.
        basis = zx.PackedFocusedSets((1, 0), (3, 1))
        expected = [[1, 1, 1, 1, 0], [0, 1, 1, 0, 0]]
        np.testing.assert_array_equal(zx.extract_stabilizers(graph, basis=basis), expected)
        result = extract_pauli(graph, basis=basis)
        np.testing.assert_array_equal(result.clifford.matrix, expected)
        self.assert_same(graph.to_matrix(), result.to_matrix())

    def test_invalid_packed_focused_set_coordinates(self):
        graph = open_graph((0, 0), (), (0,), (0, 1))
        for vertices, masks in [((0, 0), (2,)), ((0, 2), (2,)), ((0, 1), ()),
                                ((0, 1), (1,)), ((0, 1), (0,)), ((0, 1), (4,)),
                                ((0, 1), (-1,)), ((1, 0), (True,))]:
            with self.subTest(vertices=vertices, masks=masks):
                basis = zx.PackedFocusedSets(vertices, masks)
                with self.assertRaises(PauliExtractionError):
                    zx.extract_stabilizers(graph, basis=basis)
                with self.assertRaises(PauliExtractionError):
                    zx.extract_clifford(graph, basis=basis)

    def test_independent_extraction_reuses_flow_and_skips_rotations(self):
        # Even a Clifford output phase is separate from the residual tableau.
        graph = open_graph((Fraction(1, 3), 0, Fraction(1, 2)), ((0, 1),), (0,), (1, 2))
        graph.set_edge_type(graph.edge(graph.inputs()[0], 0), EdgeType.HADAMARD)
        result = extract_pauli(graph)
        self.assertEqual(result.rotation_vertices, (0, None))
        for flow in (pauli_flow(graph), pauli_flow(graph, packed=True)):
            with patch("pyzx.pauli_extract.pauli_flow", side_effect=AssertionError("another solve")), \
                 patch("pyzx.pauli_extract.PauliExponential", side_effect=AssertionError("rotation")):
                tableau = zx.extract_clifford(graph, flow=flow)
                self.assertIsInstance(tableau, CliffordTableau)
                np.testing.assert_array_equal(tableau.matrix, result.clifford.matrix)
                with patch("pyzx.pauli_extract._FocusedFlow.tableau_masks",
                           side_effect=AssertionError("logical rows")):
                    self.assertEqual(zx.focused_sets(graph, flow=flow), (frozenset({2}),))
                    rows = zx.extract_stabilizers(graph, flow=flow)
                np.testing.assert_array_equal(rows, [[0, 1, 0, 0, 0]])
                np.testing.assert_array_equal(rows, tableau.matrix[2:])

    def test_empty_kernel_and_missing_flow(self):
        for graph in (Graph(), open_graph((0,), (), (0,), (0,))):
            self.assertEqual(zx.focused_sets(graph), ())
            basis = zx.focused_sets(graph, packed=True)
            self.assertEqual(basis.masks, ())
            self.assertEqual(extract_pauli(graph, basis=basis), extract_pauli(graph))
            self.assertEqual(zx.extract_stabilizers(graph).shape, (0, 2 * len(graph.outputs()) + 1))
            np.testing.assert_array_equal(zx.extract_clifford(graph).matrix,
                                          extract_pauli(graph).clifford.matrix)
        no_flow = open_graph((0, 0), (), (0,), (1,))
        for query in (zx.focused_sets, zx.extract_stabilizers, zx.extract_clifford):
            with self.assertRaisesRegex(PauliExtractionError, "no Pauli flow"):
                query(no_flow)

    def test_negative_pauli_input_measurements(self):
        for phase, x_image in ((Fraction(1), [0, 1, 1]), (Fraction(1, 2), [1, 1, 1])):
            with self.subTest(phase=phase):
                graph = open_graph((phase, 0), ((0, 1),), (0,), (1,))
                result = extract_pauli(graph)
                np.testing.assert_array_equal(result.clifford.matrix, [x_image, [1, 0, 0]])
                self.assertEqual(result.rotations, ())
                self.assert_same(graph.to_matrix(), result.to_matrix())

    def test_tableau_uses_focused_input_corrections(self):
        # p(0) = {1}, p(1) = {3}. Focusing {0} gives {0, 3} and
        # focusing the unused coordinate {2} gives {1, 2}.
        graph = open_graph((0, 0, 0, 0), ((0, 1), (0, 2), (1, 3)), (0,), (2, 3))
        flow = ({0: 0, 1: 0, 2: 1, 3: 1}, {0: {1}, 1: {3}})
        result = extract_pauli(graph, flow=flow)
        np.testing.assert_array_equal(result.clifford.matrix, [
            [0, 1, 1, 0, 0],  # ZX
            [0, 0, 0, 1, 0],  # IZ from p(0), equivalent to XI on the image
            [1, 0, 0, 1, 0],  # XZ
        ])
        self.assert_same(graph.to_matrix(), result.to_matrix())

    def test_negative_y_in_a_focused_set(self):
        # The free set {0, 1} absorbs the negative Y measurement at 0.
        graph = open_graph((Fraction(1, 2), 0), ((0, 1),), (), (1,))
        result = extract_pauli(graph)
        np.testing.assert_array_equal(result.clifford.matrix, [[1, 1, 1]])
        self.assertEqual(result.rotations, ())
        self.assert_same(graph.to_matrix(), result.to_matrix())

    def test_supplied_witness_using_all_correction_coordinates(self):
        # M = [[1, 0, 1], [1, 1, 0]]. Both corrections use coordinate 2
        # and their union covers every output, but ker M still contains 111.
        graph = open_graph((Fraction(1, 2), Fraction(1, 3), 0, 0, 0),
                           ((0, 2), (0, 4), (1, 2), (1, 3)), (0, 1), (2, 3, 4))
        layers = {0: 0, 1: 0, 2: 1, 3: 1, 4: 1}
        flow = (layers, {0: {2, 3}, 1: {2, 4}})
        packed = PackedFlow(layers, {0: 0b01100, 1: 0b10100}, tuple(range(5)))
        with patch("pyzx.pauli_extract.pauli_flow", side_effect=AssertionError("another solve")):
            result = extract_pauli(graph, flow=flow)
            self.assertEqual(result, extract_pauli(graph, flow=packed))
        np.testing.assert_array_equal(result.clifford.matrix, [
            [1, 1, 0, 1, 0, 1, 1],  # -YXZ from the negative Y input
            [0, 0, 0, 1, 1, 0, 0],
            [1, 1, 0, 0, 0, 0, 0],  # +XXI excludes the negative target
            [1, 0, 1, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0],  # +XXX
        ])
        self.assertEqual(zx.focused_sets(graph, flow=flow), (frozenset({2, 3, 4}),))
        np.testing.assert_array_equal(zx.extract_stabilizers(graph, flow=packed),
                                      result.clifford.matrix[4:])
        self.assertEqual(result.rotations, (PauliExponential("XX", Fraction(1, 3), 0, 2),))
        self.assert_same(graph.to_matrix(), result.to_matrix())

    def test_random_unbalanced_circuits_and_state_preparations(self):
        rng = random.Random(20261104)
        for case in range(12):
            inputs, extra = case % 3, 1 + case % 2
            outputs = inputs + extra
            circuit = Circuit(inputs)
            for q in range(inputs, outputs):
                circuit.add_gate(InitAncilla(q, rng.choice(("+", "-", "0", "1"))))
            for _ in range(12):
                name = rng.choice(("HAD", "S", "T", "ZPhase", "CNOT", "CZ", "SWAP")
                                  if outputs > 1 else ("HAD", "S", "T", "ZPhase"))
                if name in ("CNOT", "CZ", "SWAP"):
                    circuit.add_gate(name, *rng.sample(range(outputs), 2))
                elif name == "ZPhase":
                    circuit.add_gate(name, rng.randrange(outputs), phase=Fraction(rng.randrange(-5, 6), 5))
                else:
                    circuit.add_gate(name, rng.randrange(outputs))
            expected = circuit.to_matrix()
            for reduce in (False, True):
                with self.subTest(case=case, reduce=reduce):
                    graph = circuit.to_graph()
                    simplify.to_graph_like(graph)
                    if reduce:
                        simplify.full_reduce(graph, quiet=True)
                    # Output order is part of the isometry, not a canonical wire order.
                    graph.set_outputs(tuple(reversed(graph.outputs())))
                    permuted = graph.to_matrix()
                    original = graph.to_json()
                    for extractor in (extract_pauli, extract_circuit_pauli):
                        with patch.object(CliffordTableau, "to_circuit", side_effect=AssertionError("synthesis")), \
                             patch("pyzx.pauli_extract.np.eye", side_effect=AssertionError("dense arithmetic")):
                            result = extractor(graph)
                        self.assertEqual((result.n_inputs, result.n_outputs), (inputs, outputs))
                        self.assertEqual(result.clifford.matrix.shape, (inputs + outputs, 2 * outputs + 1))
                        self.assert_same(permuted, result.to_matrix())
                        gates = result.to_circuit()
                        self.assertEqual(gates.qubits, inputs)
                        self.assertEqual([g.label for g in gates.gates if isinstance(g, InitAncilla)],
                                         list(range(inputs, outputs)))
                        self.assertTrue(all(g.state == "+" for g in gates.gates if isinstance(g, InitAncilla)))
                        self.assert_same(permuted, gates.to_matrix())
                        self.assertEqual(graph.to_json(), original)
                    # Undo the permutation to compare with the source circuit too.
                    graph.set_outputs(tuple(reversed(graph.outputs())))
                    self.assert_same(expected, extract_pauli(graph).to_matrix())

    def test_isometry_tableau_specifies_logical_action_and_output_subspace(self):
        # A signed Bell state has no input images; the stabilizers are essential.
        bell = PauliCircuit(CliffordTableau([[1, 1, 0, 0, 1], [0, 0, 1, 1, 0]]), ())
        self.assert_same(np.array([[1], [0], [0], [-1]]), bell.to_matrix())
        self.assert_same(bell.to_matrix(), bell.to_circuit().to_matrix())
        np.testing.assert_allclose(bell.to_matrix().conj().T @ bell.to_matrix(), [[1]])
        # Encode |0> -> |00>, |1> -> |11>, with a negative logical-X image.
        tableau = CliffordTableau([[1, 1, 0, 0, 1], [0, 0, 1, 0, 0], [0, 0, 1, 1, 0]])
        code = PauliCircuit(tableau, ())
        self.assertIs(code.clifford, tableau)
        matrix = code.to_matrix()
        self.assert_same(np.array([[1, 0], [0, 0], [0, 0], [0, -1]]), matrix)
        self.assert_same(matrix, code.to_circuit().to_matrix())
        x, z = np.array([[0, 1], [1, 0]]), np.diag([1, -1])
        for image, source in ((-np.kron(x, x), x), (np.kron(z, np.eye(2)), z)):
            np.testing.assert_allclose(image @ matrix, matrix @ source, atol=1e-9)
        np.testing.assert_allclose(np.kron(z, z) @ matrix, matrix, atol=1e-9)
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(2), atol=1e-9)
        self.assertEqual(code, PauliCircuit(CliffordTableau(tableau.matrix), ()))
        changed = tableau.matrix
        changed[0, -1] ^= 1
        self.assertNotEqual(code, PauliCircuit(CliffordTableau(changed), ()))
        self.assertNotEqual(code, bell)
        self.assertNotEqual(code, PauliCircuit(tableau, (), inputs=(42,)))

    def test_isometry_qasm_export_preserves_preparation_and_rotations(self):
        # A graph with an X root and an XY leaf implements a YZ effect.
        graph = open_graph((0, 0, 0, Fraction(1, 3)), ((0, 1), (1, 2), (1, 3)), (0,), (0, 2))
        result = extract_pauli(graph)
        plus = np.array([[1], [1]]) / np.sqrt(2)
        phases = np.diag(np.exp(-1j * np.pi / 6 * np.array([1, -1, -1, 1])))
        expected = phases @ np.kron(np.eye(2), plus)
        self.assert_same(expected, graph.to_matrix())
        self.assert_same(expected, result.to_matrix())
        self.assert_same(expected, result.to_circuit().to_matrix())
        self.assertEqual([(r.pauli, r.angle, r.targets) for r in result.rotations],
                         [("ZZ", Fraction(1, 3), (0, 1))])
        self.assertEqual(result.rotation_vertices, (3,))
        for version in (2, 3):
            with self.subTest(version=version):
                imported = Circuit.from_qasm(result.to_circuit().to_qasm(version))
                self.assertEqual(imported.qubits, 2)
                self.assertEqual([g.target for g in imported.gates if isinstance(g, Reset)], [1])
                # Fix the extra input to zero and simplify its leading reset.
                imported.initialize_qubits([False, True])
                graph = imported.to_graph(elide_initial_resets=True)
                self.assert_same(expected, graph.to_matrix())

    def test_unbalanced_supplied_witness_and_large_packed_stabilizers(self):
        graph = Graph()
        inp = graph.add_vertex(VertexType.BOUNDARY)
        out = graph.add_vertex(VertexType.BOUNDARY)
        graph.add_edge((inp, out), EdgeType.HADAMARD)
        state = graph.add_vertex(VertexType.Z, phase=Fraction(1, 7))
        state_out = graph.add_vertex(VertexType.BOUNDARY)
        graph.add_edge((state, state_out), EdgeType.HADAMARD)
        graph.set_inputs((inp,))
        graph.set_outputs((state_out, out))
        flow = pauli_flow(graph)
        basis = zx.focused_sets(graph, flow=flow, packed=True)
        self.assertEqual(basis, zx.PackedFocusedSets((state,), (1,)))
        self.assertEqual(extract_pauli(graph, basis=basis), extract_pauli(graph))
        with patch("pyzx.pauli_extract.pauli_flow", side_effect=AssertionError("another solve")):
            result = extract_pauli(graph, flow=flow)
        self.assert_same(graph.to_matrix(), result.to_matrix())
        self.assert_same(graph.to_matrix(), result.to_circuit().to_matrix())
        vertices = tuple(range(70))
        graph = open_graph((0,) * 70, (), (0,), tuple(reversed(vertices)))
        result = extract_pauli(graph)
        self.assertEqual(result.clifford.matrix.shape, (71, 141))
        basis = zx.focused_sets(graph, packed=True)
        self.assertEqual(basis.masks[-1], 1 << 69)
        np.testing.assert_array_equal(zx.extract_stabilizers(graph, basis=basis),
                                      result.clifford.matrix[2:])
        expected = np.zeros(141, dtype=np.uint8)
        expected[69] = 1
        np.testing.assert_array_equal(result.clifford.matrix[0], expected)
        self.assertEqual(result.to_circuit().qubits, 1)
        self.assertEqual(len(result.to_circuit().to_graph().outputs()), 70)
        with self.assertRaisesRegex(ValueError, "dense verification"):
            result.to_matrix()

    def test_shared_output_spiders_and_witness_reuse(self):
        for inputs, mask, infer in itertools.product((0, 1), range(4), (False, True)):
            graph = Graph()
            root = graph.add_vertex(VertexType.Z, phase=Fraction(1, 3))
            ins, outs = [], []
            for _ in range(inputs):
                b = graph.add_vertex(VertexType.BOUNDARY)
                graph.add_edge((b, root), EdgeType.HADAMARD if mask & 1 else EdgeType.SIMPLE)
                ins.append(b)
            for q in range(3):
                b = graph.add_vertex(VertexType.BOUNDARY)
                graph.add_edge((root, b), EdgeType.HADAMARD if mask & (1 << q) else EdgeType.SIMPLE)
                outs.append(b)
            graph.set_inputs(tuple(ins))
            graph.set_outputs(tuple(reversed(outs)))
            finder = pauli_flow if infer else gflow
            flow = finder(graph)
            packed = finder(graph, packed=True)
            assert flow is not None and packed is not None
            saved_packed = dict(packed.corrections)
            saved = (dict(flow[0]), {v: set(s) for v, s in flow[1].items()})
            original = graph.to_json()
            expected = graph.to_matrix()
            with self.subTest(inputs=inputs, mask=mask, infer=infer):
                with patch("pyzx.pauli_extract.pauli_flow", side_effect=AssertionError("another solve")), \
                     patch("pyzx.pauli_extract.gflow", side_effect=AssertionError("another solve")):
                    result = extract_pauli(graph, flow=flow, infer_pauli=infer)
                    self.assertEqual(result, extract_pauli(graph, flow=packed, infer_pauli=infer))
                    # Only the original spider can occur in the graph kernel.
                    basis = zx.focused_sets(graph, flow=flow, infer_pauli=infer)
                    self.assertEqual(basis, () if inputs else (frozenset({root}),))
                    kernel = zx.focused_sets(graph, flow=packed, infer_pauli=infer, packed=True)
                    self.assertEqual(kernel, zx.PackedFocusedSets((root,), () if inputs else (1,)))
                    self.assertEqual(result, extract_pauli(graph, flow=packed, infer_pauli=infer,
                                                           basis=kernel))
                    rows = zx.extract_stabilizers(graph, basis=kernel, infer_pauli=infer)
                    np.testing.assert_array_equal(rows, result.clifford.matrix[2 * inputs:])
                    tableau = zx.extract_clifford(graph, flow=flow, infer_pauli=infer)
                    np.testing.assert_array_equal(tableau.matrix, result.clifford.matrix)
                self.assertEqual(packed.corrections, saved_packed)
                self.assert_same(expected, result.to_matrix())
                self.assert_same(expected, result.to_circuit().to_matrix())
                self.assert_same(expected, extract_pauli(graph, infer_pauli=infer).to_matrix())
                self.assertEqual(flow, saved)
                self.assertEqual(graph.to_json(), original)
                with self.assertRaises(PauliExtractionError):
                    extract_pauli(graph, flow=({root: False}, {}), infer_pauli=infer)
                with self.assertRaises(PauliExtractionError):
                    extract_pauli(graph, flow=({root: 0, 1000: 0}, {}), infer_pauli=infer)

    def test_public_extractors_preserve_pauli_representation(self):
        circuit = Circuit(2)
        circuit.add_gate("HAD", 0)
        circuit.add_gate("CNOT", 0, 1)
        circuit.add_gate("ZPhase", 1, phase=Fraction(1, 7))
        graph = circuit.to_graph()
        simplify.to_graph_like(graph)
        original = graph.to_json()
        witness = pauli_flow(graph)
        self.assertIsNotNone(witness)
        for extractor in (zx.extract_pauli, zx.extract_circuit_pauli):
            for flow in (None, witness):
                with self.subTest(extractor=extractor.__name__, supplied=flow is not None):
                    with patch.object(zx.PauliCircuit, "to_circuit",
                                      side_effect=AssertionError("implicit gate synthesis")), \
                         patch.object(CliffordTableau, "to_circuit",
                                      side_effect=AssertionError("implicit Clifford synthesis")), \
                         patch.object(PauliExponential, "to_basic_gates",
                                      side_effect=AssertionError("implicit rotation synthesis")), \
                         patch("pyzx.pauli_extract.np.eye",
                               side_effect=AssertionError("dense arithmetic")):
                        result = extractor(graph, flow=flow)
                    self.assertIsInstance(result, zx.PauliCircuit)
                    self.assertIs(type(result.clifford), zx.CliffordTableau)
                    self.assertTrue(result.rotations)
                    self.assertTrue(all(type(r) is PauliExponential for r in result.rotations))
                    self.assertTrue(all(set(r.pauli) <= set("XYZ")
                                        and len(r.pauli) == len(r.targets)
                                        and tuple(sorted(r.targets)) == r.targets
                                        for r in result.rotations))
                    self.assertEqual(len(result.rotation_vertices), len(result.rotations))
                    self.assertTrue(all(v is None or v in witness[1]
                                        for v in result.rotation_vertices))
                    self.assertTrue(any(r.angle.denominator == 7 for r in result.rotations))
                    self.assert_same(circuit.to_matrix(), result.to_matrix())
                    structured = result.clifford.to_circuit()
                    structured.gates.extend(result.rotations)
                    self.assert_same(circuit.to_matrix(), structured.to_matrix())
                    gates = result.to_circuit()
                    self.assertIsInstance(gates, Circuit)
                    self.assertFalse(any(isinstance(g, PauliExponential) for g in gates.gates))
                    self.assert_same(circuit.to_matrix(), gates.to_matrix())
                    self.assertEqual(graph.to_json(), original)

    def test_pauli_circuit_uses_targeted_exponentials_directly(self):
        clifford = CliffordTableau(np.column_stack((np.eye(8, dtype=np.uint8), np.zeros(8, dtype=np.uint8))))
        x = np.array([[0, 1], [1, 0]])
        y = np.array([[0, -1j], [1j, 0]])
        z = np.diag([1, -1])
        signed_paulis = (-np.kron(np.kron(np.kron(x, np.eye(2)), y), z), np.kron(z, np.eye(8)))
        angles = (Fraction(9, 4), Fraction(-1, 3))
        rotations = (PauliExponential("YZX", -angles[0], 2, 3, 0),
                     PauliExponential("Z", angles[1], 0))
        result = PauliCircuit(clifford, rotations)
        expected = np.eye(16, dtype=complex)
        for pauli, angle in zip(signed_paulis, angles):
            theta = np.pi * float(angle) / 2
            expected = np.cos(theta) * expected - 1j * np.sin(theta) * pauli @ expected
        with patch.object(PauliExponential, "to_graph", side_effect=AssertionError("graph conversion")), \
             patch.object(PauliExponential, "to_basic_gates", side_effect=AssertionError("gate synthesis")), \
             patch.object(CliffordTableau, "to_circuit", side_effect=AssertionError("Clifford synthesis")):
            np.testing.assert_allclose(result.to_matrix(), expected, atol=1e-12)
        shifted = tuple(PauliExponential(r.pauli, r.angle + 4 * 10**100, *r.targets)
                        for r in rotations)
        np.testing.assert_allclose(PauliCircuit(clifford, shifted).to_matrix(), expected, atol=1e-12)
        self.assert_same(expected, result.to_circuit().to_matrix())
        self.assertEqual(result.rotation_vertices, (None, None))
        with self.assertRaisesRegex(ValueError, "max_qubits"):
            result.to_matrix(max_qubits=3)
        with self.assertRaisesRegex(ValueError, "output register"):
            PauliCircuit(clifford, (PauliExponential("X", Fraction(1, 3), 4),))
        with self.assertRaisesRegex(ValueError, "vertices must align"):
            PauliCircuit(clifford, rotations, rotation_vertices=(0,))
        with self.assertRaisesRegex(ValueError, "bind the Pauli exponential angle"):
            PauliCircuit(clifford, (PauliExponential("X", new_var("theta", False), 0),)).to_matrix()

    def test_lazy_dependencies_include_output_phases(self):
        graph = open_graph((Fraction(1, 3), Fraction(1, 5)), ((0, 1),), (0,), (1,))
        with patch.object(PauliCircuit, "_dependency_masks", side_effect=AssertionError("eager DAG")):
            result = extract_pauli(graph)
            self.assert_same(graph.to_matrix(), result.to_matrix())
            self.assert_same(graph.to_matrix(), result.to_circuit().to_matrix())
        self.assertEqual(result.rotation_vertices, (0, None))
        self.assertEqual(result.dependencies, ((), (0,)))
        self.assertEqual(result.commuting_layers(), ((0,), (1,)))
        empty = extract_pauli(Graph())
        self.assertEqual(empty.dependencies, ())
        self.assertEqual(empty.commuting_layers(), ())

    def test_dependencies_match_focused_corrections(self):
        # For XY rotation sources u before v, the order-demand entry is
        # exactly the membership of v in p(u). Include a signed Y measurement.
        graph = open_graph((Fraction(1, 3), Fraction(1, 2), Fraction(1, 4),
                            Fraction(1, 5), Fraction(1, 6), 0),
                           tuple((i, i + 1) for i in range(5)), (0,), (5,))
        flow = pauli_flow(graph)
        assert flow is not None
        result = extract_pauli(graph, flow=flow)
        sources = result.rotation_vertices
        self.assertEqual(len(sources), 4)
        self.assertNotIn(1, sources)
        expected = tuple(tuple(i for i, u in enumerate(sources[:j]) if v in flow[1][u])
                         for j, v in enumerate(sources))
        self.assertEqual(result.dependencies, expected)

    def test_commuting_layers_preserve_dependencies(self):
        clifford = CliffordTableau(np.eye(4, 5, dtype=np.uint8))
        rotations = (
            PauliExponential("X", Fraction(1, 3), 0),
            PauliExponential("Z", Fraction(1, 4), 0),
            PauliExponential("X", Fraction(1, 5), 0),
            PauliExponential("Y", Fraction(-1, 3), 1),
            PauliExponential("YY", Fraction(1, 7), 1, 0),
        )
        result = PauliCircuit(clifford, rotations)
        # 0 and 2 commute, but 1 must stay between them. 3 can move to the front.
        self.assertEqual(result.dependencies, ((), (0,), (1,), (), (0, 1, 2)))
        layers = result.commuting_layers()
        self.assertEqual(layers, ((0, 3), (1,), (2,), (4,)))
        scheduled = tuple(rotations[i] for layer in layers for i in reversed(layer))
        np.testing.assert_allclose(PauliCircuit(clifford, scheduled).to_matrix(),
                                   result.to_matrix(), atol=1e-12)

    def test_packed_dependencies_match_local_anticommutation_parity(self):
        rng = random.Random(1837)
        clifford = CliffordTableau(np.eye(12, 13, dtype=np.uint8))
        rotations = []
        for _ in range(130):
            targets = rng.sample(range(6), rng.randint(1, 6))
            axes = "".join(rng.choice("XYZ") for _ in targets)
            rotations.append(PauliExponential(axes, Fraction(1, 3), *targets))
        result = PauliCircuit(clifford, tuple(rotations))
        strings = [dict(zip(g.targets, g.pauli)) for g in rotations]
        expected = tuple(
            tuple(i for i, a in enumerate(strings[:j])
                  if sum(a[q] != b[q] for q in a.keys() & b.keys()) % 2)
            for j, b in enumerate(strings)
        )
        self.assertEqual(result.dependencies, expected)
        depth = {i: d for d, layer in enumerate(result.commuting_layers()) for i in layer}
        for j, earlier in enumerate(expected):
            self.assertEqual(depth[j], max((depth[i] + 1 for i in earlier), default=0))

    def test_supplied_public_witness_is_reused_without_dense_arithmetic(self):
        circuit = Circuit(2)
        circuit.add_gate("HAD", 0)
        circuit.add_gate("CNOT", 0, 1)
        circuit.add_gate("T", 1)
        graph = circuit.to_graph()
        simplify.to_graph_like(graph)
        flow = pauli_flow(graph)
        with patch("pyzx.pauli_extract.pauli_flow", wraps=pauli_flow) as finder:
            found_inside = extract_circuit_pauli(graph, flow=None)
        finder.assert_called_once_with(graph, packed=True)
        with patch("pyzx.pauli_extract.pauli_flow", side_effect=AssertionError("another flow solve")), \
             patch("pyzx.pauli_extract.np.eye", side_effect=AssertionError("dense arithmetic")):
            actual = extract_circuit_pauli(graph, flow=flow)
        self.assertEqual(actual, found_inside)
        self.assertIsInstance(actual, zx.PauliCircuit)
        self.assert_same(circuit.to_matrix(), actual.to_matrix())
        self.assert_same(circuit.to_matrix(), actual.to_circuit().to_matrix())

    def test_gflow_witness_and_no_axis_inference(self):
        circuit = Circuit(1)
        circuit.add_gate("S", 0)
        circuit.add_gate("HAD", 0)
        graph = circuit.to_graph()
        simplify.to_graph_like(graph)
        self.assert_same(circuit.to_matrix(), extract_circuit_pauli(
            graph, flow=gflow(graph), infer_pauli=False).to_circuit().to_matrix())

    def test_boundaries_phases_and_direct_wires(self):
        circuit = Circuit(3)
        circuit.add_gate("HAD", 0)
        circuit.add_gate("ZPhase", 0, phase=Fraction(1, 7))
        circuit.add_gate("S", 2)
        graph = circuit.to_graph()
        simplify.to_graph_like(graph)
        ins, outs = tuple(reversed(graph.inputs())), tuple(reversed(graph.outputs()))
        graph.set_inputs(ins)
        graph.set_outputs(outs)
        expected = graph.to_matrix()
        self.assert_same(expected, extract_circuit_pauli(graph).to_circuit().to_matrix())
        self.assert_same(expected, extract_circuit_pauli(
            graph, flow=pauli_flow(graph)).to_circuit().to_matrix())

    def test_large_packed_boundaries_without_dense_conversion(self):
        graph = open_graph((0,) * 70, (), tuple(range(70)), tuple(reversed(range(70))))
        result = extract_pauli(graph)
        expected = np.zeros(141, dtype=np.uint8)
        expected[69] = 1
        np.testing.assert_array_equal(result.clifford.matrix[0], expected)
        expected[69], expected[70] = 0, 1
        np.testing.assert_array_equal(result.clifford.matrix[139], expected)
        self.assertEqual(result.to_circuit().qubits, 70)
        with self.assertRaisesRegex(ValueError, "dense verification"):
            result.to_matrix()
        graph.set_phase(0, Fraction(1, 7))
        boundary = graph.outputs()[-1]
        graph.set_edge_type(graph.edge(0, boundary), EdgeType.HADAMARD)
        result = extract_pauli(graph)
        self.assertEqual(result.rotations,
                         (PauliExponential("X", Fraction(1, 7), 69),))
        self.assertEqual(result.rotation_vertices, (None,))

    def test_long_path_and_empty_graph(self):
        graph = open_graph((0,) * 130, tuple((v, v + 1) for v in range(129)), (0,), (129,))
        circuit = Circuit(1)
        circuit.add_gate("HAD", 0)
        self.assert_same(circuit.to_matrix(), extract_circuit_pauli(graph).to_circuit().to_matrix())
        empty = extract_pauli(Graph())
        self.assertIs(type(empty.clifford), CliffordTableau)
        self.assertEqual(empty.clifford.matrix.shape, (0, 1))
        self.assertEqual(empty.clifford.matrix.dtype, np.uint8)
        np.testing.assert_array_equal(empty.to_matrix(), [[1]])
        self.assertEqual(empty.to_circuit().qubits, 0)
        self.assertEqual(empty.to_circuit().gates, [])
        graph = open_graph((Fraction(1, 3), 0, 0), ((0, 1),), (), (2,))
        scalar_rotation = extract_pauli(graph)
        self.assertEqual(scalar_rotation.rotations, ())
        self.assertEqual(scalar_rotation.rotation_vertices, ())
        self.assert_same(graph.to_matrix(), scalar_rotation.to_matrix())

    def test_pauli_flow_without_xy_gflow(self):
        # A Y measurement at the middle of a triangle absorbs the cyclic
        # dependency which would obstruct an all-XY flow.
        for edges in itertools.combinations(tuple(itertools.combinations(range(4), 2)), 4):
            graph = Graph()
            vertices = [graph.add_vertex(VertexType.Z) for _ in range(4)]
            for u, v in edges:
                graph.add_edge((vertices[u], vertices[v]), EdgeType.HADAMARD)
            inp = graph.add_vertex(VertexType.BOUNDARY)
            out = graph.add_vertex(VertexType.BOUNDARY)
            graph.add_edge((inp, vertices[0]))
            graph.add_edge((out, vertices[3]))
            graph.set_inputs((inp,))
            graph.set_outputs((out,))
            graph.set_phase(vertices[1], Fraction(1, 2))
            graph.set_phase(vertices[2], Fraction(1, 3))
            flow = pauli_flow(graph)
            if flow is not None and gflow(graph) is None:
                self.assert_same(graph.to_matrix(), extract_circuit_pauli(
                    graph, flow=flow).to_circuit().to_matrix())
                return
        self.fail("no Pauli-only example found")

    def test_structurally_invalid_witnesses_are_rejected(self):
        graph = open_graph((Fraction(1, 3), 0), ((0, 1),), (0,), (1,))
        flow = pauli_flow(graph)
        assert flow is not None
        for bad in ((flow[0], {0: set()}), (flow[0], {0: {0}}),
                    ({0: 1, 1: 0}, flow[1]), ({0: 0}, flow[1]),
                    ({0: False, 1: 1}, flow[1])):
            with self.assertRaises(PauliExtractionError):
                extract_pauli(graph, flow=bad)

    def test_packed_witness_coordinates_and_mask_validation(self):
        graph = open_graph((Fraction(1, 3), 0), ((0, 1),), (0,), (1,))
        packed = pauli_flow(graph, packed=True)
        assert packed is not None
        self.assertEqual(packed.corrections, {0: 2})
        reordered = PackedFlow(packed.layers, {0: 1}, tuple(reversed(packed.vertices)))
        self.assertEqual(extract_pauli(graph, flow=packed), extract_pauli(graph, flow=reordered))
        for bad in (0, 1, 4, -1, True):
            with self.subTest(mask=bad), self.assertRaises(PauliExtractionError):
                extract_pauli(graph, flow=PackedFlow(packed.layers, {0: bad}, packed.vertices))
        with self.assertRaisesRegex(PauliExtractionError, "coordinates"):
            extract_pauli(graph, flow=PackedFlow(packed.layers, packed.corrections, (1, 1)))

    def test_batched_pauli_supports_and_edge_parity_across_blocks(self):
        vertices = tuple(3 * i + 2 for i in range(73))
        positions = dict(zip(vertices, range(len(vertices))))
        rng = random.Random(315)
        edges = tuple((u, v) for u, v in itertools.combinations(vertices, 2) if rng.random() < 0.08)
        # The final byte, vertex 72, and the 512-string block boundary are all used.
        members = [{v for v in vertices if rng.random() < 0.27} for _ in range(1031)]
        masks = [sum(1 << positions[v] for v in subset) for subset in members]
        neighbours = {v: set() for v in vertices}
        for u, v in edges:
            neighbours[u].add(v)
            neighbours[v].add(u)
        adjacency = [sum(1 << positions[u] for u in neighbours[v]) for v in vertices]
        outputs = vertices[::-8]  # Includes the last packed bit and spans two bytes.
        output_positions = [positions[v] for v in outputs]
        parities, supports = _pauli_supports(masks, positions, edges, output_positions, adjacency)
        expected = [sum(u in subset and v in subset for u, v in edges) % 2 for subset in members]
        self.assertEqual([(parities >> i) & 1 for i in range(len(members))], expected)
        for subset, (x, z) in zip(members, supports, strict=True):
            self.assertEqual([bool(x & (1 << q)) for q in range(len(outputs))],
                             [v in subset for v in outputs])
            self.assertEqual([(z >> q) & 1 for q in range(len(outputs))],
                             [len(subset & neighbours[v]) % 2 for v in outputs])
        self.assertEqual(_pauli_supports([], positions, edges, output_positions, adjacency), (0, []))
        self.assertEqual(_pauli_supports(masks, positions, (), output_positions, [0] * len(vertices)),
                         (0, [(x, 0) for x, _ in supports]))

    def test_domain_errors_and_exact_angles(self):
        tiny = Fraction(1, 2**60)
        circuit = Circuit(1)
        circuit.add_gate("ZPhase", 0, phase=tiny)
        graph = circuit.to_graph()
        simplify.to_graph_like(graph)
        self.assertTrue(any(r.angle in (tiny, 2 - tiny) for r in extract_pauli(graph).rotations))
        no_flow = open_graph((0, 0), (), (0,), (1,))
        with self.assertRaisesRegex(PauliExtractionError, "no Pauli flow"):
            extract_pauli(no_flow)
        with self.assertRaisesRegex(PauliExtractionError, "at least as many outputs"):
            extract_pauli(open_graph((0, 0), (), (0, 1), (1,)))
        graph = circuit.to_graph()
        simplify.to_graph_like(graph)
        spider = next(v for v in graph.vertices() if graph.type(v) == VertexType.Z)
        graph.set_phase(spider, new_var("a", False))
        with self.assertRaisesRegex(PauliExtractionError, "non-symbolic"):
            extract_pauli(graph)
        graph.set_phase(spider, 0)
        graph.set_ground(spider, True)
        with self.assertRaisesRegex(PauliExtractionError, "grounds"):
            extract_pauli(graph)

    def test_input_spiders_must_be_distinct(self):
        graph = open_graph((0, 0), (), (0, 0), (0, 1))
        with self.assertRaisesRegex(PauliExtractionError, "inputs must be distinct"):
            extract_pauli(graph)


if __name__ == "__main__":
    unittest.main()
