# Copyright (C) 2026 - Piotr Bartosz Mitosek
# Licensed under the Apache License, Version 2.0. See LICENSE for details.

"""Pauli-flow circuit extraction following Simmons, arXiv:2109.05654.

Lemma C.2 gives output Pauli strings for the planar rotations. Theorem C.12
separates those rotations from a residual Clifford map. Here that map is
reconstructed by projecting its Choi stabilizers, with packed row supports
and incidence columns. A supplied witness is assumed to be valid focused flow.
Both extraction entry points return a PauliCircuit; elementary-gate synthesis
is an explicit, optional conversion through PauliCircuit.to_circuit().

Extraction does not construct dense matrices. The domain includes Clifford
isometries, rational angles and no discarded qubits. Results agree
up to a nonzero global scalar. The existing frontier extractor is separate.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

import numpy as np

from .circuit import Circuit, PauliExponential
from .flow import PackedFlow, gflow, pauli_flow
from .graph.base import BaseGraph
from .symbolic import Poly
from .tableau import CliffordTableau
from .utils import EdgeType, VertexType

__all__ = ["PauliExponential", "PauliCircuit", "PauliExtractionError",
           "extract_pauli", "extract_circuit_pauli"]

Flow = tuple[dict[Any, int], dict[Any, set[Any]]] | PackedFlow[Any]
_Row = tuple[int, int, int]  # Packed X support, Z support, negative sign bit.


class PauliExtractionError(ValueError):
    """Invalid diagram, invalid witness, absent flow or unsupported domain."""


def _bits(value: int) -> Iterator[int]:
    while value:
        bit = value & -value
        yield bit.bit_length() - 1
        value ^= bit


def _phase(value: Fraction | int | float) -> Fraction:
    if isinstance(value, Poly):
        raise PauliExtractionError("Pauli extraction requires rational, non-symbolic phases")
    return Fraction(value) % 2


@dataclass(frozen=True, slots=True)
class _Measurement:
    """A graph-derived XY measurement or a signed X/Y eigenstate."""

    label: Literal["XY", "X", "Y"]
    angle: Fraction = Fraction(0)


@dataclass(frozen=True, slots=True)
class _ExtractionGraph:
    """Graph data and boundary corrections used during extraction."""

    vertices: tuple[Any, ...]
    edges: tuple[tuple[Any, Any], ...]
    inputs: tuple[Any, ...]
    outputs: tuple[Any, ...]
    measurements: dict[Any, _Measurement]
    input_hadamards: tuple[int, ...]
    output_hadamards: tuple[int, ...]
    output_phases: tuple[Fraction, ...]
    direct_wires: tuple[Any, ...]
    output_copies: tuple[tuple[Any, Any, Any], ...]

    @classmethod
    def from_graph(cls, graph: BaseGraph, *, infer_pauli: bool = True) -> _ExtractionGraph:
        """Read a graph-like ZX diagram without mutating or simplifying it.

        A measured Z-spider of phase a represents the XY measurement at -a.
        Clifford angles can be inferred as signed X/Y measurements. Direct
        input-output wires and shared boundary spiders are supported. Shared
        outputs are separated internally by identity-wire measurement gadgets.
        """
        if graph.is_hybrid() or graph.scalar.is_zero:
            raise PauliExtractionError("cannot extract a graph with grounds or a zero scalar")
        ins, outs = tuple(graph.inputs()), tuple(graph.outputs())
        boundaries = set(ins) | set(outs)
        if len(set(ins)) != len(ins) or len(set(outs)) != len(outs) or set(ins) & set(outs):
            raise PauliExtractionError("input/output boundary vertices must be distinct")
        vertices = tuple(graph.vertices())
        if boundaries != {v for v in vertices if graph.type(v) == VertexType.BOUNDARY}:
            raise PauliExtractionError("every boundary must be designated as an input or output")
        if any(graph.type(v) not in (VertexType.Z, VertexType.BOUNDARY) for v in vertices):
            raise PauliExtractionError("expected a graph-like diagram; run to_graph_like first")
        neighbors = {v: tuple(graph.neighbors(v)) for v in vertices}
        if any(graph.vertex_degree(b) != 1 or graph.phase(b) != 0 for b in boundaries):
            raise PauliExtractionError("boundary vertices must have degree one and phase zero")
        edges, seen = [], set()
        positions = {v: i for i, v in enumerate(vertices)}
        for e in graph.edges():
            u, v = graph.edge_st(e)
            key = tuple(sorted((positions[u], positions[v])))
            if u == v or key in seen:
                raise PauliExtractionError("expected a simple graph without parallel edges")
            seen.add(key)
            if u not in boundaries and v not in boundaries:
                if graph.edge_type(e) != EdgeType.HADAMARD:
                    raise PauliExtractionError("spiders must be connected by Hadamard edges")
                edges.append((u, v))
            elif graph.edge_type(e) not in (EdgeType.SIMPLE, EdgeType.HADAMARD):
                raise PauliExtractionError("unsupported boundary edge type")
        direct = []
        aliases = {}
        for b in ins:
            neighbor = neighbors[b][0]
            if neighbor in boundaries:
                if neighbor not in outs:
                    raise PauliExtractionError("a direct wire must connect an input to an output")
                aliases[neighbor] = b
                direct.append(b)
        for b in outs:
            if neighbors[b][0] in boundaries and b not in aliases:
                raise PauliExtractionError("a direct wire must connect an input to an output")
        def vertex(b: Any) -> Any:
            return aliases[b] if b in aliases else b if b in direct else neighbors[b][0]
        pattern_vertices = [v for v in vertices if v not in boundaries] + direct
        pattern_inputs = tuple(vertex(b) for b in ins)
        if len(set(pattern_inputs)) != len(pattern_inputs):
            raise PauliExtractionError("inputs must be distinct vertices")
        pattern_outputs = tuple(vertex(b) for b in outs)
        output_set = set(pattern_outputs)
        measurements = {}
        for v in pattern_vertices:
            if v not in output_set:
                phase = graph.phase(v)
                if isinstance(phase, Poly):
                    raise PauliExtractionError("Pauli extraction requires rational, non-symbolic phases")
                angle = _phase(-phase)
                if infer_pauli and angle.denominator <= 2:
                    quarter = int(2 * angle)
                    measurements[v] = _Measurement("Y" if quarter % 2 else "X", Fraction(quarter // 2))
                else:
                    measurements[v] = _Measurement("XY", angle)
        ih = tuple(q for q, b in enumerate(ins) if b not in direct and
                   graph.edge_type(graph.edge(b, neighbors[b][0])) == EdgeType.HADAMARD)
        oh = tuple(q for q, b in enumerate(outs) if
                   graph.edge_type(graph.edge(b, neighbors[b][0])) == EdgeType.HADAMARD)
        phases = []
        output_copies = []
        seen_outputs: set[Any] = set()
        used = set(vertices)
        fresh = 0
        expanded_outputs = []
        for v in pattern_outputs:
            phase = 0 if v in direct else graph.phase(v)
            if isinstance(phase, Poly):
                raise PauliExtractionError("Pauli extraction requires rational, non-symbolic phases")
            if v in seen_outputs:
                # Two Hadamard edges through an X-measured vertex insert an
                # identity wire, separating shared output spiders. Its phase
                # is applied only on the first output carrying the old vertex.
                added = []
                for _ in range(2):
                    while fresh in used:
                        fresh += 1
                    added.append(fresh)
                    used.add(fresh)
                a, out = added
                pattern_vertices.extend(added)
                edges.extend(((v, a), (a, out)))
                measurements[a] = _Measurement("X" if infer_pauli else "XY")
                expanded_outputs.append(out)
                phases.append(Fraction(0))
                output_copies.append((v, a, out))
            else:
                seen_outputs.add(v)
                expanded_outputs.append(v)
                phases.append(_phase(phase))
        return cls(tuple(pattern_vertices), tuple(edges), pattern_inputs, tuple(expanded_outputs),
                   measurements, ih, oh, tuple(phases), tuple(direct), tuple(output_copies))

def _adjacency(pattern: _ExtractionGraph) -> tuple[dict[Any, int], list[int]]:
    positions = {v: i for i, v in enumerate(pattern.vertices)}
    adjacency = [0] * len(positions)
    for u, v in pattern.edges:
        adjacency[positions[u]] |= 1 << positions[v]
        adjacency[positions[v]] |= 1 << positions[u]
    return positions, adjacency


def _rotation_supports(
    masks: list[int], positions: dict[Any, int], edges: tuple[tuple[Any, Any], ...],
    outputs: list[int], adjacency: list[int],
) -> tuple[int, list[tuple[int, int]]]:
    """Batch the induced-edge parities and output X/Z supports of the masks."""
    if not masks:
        return 0, []

    n = len(positions)
    width = (n + 7) // 8
    rows = np.empty((n, (len(masks) + 7) // 8), dtype=np.uint8)
    # Transpose with bounded temporary storage. The full transpose stays packed.
    block_size = 512  # Rotations per block, a multiple of eight.
    for first in range(0, len(masks), block_size):
        block = masks[first:first + block_size]
        data = b"".join(mask.to_bytes(width, "little") for mask in block)
        cols = np.frombuffer(data, dtype=np.uint8).reshape(len(block), width)
        bits = np.unpackbits(cols, axis=1, count=n, bitorder="little")
        packed = np.packbits(bits.T, axis=1, bitorder="little")
        rows[:, first // 8:first // 8 + packed.shape[1]] = packed

    membership = [int.from_bytes(row, "little") for row in rows]
    parities = 0
    for u, v in edges:
        parities ^= membership[positions[u]] & membership[positions[v]]
    if not outputs:
        return parities, [(0, 0)] * len(masks)

    # Keep one bit per rotation while computing the two supports on each output.
    # X is the output's own membership row, and Z is the XOR of its neighbours.
    z_rows = []
    for i in outputs:
        z = 0
        for neighbour in _bits(adjacency[i]):
            z ^= membership[neighbour]
        z_rows.append(z)
    rotation_bytes = rows.shape[1]
    z_data = b"".join(z.to_bytes(rotation_bytes, "little") for z in z_rows)
    z_bytes = np.frombuffer(z_data, dtype=np.uint8).reshape(len(outputs), rotation_bytes)
    output_rows = np.stack((rows[outputs], z_bytes))
    output_bits = np.unpackbits(output_rows, axis=2, count=len(masks), bitorder="little")
    packed_supports = np.packbits(output_bits.transpose(2, 0, 1), axis=2, bitorder="little")
    supports = [(int.from_bytes(x, "little"), int.from_bytes(z, "little"))
                for x, z in packed_supports]
    return parities, supports


def _dense_limit(n: int, limit: int) -> None:
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0 or n > limit:
        raise ValueError(f"dense verification of {n} qubits exceeds max_qubits={limit}")


def _pauli_matrix(row: np.ndarray) -> np.ndarray:
    """Dense verification of one signed binary row, with wire zero leftmost."""
    n = len(row) // 2
    matrices = (
        np.eye(2),
        np.array([[0, 1], [1, 0]]),
        np.diag([1, -1]),
        np.array([[0, -1j], [1j, 0]]),
    )
    result = np.array([[-1 if row[-1] else 1]], dtype=complex)
    for x, z in zip(row[:n], row[n:2*n]):
        result = np.kron(result, matrices[int(x) + 2 * int(z)])
    return result


def _clifford_matrix(clifford: CliffordTableau, max_qubits: int) -> np.ndarray:
    """Choose an isometry's global phase directly, without circuit synthesis."""
    n, m = clifford.n_inputs, clifford.n_outputs
    _dense_limit(m, max_qubits)
    dim = 1 << m
    matrices = [_pauli_matrix(row) for row in clifford.matrix]
    xs, zs = matrices[:n], matrices[n:]
    for seed in range(dim):
        zero = np.eye(dim, dtype=complex)[:, seed]
        for z in zs:
            zero = (zero + z @ zero) / 2
        norm = np.linalg.norm(zero)
        if norm > 1e-10:
            zero /= norm
            break
    else:
        raise PauliExtractionError("inconsistent Clifford stabilizers")
    columns = []
    for basis in range(1 << n):
        column = zero.copy()
        for q, x in enumerate(xs):
            if basis & (1 << (n - 1 - q)):
                column = x @ column
        columns.append(column)
    return np.column_stack(columns)


@dataclass(frozen=True, eq=False)
class PauliCircuit:
    """An extracted Clifford tableau and ordered Pauli exponentials.

    Apply ``clifford`` first, then ``rotations`` in tuple/time order. Extraction
    preserves this representation without constructing elementary gates.
    ``clifford`` is a :class:`~pyzx.tableau.CliffordTableau`.
    ``rotations`` contains :class:`~pyzx.circuit.PauliExponential` gates.
    ``rotation_vertices`` records their source vertices, with ``None`` for
    output-phase rotations. ``flow_layers`` retains the witness's output-first
    partial order. Call ``to_circuit()`` explicitly for a basic gate
    decomposition. Extra output wires are
    prepared in ket plus; no wires beyond the output register are added.
    """

    clifford: CliffordTableau
    rotations: tuple[PauliExponential, ...]
    inputs: tuple[int, ...] = ()
    outputs: tuple[int, ...] = ()
    flow_layers: tuple[tuple[int, ...], ...] = ()
    rotation_vertices: tuple[int | None, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "rotations", tuple(self.rotations))
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "flow_layers", tuple(tuple(layer) for layer in self.flow_layers))
        object.__setattr__(self, "rotation_vertices",
                           tuple(self.rotation_vertices) or (None,) * len(self.rotations))
        if len(self.rotation_vertices) != len(self.rotations):
            raise ValueError("rotation vertices must align with rotations")
        if any(q >= self.n_qubits for r in self.rotations for q in r.targets):
            raise ValueError("rotation targets exceed the Clifford output register")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PauliCircuit):
            return NotImplemented
        return (
            np.array_equal(self.clifford.matrix, other.clifford.matrix)
            and (self.rotations, self.inputs, self.outputs, self.flow_layers, self.rotation_vertices)
            == (other.rotations, other.inputs, other.outputs, other.flow_layers, other.rotation_vertices)
        )

    @property
    def n_qubits(self) -> int:
        """Size of the output register."""
        return self.clifford.n_outputs

    @property
    def n_inputs(self) -> int:
        return self.clifford.n_inputs

    @property
    def n_outputs(self) -> int:
        return self.clifford.n_outputs

    def to_circuit(self) -> Circuit:
        """Explicitly convert to elementary gates, up to a global scalar.

        This reference conversion synthesises the Clifford map and each
        Pauli exponential independently, using local basis changes and CNOT
        ladders. It does not optimize across exponentials.
        """
        circuit = self.clifford.to_circuit()
        for rotation in self.rotations:
            circuit.gates.extend(rotation.to_basic_gates())
        return circuit

    def to_matrix(self, *, max_qubits: int = 8) -> np.ndarray:
        """Evaluate the Clifford map and Pauli rotations directly as matrices."""
        result = _clifford_matrix(self.clifford, max_qubits)
        for rotation in self.rotations:
            angle = rotation.angle
            if isinstance(angle, Poly):
                raise ValueError("bind the Pauli exponential angle before matrix conversion")
            row = np.zeros(2 * self.n_outputs + 1, dtype=np.uint8)
            for q, axis in zip(rotation.targets, rotation.pauli):
                row[q] = axis in "XY"
                row[self.n_outputs + q] = axis in "YZ"
            # The exact exponential has period four in the angle.
            theta = np.pi * float((angle + 2) % 4 - 2) / 2
            result = np.cos(theta) * result - 1j * np.sin(theta) * (
                _pauli_matrix(row) @ result
            )
        return result


def _multiply(a: _Row, b: _Row) -> _Row:
    """Multiply commuting Hermitian packed rows (x,z,negative), exactly."""
    x, z = a[0] ^ b[0], a[1] ^ b[1]
    phase = (
        (a[0] & a[1]).bit_count()
        + (b[0] & b[1]).bit_count()
        - (x & z).bit_count()
        + 2 * (a[1] & b[0]).bit_count()
    )
    if phase & 1:
        raise PauliExtractionError("anticommuting stabilizer row product")
    return x, z, a[2] ^ b[2] ^ ((phase // 2) & 1)


def _flow_layers(pattern: _ExtractionGraph, flow: Flow) -> tuple[tuple[Any, ...], ...]:
    """Check the witness shape and group vertices in output-first order."""
    if isinstance(flow, PackedFlow):
        forward = flow.layers
        correction_vertices = set(flow.corrections)
    else:
        forward, correction_sets = flow
        correction_vertices = set(correction_sets)
    vertices = set(pattern.vertices)
    if set(forward) != vertices or correction_vertices != pattern.measurements.keys():
        raise PauliExtractionError("flow domains do not match the pattern")
    if any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in forward.values()):
        raise PauliExtractionError("flow layers must be nonnegative integers")
    end = max(forward.values(), default=0) + (not pattern.outputs)
    groups: dict[int, list[Any]] = {}
    for v in pattern.vertices:
        groups.setdefault(end - forward[v], []).append(v)
    if set(groups.pop(0, ())) != set(pattern.outputs):
        raise PauliExtractionError("flow outputs must be exactly layer zero")
    allowed = vertices - set(pattern.inputs)
    if isinstance(flow, PackedFlow):
        if len(flow.vertices) != len(vertices) or set(flow.vertices) != vertices:
            raise PauliExtractionError("packed flow coordinates do not match the pattern")
        allowed_mask = sum(1 << i for i, v in enumerate(flow.vertices) if v in allowed)
        for mask in flow.corrections.values():
            if type(mask) is not int or mask <= 0:
                raise PauliExtractionError("packed correction sets must be nonempty bit masks")
            if mask & ~allowed_mask:
                raise PauliExtractionError("correction sets contain an input or an unknown vertex")
    else:
        for members in flow[1].values():
            if not members:
                raise PauliExtractionError("correction sets must be nonempty")
            if not allowed.issuperset(members):
                raise PauliExtractionError("correction sets contain an input or an unknown vertex")
    return (pattern.outputs,) + tuple(tuple(groups[d]) for d in sorted(groups))


def _lift_flow(pattern: _ExtractionGraph, flow: Flow) -> Flow:
    """Add the corrections for internal boundary normalisation."""
    added = {v for _, measured, out in pattern.output_copies for v in (measured, out)}
    original_vertices = set(pattern.vertices) - set(pattern.direct_wires) - added
    original_measured = set(pattern.measurements) - {measured for _, measured, _ in pattern.output_copies}
    forward = flow.layers if isinstance(flow, PackedFlow) else flow[0]
    corrections = flow.corrections if isinstance(flow, PackedFlow) else flow[1]
    if set(forward) != original_vertices or set(corrections) != original_measured:
        raise PauliExtractionError("flow domains do not match the pattern")
    if any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in forward.values()):
        raise PauliExtractionError("flow layers must be nonnegative integers")

    forward = dict(forward)
    last = max(forward.values(), default=0)
    forward.update(dict.fromkeys(pattern.direct_wires, last))
    if pattern.output_copies:
        forward = {v: d + 1 for v, d in forward.items()}
        for _, measured, out in pattern.output_copies:
            forward[measured], forward[out] = last, last + 1

    if isinstance(flow, PackedFlow):
        if len(flow.vertices) != len(original_vertices) or set(flow.vertices) != original_vertices:
            raise PauliExtractionError("packed flow coordinates do not match the pattern")
        limit = 1 << len(flow.vertices)
        if any(type(mask) is not int or not 0 < mask < limit
               for mask in flow.corrections.values()):
            raise PauliExtractionError("invalid packed correction set")
        # Normalisation only appends vertices, keeping existing bits in place.
        vertices = flow.vertices + tuple(v for v in pattern.vertices if v not in original_vertices)
        positions = {v: i for i, v in enumerate(vertices)}
        packed = dict(flow.corrections)
        for root, measured, out in pattern.output_copies:
            root_bit, out_bit = 1 << positions[root], 1 << positions[out]
            for v, mask in packed.items():
                if mask & root_bit:
                    packed[v] = mask | out_bit
            packed[measured] = out_bit
        return PackedFlow(forward, packed, vertices)

    sets = {v: set(members) for v, members in flow[1].items()}
    for root, measured, out in pattern.output_copies:
        for members in sets.values():
            if root in members:
                members.add(out)
        sets[measured] = {out}
    return forward, sets


def _residual_rows(
    pattern: _ExtractionGraph, positions: dict[Any, int], adjacency: list[int],
) -> list[_Row]:
    """Project Choi stabilizers into logical X, logical Z and output rows."""
    g = pattern
    n, q = len(g.vertices), len(g.inputs)
    input_wire = {v: j for j, v in enumerate(g.inputs)}
    rows: list[_Row] = []
    for v in g.vertices:
        i = positions[v]
        x, z = 1 << i, adjacency[i]
        if v in input_wire:
            ref = 1 << (n + input_wire[v])
            rows.extend(((x | ref, z, 0), (0, (1 << i) | ref, 0)))
        else:
            rows.append((x, z, 0))
    physical = (1 << n) - 1
    xs, zs = [0] * n, [0] * n
    for j, row in enumerate(rows):
        for i in _bits(row[0] & physical):
            xs[i] |= 1 << j
        for i in _bits(row[1] & physical):
            zs[i] |= 1 << j
    active = (1 << len(rows)) - 1
    for v, measurement in pattern.measurements.items():
        i = positions[v]
        bit = 1 << i
        label = measurement.label
        anti = (xs[i] ^ zs[i] if label == "Y" else zs[i]) & active
        if not anti:
            raise PauliExtractionError(
                "residual measurement has no pivot; pattern is not an isometry"
            )
        pivot_bit = anti & -anti
        source = rows[pivot_bit.bit_length() - 1]
        active ^= pivot_bit
        targets = anti ^ pivot_bit
        for j in _bits(targets):
            rows[j] = _multiply(rows[j], source)
        # The same source is added to all targets: update each incidence
        # column once with a packed XOR, rather than once per target row.
        for k in _bits(source[0] & physical):
            xs[k] ^= targets
        for k in _bits(source[1] & physical):
            zs[k] ^= targets
        # All live rows now commute with the measured Pauli. Their local
        # factor is I or that Pauli; projection removes it and retains its
        # signed outcome. Dead row bits in the columns are masked by active.
        local = (xs[i] | zs[i]) & active
        negative = int(label != "XY" and measurement.angle == 1)
        for j in _bits(local):
            x, z, sign = rows[j]
            rows[j] = x & ~bit, z & ~bit, sign ^ negative
        xs[i] = zs[i] = 0
    rows = [rows[j] for j in _bits(active)]
    if len(rows) != q + len(g.outputs):
        raise PauliExtractionError("residual Choi state has an unexpected rank")
    for col in range(2 * q):
        component, wire = divmod(col, q)
        bit = 1 << (n + wire)
        pivot = next((j for j in range(col, len(rows)) if rows[j][component] & bit), None)
        if pivot is None:
            raise PauliExtractionError("residual Clifford is not an isometry")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for j in range(len(rows)):
            if j != col and rows[j][component] & bit:
                rows[j] = _multiply(rows[j], rows[col])

    return [
        (sum(1 << j for j, v in enumerate(g.outputs) if x & (1 << positions[v])),
         sum(1 << j for j, v in enumerate(g.outputs) if z & (1 << positions[v])), negative)
        for x, z, negative in rows
    ]


def _hadamard(row: _Row, mask: int) -> _Row:
    x, z, negative = row
    swap = (x ^ z) & mask
    negative ^= (x & z & mask).bit_count() & 1
    return x ^ swap, z ^ swap, negative


def extract_pauli(
    g: BaseGraph, *, flow: Flow | None = None,
    infer_pauli: bool = True,
) -> PauliCircuit:
    """Return a :class:`PauliCircuit` following Simmons's extraction.

    The result retains a Clifford map and ordered Pauli exponentials, without
    synthesising elementary gates. Use :meth:`PauliCircuit.to_circuit` for an
    explicit basic gate decomposition, preparing extra outputs in ket plus.

    A graph input must be graph-like and is left unchanged. With ``flow=None``,
    this calls :func:`pyzx.flow.pauli_flow`. A supplied ``flow`` is assumed to
    be a valid, focused, forward ``(layers, corrections)`` witness for the same
    graph and inferred measurement labels. Both ordinary correction sets and
    :class:`~pyzx.flow.PackedFlow` are accepted. Only the structure is checked.
    Set ``infer_pauli=False`` to keep all measured spiders as XY and use gflow,
    including when supplying a gflow witness. Grounds, fewer outputs than
    inputs and symbolic phases are rejected. Results omit the global scalar.
    """
    if not isinstance(g, BaseGraph):
        raise TypeError("extract_pauli expects a PyZX graph")
    pattern = _ExtractionGraph.from_graph(g, infer_pauli=infer_pauli)
    if len(pattern.inputs) > len(pattern.outputs):
        raise PauliExtractionError("Pauli extraction requires at least as many outputs as inputs")
    if flow is None:
        flow = pauli_flow(g, packed=True) if infer_pauli else gflow(g, packed=True)
        if flow is None:
            raise PauliExtractionError("the graph has no Pauli flow")
    if pattern.direct_wires or pattern.output_copies:
        flow = _lift_flow(pattern, flow)
    positions, adjacency = _adjacency(pattern)
    layers = _flow_layers(pattern, flow)
    if isinstance(flow, PackedFlow):
        correction_masks = flow.corrections
        if flow.vertices != pattern.vertices:
            # External witnesses may use a different vertex ordering.
            bits = tuple(1 << positions[v] for v in flow.vertices)
            correction_masks = {v: sum(bits[i] for i in _bits(mask))
                                for v, mask in correction_masks.items()}
    else:
        correction_masks = {
            v: sum(1 << positions[w] for w in members)
            for v, members in flow[1].items()
            if pattern.measurements[v].label == "XY" and pattern.measurements[v].angle
        }
    output_positions = [positions[v] for v in pattern.outputs]
    rotation_sources = [v for layer in reversed(layers[1:]) for v in layer
                        if pattern.measurements[v].label == "XY" and pattern.measurements[v].angle]
    rotation_masks = [correction_masks[v] for v in rotation_sources]
    edge_parities, output_supports = _rotation_supports(
        rotation_masks, positions, pattern.edges, output_positions, adjacency,
    )
    y_mask = sum(1 << positions[v] for v, m in pattern.measurements.items() if m.label == "Y")
    negative_axes = sum(
        1 << positions[v]
        for v, m in pattern.measurements.items()
        if m.label != "XY" and m.angle == 1
    )
    h_mask = sum(1 << q for q in pattern.output_hadamards)
    rotations: list[tuple[_Row, Fraction, Any]] = []
    for j, (v, s, (x, z)) in enumerate(zip(rotation_sources, rotation_masks, output_supports)):
        measurement = pattern.measurements[v]
        # On measured vertices, focused flow gives e_v XOR (p(v) intersect Y).
        measured_odd = (1 << positions[v]) ^ (s & y_mask)
        y_count = (s & measured_odd).bit_count() + (x & z).bit_count()
        negatives = ((s | measured_odd) & negative_axes).bit_count()
        # Simmons (33)--(35): induced edges, pairs of Ys, absorbed negatives.
        negative = ((edge_parities >> j) + y_count // 2 + negatives) & 1
        rotations.append((_hadamard((x, z, negative), h_mask), _phase(-measurement.angle), v))
    rows = _residual_rows(pattern, positions, adjacency)
    n, m = len(pattern.inputs), len(pattern.outputs)
    for q in pattern.input_hadamards:
        rows[q], rows[n + q] = rows[n + q], rows[q]
    rows = [_hadamard(row, h_mask) for row in rows]
    matrix = np.array([
        [(x >> q) & 1 for q in range(m)] + [(z >> q) & 1 for q in range(m)] + [negative]
        for x, z, negative in rows
    ], dtype=np.uint8).reshape(n + m, 2 * m + 1)
    try:
        clifford = CliffordTableau(matrix)
    except ValueError as exc:
        raise PauliExtractionError(str(exc)) from exc
    for q, angle in enumerate(pattern.output_phases):
        if angle != 0:
            pauli = _hadamard((0, 1 << q, 0), h_mask)
            rotations.append((pauli, angle, None))
    gates = []
    rotation_vertices = []
    for (x, z, negative), angle, vertex in rotations:
        targets = tuple(_bits(x | z))
        if not targets:
            continue  # Identity rotations contribute only to the omitted global scalar.
        axes = "".join("IXZY"[((x >> q) & 1) + 2 * ((z >> q) & 1)] for q in targets)
        gates.append(PauliExponential(axes, -angle if negative else angle, *targets))
        rotation_vertices.append(vertex)
    return PauliCircuit(clifford, tuple(gates), pattern.inputs, pattern.outputs, layers,
                        tuple(rotation_vertices))


def extract_circuit_pauli(
    g: BaseGraph, *, flow: Flow | None = None,
    infer_pauli: bool = True,
) -> PauliCircuit:
    """Return a :class:`PauliCircuit`, as :func:`extract_pauli` does.

    The Clifford map and Pauli exponentials are preserved; no elementary
    gates are synthesised. Call ``result.to_circuit()`` explicitly for a
    basic gate decomposition. See :func:`extract_pauli` for domain, phase
    and witness conventions.
    """
    return extract_pauli(g, flow=flow, infer_pauli=infer_pauli)
