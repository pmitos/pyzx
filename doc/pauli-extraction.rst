Pauli-flow circuit extraction
=============================

``pyzx.extract_pauli`` follows the decomposition into a Clifford isometry
and Pauli rotations in Will Simmons,
`Relating Measurement Patterns to Circuits via Pauli Flow
<https://doi.org/10.4204/EPTCS.343.4>`_ (2021), Lemma C.2 and Theorem C.12.
It returns a :class:`~pyzx.pauli_extract.PauliCircuit` containing a Clifford
map and ordered rotations about Pauli tensors. Extraction preserves this
representation without synthesising elementary gates.
``pyzx.extract_circuit_pauli`` is an equivalent entry point returning the same
type. Both are separate from the frontier-based
:func:`pyzx.extract.extract_circuit`, which returns an ordinary circuit.

Graph inputs
------------

The input must be a graph-like diagram: Z-spiders joined by Hadamard edges,
with degree-one input/output boundary vertices. There must be at least as
many outputs as inputs. Ground vertices, symbolic phases, self-loops and parallel
edges are rejected. The graph is not modified. Input/output order, boundary
Hadamards and output phases are preserved, including direct input-output wires
and multiple outputs attached to a shared spider.
The extracted map agrees up to a nonzero global scalar, which is not tracked.
Extra outputs represent prepared qubits; no wires beyond the output register
are added. Patterns with no inputs are supported as state preparations.

.. code-block:: python

    import pyzx as zx

    g = circuit.to_graph()
    zx.to_graph_like(g)
    result = zx.extract_pauli(g)

A measured Z-spider with phase ``a`` represents an XY measurement at angle
``-a`` in Simmons's conventions. Exact Clifford angles are interpreted as
signed X/Y measurements by default. This agrees with the labels used by
:func:`pyzx.flow.pauli_flow`; rational angles are never rounded. Use
``infer_pauli=False`` to keep all measured spiders as XY and use gflow instead.
The extractor takes a ZX diagram. Other measurement planes can appear in
the diagram through ZX encodings such as phase gadgets.

Reusing a flow witness
----------------------

.. code-block:: python

    from pyzx.flow import pauli_flow

    flow = pauli_flow(g, packed=True)
    if flow is None:
        raise ValueError("No Pauli flow")
    result = zx.extract_pauli(g, flow=flow)

A supplied ``flow`` is assumed to be a valid, focused, forward
witness for the same graph and measurement labels. The extractor accepts either
:class:`~pyzx.flow.PackedFlow` or the ordinary ``(layers, corrections)`` tuple.
Packed correction masks from either cubic finder are used directly. The
extractor checks the witness structure. The caller is responsible for the Pauli-flow conditions,
including focusing and precedence. Reversed flows and results obtained with
``layers_only=True`` are not extraction witnesses.

With ``flow=None`` (the default), the extractor calls
:func:`pyzx.flow.pauli_flow`. With ``infer_pauli=False`` it calls
:func:`pyzx.flow.gflow` instead. Both calls request ``packed=True``. Also pass
``infer_pauli=False`` when supplying
a gflow witness.

Focused sets, stabilizers and the Clifford tableau
--------------------------------------------------

Use any of these functions independently. They accept the same graph,
``flow`` and ``infer_pauli`` arguments as ``extract_pauli``. Passing a witness
lets several queries share one flow solve.

.. code-block:: python

    basis = zx.focused_sets(g, flow=flow)
    stabilizers = zx.extract_stabilizers(g, flow=flow)
    tableau = zx.extract_clifford(g, flow=flow)

* ``focused_sets`` returns a tuple of frozensets of original spider IDs.
  They form a basis of :math:`\ker M` under symmetric difference. This
  preserves the internal supports without computing any output strings.
* ``extract_stabilizers`` computes only the signed output stabilizers.
  The result is a uint8 array with one generator per row, in output wire
  order, with X bits followed by Z bits and the negative sign bit.
* ``extract_clifford`` returns the same :class:`~pyzx.tableau.CliffordTableau`
  as ``extract_pauli(g, flow=flow).clifford`` without building the rotations.
  For :math:`n` inputs and :math:`m` outputs, the stabilizers are exactly
  ``tableau.matrix[2*n:]``, with shape :math:`(m-n,2m+1)`.

These rows describe the **residual Clifford isometry**. The extractor sets
XY measurement angles to zero and retains signed Pauli measurements. Output
spider phases are always separate rotations, including Clifford phases. For
example, an isolated zero-phase output spider :math:`o` with a simple boundary
edge gives the focused set :math:`\{o\}` and the row ``[1, 0, 0]`` for
:math:`+X`. Giving the spider phase :math:`\pi/2` leaves that residual row
unchanged, while the full state is stabilized by :math:`+Y`.

With distinct output spiders the basis and the stabilizer rows correspond
in order. If several output wires share one spider, the graph kernel counts
that spider once. Each additional wire contributes a further stabilizer
for the copied output. The auxiliary vertices used to separate those wires
are absent from the returned focused sets.

Reusing a packed basis
~~~~~~~~~~~~~~~~~~~~~~

If you need the focused sets as well as their signed boundaries, request
integer masks and pass them back with ``basis=``.

.. code-block:: python

    flow = zx.flow.pauli_flow(g, packed=True)
    if flow is None:
        raise ValueError("No Pauli flow")
    basis = zx.focused_sets(g, flow=flow, packed=True)

    # The basis alone suffices for signed stabilizers.
    stabilizers = zx.extract_stabilizers(g, basis=basis)

    # Logical images and rotations also need the flow corrections.
    tableau = zx.extract_clifford(g, flow=flow, basis=basis)
    result = zx.extract_pauli(g, flow=flow, basis=basis)

The result is a :class:`~pyzx.pauli_extract.PackedFocusedSets` with one
integer mask per generator. Bit ``i`` of ``basis.masks[j]`` corresponds to
``basis.vertices[i]`` in graph spider order, the same order used by the
cubic flow finder. XOR of two masks gives their symmetric difference.
An empty kernel has ``basis.masks == ()``.

All extraction entry points accept this packed basis. They reuse its
generators in the supplied order and restore any shared-output stabilizers
internally. The usual path uses the integers directly. A different vertex
order requires reindexing. Passing only ``basis`` to ``extract_stabilizers``
skips flow finding entirely. For a single full extraction, just call
``extract_pauli``, which already keeps its intermediate masks packed.

As with a supplied flow, use a valid basis for the same graph and measurement
labels, including the same ``infer_pauli`` setting. The extractor checks the
coordinates, number of masks and allowed bits. The caller is responsible
for independence and membership in the flow-demand kernel.

Intermediate representation
---------------------------

.. code-block:: python

    result = zx.extract_pauli(g, flow=flow)
    clifford = result.clifford
    rotations = result.rotations
    assert isinstance(result, zx.PauliCircuit)

``result.clifford`` is a :class:`~pyzx.tableau.CliffordTableau`, using the
same representation and synthesis as the standalone :doc:`tableaux` API.
Its ``matrix`` is a copy of the signed binary tableau, with shape
``(n_inputs + n_outputs, 2*n_outputs + 1)``. Rows are the logical X images,
logical Z images, then one independent output stabilizer per extra output.
Columns are ``[x_0, ..., x_(m-1), z_0, ..., z_(m-1), r]``; ``r=1`` means a
negative Pauli and ``(x,z)=(1,1)`` means Y. Wire zero is the leftmost tensor
factor. This binary matrix describes the generators, rather than a dense
operator.

The logical images satisfy ``X'_q C = C X_q`` and ``Z'_q C = C Z_q``;
output stabilizers satisfy ``S C = C``. Together they specify the Clifford
isometry up to global phase, without choosing a unitary completion.
``clifford.n_inputs`` and ``clifford.n_outputs`` give its dimensions;
``result.n_qubits`` denotes the output register size. A state preparation
has no logical images and is specified entirely by its output stabilizers.

Each rotation is a :class:`~pyzx.circuit.PauliExponential` gate representing
``exp(-i*pi*angle*P/2)``. Its ``pauli`` attribute contains one ``X``, ``Y`` or
``Z`` per entry in ``targets``, and ``angle`` is in units of pi.
Extracted targets are in increasing output-wire order. Identity factors are
omitted, and the sign of the extraction string is absorbed into the angle.
For example, the signed tensor ``-XIYZ`` at angle ``a`` becomes
``PauliExponential("XYZ", -a, 0, 2, 3)``. Rotations with empty support contribute
only to the omitted global scalar and are skipped.
They can be added directly to an ordinary :class:`~pyzx.circuit.Circuit`.
Simmons uses a positive imaginary exponent for XY measurements, so the
extractor negates the XY measurement angle before reducing it modulo two.

Apply the Clifford first, followed by rotations in tuple order.
``rotation_vertices`` is an aligned tuple of source vertices, with ``None``
for rotations from output phases. For example, iterate over
``zip(result.rotations, result.rotation_vertices)`` to trace each gate.
``flow_layers`` is stored output-first, with
outputs in its first tuple, independently of the numbering in the supplied
PyZX witness. The capped ``PauliCircuit.to_matrix()`` is a verification helper.
``PauliCircuit.to_matrix()`` constructs the Clifford matrix from its tableau
and applies each rotation using the sine/cosine formula for a Pauli exponential.
This verification code remains private to extraction; it does not call
``CliffordTableau.to_circuit()`` or expand rotations into elementary gates.
Extraction and gate synthesis do not construct dense matrices.

Rotation dependencies and commuting layers
-------------------------------------------

Use ``result.dependencies`` to inspect the Pauli dependency DAG. Entry
``dependencies[j]`` lists, in increasing order, every earlier index ``i`` whose
Pauli string anticommutes with that of rotation ``j``. The edge goes from
``i`` to ``j``. Indices refer to ``result.rotations``, including output phases.
The test uses the Pauli generators alone, so it works for symbolic angles
and does not simplify special angles such as zero.

.. code-block:: python

    dependencies = result.dependencies
    for j, earlier in enumerate(dependencies):
        print(j, result.rotations[j], earlier)

    for layer in result.commuting_layers():
        print([result.rotations[i] for i in layer])

Two strings anticommute when they have different nonidentity axes on an
odd number of shared wires. The extractor computes this parity on demand
using packed X and Z components. The same calculation works on a
``PauliCircuit`` constructed without a flow witness.

For two extracted XY rotations with source vertices :math:`u` before
:math:`v`, the edge is equivalent to :math:`v \in p(u)`, where :math:`p`
is the focused correction function. This is the corresponding entry of the
order-demand product :math:`NC`. Computing from the strings avoids retaining
the flow witness and also covers output phases.

For example, the strings ``XI, ZI, XI, IY`` give dependencies
``((), (0,), (1,), ())`` and layers ``((0, 3), (1,), (2,))``. Rotations 0
and 2 commute, but the path through 1 fixes their relative order. Rotation
3 can move to the first layer.

Unlike the output-first ``flow_layers``, ``commuting_layers()`` gives rotation
indices in execution order. Each rotation goes in the earliest layer after
all its predecessors. The original order within a layer is stable, and the
rotations in that layer may be reordered freely. They can share wires,
so a layer need not be executable in parallel on a device.

Neither query runs during extraction or synthesis. The dependency tuple can
have quadratically many entries, so keep it for repeated queries. Both APIs
read the current gates on each call. If only layers are needed,
``commuting_layers()`` streams the predecessor masks without materialising
the edge list.

Optional elementary-gate conversion
-----------------------------------

.. code-block:: python

    circuit = result.to_circuit()

This explicit reference conversion calls ``CliffordTableau.to_circuit()``
for Aaronson-Gottesman synthesis, then calls
``to_basic_gates()`` on each Pauli exponential, using local basis changes and
CNOT ladders.
For an isometry, it first completes the tableau to a Clifford unitary, with
the extra X images given by the output stabilizers. Extra wires are prepared
in :math:`|+\rangle` using :class:`~pyzx.circuit.gates.InitAncilla` gates.
The returned ``Circuit.qubits`` counts the input wires; the initialization
gates add wires numbered from ``n_inputs`` through ``n_outputs - 1``.
It does not optimize across exponentials. Retain ``result.clifford`` and
``result.rotations`` to pass the structured computation to a joint Pauli
synthesizer instead.

``circuit.to_qasm(version=2)`` and ``circuit.to_qasm(version=3)`` declare
the full output register and prepare each added wire with a reset followed
by a Hadamard. The first ``n_inputs`` wires carry the original inputs.

Implementation
--------------

The extractor uses the same focused corrections for the Pauli rotations and
the Clifford tableau. For the residual Clifford map it sets XY angles to zero
and keeps the signed X and Y measurements. Shared output spiders are separated
internally and the flow witness is extended to cover the added vertices.

Focusing a singleton
~~~~~~~~~~~~~~~~~~~~~

Let :math:`p(v)` denote the correction set of a measured vertex and let
:math:`C` have these sets as its binary columns. For the supported labels
the `Mitosek–Backens flow-demand matrix
<https://doi.org/10.1088/1751-8121/ae2999>`_ satisfies :math:`MC=I` for a
focused witness. The demand of a singleton :math:`u` consists of its measured
neighbours, plus :math:`u` itself if it is Y-measured. This rule also defines
the demand on an input, whose column is normally omitted from :math:`M`.

.. math::

   D(u) &= (N(u) \setminus O) \mathbin{\triangle}
           (\{u\} \cap Y_{\rm meas}), \\
   F(u) &= \{u\} \mathbin{\triangle}
           \mathop{\triangle}_{v \in D(u)} p(v).

Each symmetric difference with :math:`p(v)` cancels exactly one demand.
The resulting generator sets give the tableau in row order.

* **Logical X.** Use :math:`F(i)` for input :math:`i`. This focuses the
  initial correction :math:`\{i\}` of Simmons's virtual input extension
  (Definition C.3 and Lemmas C.4–C.5) without adding a vertex.
* **Logical Z.** Use :math:`p(i)` for a measured input. An input that is
  also an output passes Z straight through to that output wire.
* **Free stabilizers.** On non-inputs, focusing acts as :math:`I+CM`.
  This projects onto :math:`\ker M` along :math:`\operatorname{im} C`.
  Focusing unit vectors complementary to the columns of :math:`C` therefore
  gives a basis of :math:`|O|-|I|` focused sets (Simmons, Lemmas C.6–C.8).

The cubic finder uses only pivot coordinates in its corrections, so the
unused non-input coordinates give this complement directly. If a supplied
witness uses more coordinates, the extractor reduces the packed columns of
:math:`C` to identify pivot rows and takes the remaining coordinates.
Different witnesses can give different logical representatives and stabilizer
bases for the same Clifford isometry.

Signed output strings
~~~~~~~~~~~~~~~~~~~~~

For a rotation use :math:`S=p(v)` as in Simmons's Lemma C.2. For a tableau row
use the corresponding set above. The output X and Z supports are
:math:`S\cap O` and :math:`\operatorname{Odd}(S)\cap O`. A single packed
transpose gives each vertex's membership across all strings. XORing the
membership vectors of an output's neighbours gives its Z support. ANDing the
two endpoint vectors of each edge and XORing over edges gives all induced-edge
parities.

Let :math:`D_-` contain the negative X and Y measurements. Before boundary
Hadamards, the sign exponent for these labels is

.. math::

   |E(G[S])| +
   \frac{|S\cap Y_{\rm meas}| +
         |S\cap\operatorname{Odd}(S)\cap O|}{2}
   + |S\cap D_-| \pmod 2.

The numerator counts all local Y factors. Only measured sites in :math:`S`
absorb an X or Y. In particular, the bare Z at a logical Z target is left
unprojected in Simmons's Eq. (35). Even a negative input measurement contributes
no sign there, whereas it does contribute to that input's logical X image.

The packed extraction core uses :math:`O(N^3)` bit work and :math:`O(N^2)`
stored bits, in addition to the output and exact-angle arithmetic.
Optional gate synthesis is a separate step: the standalone tableau synthesizer
produces the Clifford gates, and local basis changes and CNOT ladders produce
the Pauli rotations. There is no claim that this strategy reduces gate count or is
uniformly faster than frontier-based extraction.

API
---

.. automodule:: pyzx.pauli_extract
   :members:
