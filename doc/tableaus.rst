Binary Clifford tableaux
========================

``CliffordTableau`` provides three things: construction from a signed binary
matrix, basic validity checks, and reference synthesis to a circuit. It is
available from ``pyzx.tableau`` or as ``pyzx.CliffordTableau``. No dependencies
are added to PyZX.

Matrix convention
-----------------

For ``n`` inputs and ``m`` outputs, the matrix has shape
``(n + m, 2*m + 1)``, with ``0 <= n <= m``. Its rows are, in order:

* ``n`` logical X images satisfying ``X'_q C = C X_q``;
* ``n`` logical Z images satisfying ``Z'_q C = C Z_q``;
* ``m - n`` independent output stabilizers satisfying ``S C = C``.

Each row is ``[x_0, ..., x_(m-1), z_0, ..., z_(m-1), r]``. The pairs
``(x, z)`` encode I=(0,0), X=(1,0), Z=(0,1), Y=(1,1); ``r=1`` negates the
Hermitian Pauli tensor. Wire zero is the leftmost tensor factor. These data
specify the isometry up to global phase. A unitary has ``n=m``; a state
preparation has ``n=0``. The empty identity has matrix shape ``(0, 1)``.

The constructor accepts nested sequences or a NumPy array of integer or
boolean 0/1 entries, checks the dimensions and canonical commutation
relations, and checks output-stabilizer independence. Invalid data raise
``ValueError``. The dimensions are inferred from the shape. Storage and
synthesis use packed Python integers, with no fixed machine-word limit.
``matrix`` returns a fresh NumPy uint8 copy; modifying it does not modify the
validated object. To change data, construct another tableau from a new matrix.

Example: a one-input, two-output encoder
----------------------------------------

.. code-block:: python

    import pyzx as zx

    tableau = zx.CliffordTableau([
        [1, 1, 0, 0, 0],  # X image: +XX
        [0, 0, 1, 0, 0],  # Z image: +ZI
        [0, 0, 1, 1, 0],  # Output stabilizer: +ZZ
    ])
    assert (tableau.n_inputs, tableau.n_outputs) == (1, 2)
    print(tableau.matrix)
    circuit = tableau.to_circuit()

This encoder sends ket 0 to ket 00 and ket 1 to ket 11. The returned circuit
has one open input (``circuit.qubits == 1``) and begins with ``InitAncilla``
preparing the extra wire in ket plus. The following unitary implements the
specified encoder. PyZX graph matrices can include a nonzero global scalar.

Synthesis method and reference
------------------------------

Unitary synthesis uses Aaronson-Gottesman tableau elimination [1]_, following
the step order of Qiskit's ``synth_clifford_ag`` reference implementation [2]_.
The same elimination is used for one qubit; no separate optimal-synthesis
shortcut is included. For each wire, the procedure exposes an X pivot,
clears the other X-image components, then clears the Z image. After the binary
tableau reaches identity, X/Z gates correct the sign bits. Reversing and
adjointing the recorded gates gives the requested Clifford circuit.

For an isometry, a separate symplectic-basis completion first takes the output
stabilizers as extra X images. Binary Gaussian elimination finds their missing
Z partners, and adding earlier extra X rows makes those partners commute.
Their signs are arbitrary and chosen positive. Initializing the extra inputs
in ket plus then restricts the completed unitary to the specified isometry.

This is reference synthesis, without gate-count, depth, connectivity or
completion optimization. It uses no dense operator matrices. SWAP gates can
be expanded into CNOTs using the existing ``Circuit.to_basic_gates()`` method.

.. [1] Scott Aaronson and Daniel Gottesman, *Improved Simulation of Stabilizer
   Circuits*, Phys. Rev. A 70, 052328 (2004).
   https://arxiv.org/abs/quant-ph/0406196

.. [2] Qiskit, ``clifford_decompose_ag.py`` (Apache-2.0).
   https://github.com/Qiskit/qiskit/blob/stable/2.6/qiskit/synthesis/clifford/clifford_decompose_ag.py
