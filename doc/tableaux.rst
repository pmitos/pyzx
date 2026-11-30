Binary Clifford tableaux
========================

``pyzx.CliffordTableau`` validates a signed binary tableau and converts it to a
circuit, including initialisations for isometries and state preparations.

Matrix convention
-----------------

Let ``C`` be the Clifford isometry represented by the tableau, mapping ``n``
input qubits to ``m`` output qubits, with ``0 <= n <= m``. As a complex matrix,
``C`` has shape :math:`2^m \times 2^n` and is normalised by
:math:`C^\dagger C = I`.

The binary tableau has shape ``(n + m, 2*m + 1)``. Its rows are, in order:

* ``n`` logical X images ``X'_q`` satisfying ``X'_q C = C X_q``;
* ``n`` logical Z images ``Z'_q`` satisfying ``Z'_q C = C Z_q``;
* ``m - n`` independent output stabilisers ``S`` satisfying ``S C = C``.

Here ``X_q`` and ``Z_q`` act as X or Z on input wire ``q`` and as identity on
all other input wires. Their images ``X'_q`` and ``Z'_q`` are signed Pauli
tensors on the output wires: applying an input Pauli before ``C`` has the same
effect as applying its image after ``C``. Each stabiliser ``S`` is also a
signed output Pauli tensor; ``S C = C`` means it fixes every encoded output
state.

Together these rows determine the normalised ``C`` up to global phase.
Without normalisation, the equations also allow any nonzero global scalar.
Unitaries have ``n=m`` and no extra output stabilisers. State preparations have
``n=0``: ``C`` is a state vector, specified entirely by its stabilisers.

Each row is ``[x_0, ..., x_(m-1), z_0, ..., z_(m-1), r]``. Pairs ``(x,z)``
encode I=(0,0), X=(1,0), Z=(0,1), Y=(1,1); ``r=1`` negates the Hermitian
Pauli tensor. Wire zero is the leftmost tensor factor.

The constructor accepts integer or boolean 0/1 data and raises ``ValueError``
for invalid dimensions, commutation relations or dependent stabilisers.
Storage uses packed Python integers; ``matrix`` returns a NumPy uint8 copy.

Example: a one-input, two-output encoder
----------------------------------------

.. code-block:: python

    import pyzx as zx

    tableau = zx.CliffordTableau([
        [1, 1, 0, 0, 0],  # X image: +XX
        [0, 0, 1, 0, 0],  # Z image: +ZI
        [0, 0, 1, 1, 0],  # Output stabiliser: +ZZ
    ])
    circuit = tableau.to_circuit()

This maps ket 0 to ket 00 and ket 1 to ket 11. ``circuit.qubits`` counts open
inputs; leading ``InitAncilla`` gates prepare extra wires in ket plus. PyZX
graph matrices can include a nonzero global scalar.

Synthesis
---------

Unitary synthesis uses Aaronson-Gottesman elimination [1]_, following Qiskit's
``synth_clifford_ag`` [2]_: clear the X/Z images, correct signs, then reverse
and adjoint the recorded gates.

For isometries, symplectic-basis completion first takes output stabilisers as
extra X images and finds commuting Z partners by binary Gaussian elimination.
Preparing the extra inputs in ket plus restricts the unitary to the isometry.
Synthesis uses no dense matrices and does not optimise the resulting circuit.

.. [1] Aaronson and Gottesman, *Improved Simulation of Stabilizer Circuits* (2004).
   https://arxiv.org/abs/quant-ph/0406196

.. [2] Qiskit's ``clifford_decompose_ag.py`` (Apache-2.0).
   https://github.com/Qiskit/qiskit/blob/stable/2.6/qiskit/synthesis/clifford/clifford_decompose_ag.py
