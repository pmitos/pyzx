Binary Clifford tableaux
========================

``pyzx.CliffordTableau`` represents a signed binary tableau and converts it to
a circuit with ancilla initialisations for isometries.

Matrix convention
-----------------

Let ``C`` be the Clifford isometry represented by the tableau, mapping ``n`` input qubits to ``m`` output qubits, with ``0 <= n <= m``. As a complex matrix, ``C`` has shape :math:`2^m \times 2^n` and satisfies :math:`C^\dagger C = I`. When ``n=0``, the tableau represents a state.

The binary tableau has shape ``(n + m, 2*m + 1)``. Its rows are, in order:

* ``n`` logical X images ``X'_q`` satisfying :math:`X'_q C = C X_q`,
* ``n`` logical Z images ``Z'_q`` satisfying :math:`Z'_q C = C Z_q`, and
* ``m - n`` independent output stabilisers ``S`` satisfying :math:`S C = C`.

Here ``X_q`` and ``Z_q`` act as X or Z on input wire ``q`` and as identity
on all other input wires. Their images ``X'_q`` and ``Z'_q`` and the stabilisers
``S`` are signed Pauli strings on the output wires.

Together these rows determine the normalised ``C`` up to a global phase.

Each row has the form ``[x_0, ..., x_(m-1), z_0, ..., z_(m-1), r]``. On
wire ``q``, the pair ``(x_q, z_q)`` encodes ``I=(0,0)``, ``X=(1,0)``,
``Z=(0,1)`` or ``Y=(1,1)``. Wire zero is the leftmost tensor factor. The sign
is :math:`(-1)^r`. Internally, rows use packed Python integers.

The constructor takes integer or boolean 0/1 data and checks the matrix
shape, commutation relations and stabiliser independence. Invalid data raise
``ValueError``.

Example
-------

Consider the following tableau with one input and two output qubits:

.. code-block:: python

    import pyzx as zx

    tableau = zx.CliffordTableau([
        [1, 1, 0, 0, 0],  # X image: +XX
        [0, 0, 1, 0, 0],  # Z image: +ZI
        [0, 0, 1, 1, 0],  # Output stabiliser: +ZZ
    ])
    circuit = tableau.to_circuit()

This maps ket 0 to ket 00 and ket 1 to ket 11.

Synthesis
---------

Unitary synthesis uses Aaronson–Gottesman tableau elimination [1]_. It
reduces the tableau to the identity, including sign corrections, then reverses
and adjoints the recorded gates. For isometries, binary Gaussian elimination
finds missing partners to complete the symplectic basis. The extra inputs
are prepared in ket plus. The synthesis does not optimise the resulting circuit.

.. [1] Aaronson and Gottesman, *Improved Simulation of Stabilizer Circuits* (2004).
   https://arxiv.org/abs/quant-ph/0406196
