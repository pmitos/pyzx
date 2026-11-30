Binary Clifford tableaux
========================

``pyzx.CliffordTableau`` represents a signed binary tableau and allows convertion to a circuit, including state preprations for isometries.

Matrix convention
-----------------

Let ``C`` be the Clifford isometry represented by the tableau, mapping ``n`` input qubits to ``m`` output qubits, with ``0 <= n <= m``. As a complex matrix, ``C`` has shape :math:`2^m \times 2^n` and satisfies :math:`C^\dagger C = I`. When ``n=0``, the tableau represents a state.

The binary tableau has shape ``(n + m, 2*m + 1)``. Its rows are, in order:

* ``n`` logical X images ``X'_q`` satisfying :math:`X'_q C = C X_q`,
* ``n`` logical Z images ``Z'_q`` satisfying :math:`Z'_q C = C Z_q`, and
* ``m - n`` independent output stabilisers ``S`` satisfying :math:`S C = C`.

Where ``X_q`` and ``Z_q`` contain X or Z on input wire ``q`` and are identity otherwise. The images ``X'_q`` and ``Z'_q``, and stabilisers ``S`` are signed Pauli strings.

Together these rows determine (normalised) ``C`` up to a global phase.

Each row contains ``[x_0, ..., x_(m-1), z_0, ..., z_(m-1), r]``, where first ``2m`` entries represent Pauli images, and ``r`` represents the exponent in :math:`(-1)^r`, i.e. the sign. Internally, matrices use packed Python integers.

The constructor takes 0/1 data and raises ``ValueError`` where necessary. In particular, the constructor checks commutation relations and dependent stabilisers.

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

Unitary synthesis uses Aaronson-Gottesman elimination [1]_, following Qiskit's
``synth_clifford_ag`` [2]_: clear the X/Z images, correct signs, then reverse
and adjoint the recorded gates. For isometries, the symplectic basis is first completed to full basis via Gaussian elimination. The extra inputs are prepared in ket plus. The synthesis does not optimise the resulting circuit.

.. [1] Aaronson and Gottesman, *Improved Simulation of Stabilizer Circuits* (2004).
   https://arxiv.org/abs/quant-ph/0406196

.. [2] Qiskit's ``clifford_decompose_ag.py`` (Apache-2.0).
   https://github.com/Qiskit/qiskit/blob/stable/2.6/qiskit/synthesis/clifford/clifford_decompose_ag.py
