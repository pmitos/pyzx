Binary Clifford tableaux
========================

``pyzx.CliffordTableau`` validates a signed binary tableau and converts it to a
circuit, including initialisations for isometries and state preparations.

Matrix convention
-----------------

For ``n`` inputs and ``m`` outputs (``0 <= n <= m``), the matrix has shape
``(n + m, 2*m + 1)``. Rows are the ``n`` logical X images, ``n`` logical Z
images, then ``m - n`` independent output stabilisers. They satisfy
``X'_q C = C X_q``, ``Z'_q C = C Z_q`` and ``S C = C``, respectively, defining
``C`` up to global phase. Unitaries have ``n=m``; state preparations have ``n=0``.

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
