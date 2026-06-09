import numpy as np
from qiskit.quantum_info import SparsePauliOp


class TFIM:
    """
    Transverse field Ising model with periodic boundary conditions (PBCs).

    Hamiltonian:
        H = -J sum_i Z_i Z_{i+1} - h sum_i X_i.

    This class also contains a magnetisation order parameter used to demonstrate a quantum phase transitions (QPT).
    """

    def __init__(self, N, field_strength, spin_strength):
        """
        :param N: Number of spins/qubits
        :param field_strength: Transverse field coupling constant
        :param spin_strength: Spin coupling constant
        """
        if N <= 0:
            raise ValueError("N must be a positive integer.")

        self.N = N
        self.field_strength = field_strength
        self.spin_strength = spin_strength
        self.dim = 2 ** N  # Hilbert space dimension

        # Define necessary Pauli operators
        self.Pauli_X = np.array([[0, 1], [1, 0]], dtype=complex)
        self.Pauli_Z = np.array([[1, 0], [0, -1]], dtype=complex)
        self.identity = np.eye(2, dtype=complex)

    def _single_site_operator(self, operator, site):
        """
        Construct an operator acting on one site only.
        """
        op = 1

        for i in range(self.N):
            if i == site:
                op = np.kron(op, operator)
            else:
                op = np.kron(op, self.identity)

        return op

    def _two_site_operator(self, operator_1, site_1, operator_2, site_2):
        """
        Construct an operator acting on two sites.
        """
        op = 1

        for i in range(self.N):
            if i == site_1:
                op = np.kron(op, operator_1)
            elif i == site_2:
                op = np.kron(op, operator_2)
            else:
                op = np.kron(op, self.identity)

        return op

    def interaction_matrix(self):
        """
        Construct the spin-spin interaction term:
            sum_i Z_i Z_{i+1}
        using PBC.
        """
        interaction = np.zeros((self.dim, self.dim), dtype=complex)

        for i in range(self.N):
            j = (i + 1) % self.N
            interaction += self._two_site_operator(
                self.Pauli_Z, i, self.Pauli_Z, j
            )

        return interaction

    def transverse_matrix(self):
        """
        Construct the transverse field term:
            sum_i X_i
        """
        transverse = np.zeros((self.dim, self.dim), dtype=complex)

        for i in range(self.N):
            transverse += self._single_site_operator(self.Pauli_X, i)

        return transverse

    def hamiltonian_matrix(self):
        """
        Construct the full TFIM Hamiltonian:
            H = -J sum_i Z_i Z_{i+1} - h sum_i X_i
        """
        interaction = self.interaction_matrix()
        transverse = self.transverse_matrix()

        H = -self.spin_strength * interaction - self.field_strength * transverse

        return H

    def eigenvalues(self):
        """
        Return the eigenvalues of the Hamiltonian.
        """
        H = self.hamiltonian_matrix()
        return np.linalg.eigvalsh(H)

    def ground_state(self):
        """
        Return the ground state energy and ground state vector.
        """
        H = self.hamiltonian_matrix()
        eigenvalues, eigenvectors = np.linalg.eigh(H)

        ground_index = np.argmin(eigenvalues)
        ground_energy = eigenvalues[ground_index]
        ground_vector = eigenvectors[:, ground_index]

        return ground_energy, ground_vector

    def order_parameter(self, psi):
        """
        Calculate order parameter when using Statevector
        :param psi: Statevector
        :return: order parameter
        """
        if len(psi) != self.dim:
            raise ValueError(f"Statevector must have length {self.dim}.")

        M2_expectation = 0.0

        for state in range(self.dim):
            total_magnetisation = 0

            for i in range(self.N):
                spin = 1 if (state >> i) & 1 else -1
                total_magnetisation += spin

            probability = np.abs(psi[state]) ** 2
            M2_expectation += (total_magnetisation ** 2) * probability

        order_param = np.sqrt(M2_expectation) / self.N

        return order_param

    def sampled_order_parameter(self, counts):
        """
        Calculate the order parameter from sampled measurement counts.
        :param: counts : dict
                Dictionary of bitstrings and counts, for example:
                {"000": 120, "111": 130, ...}
        :return: order parameter
        """
        total_shots = sum(counts.values())

        if total_shots == 0:
            raise ValueError("Counts dictionary contains zero shots.")

        M2_expectation = 0.0

        for bitstring, count in counts.items():
            if len(bitstring) != self.N:
                raise ValueError(
                    f"Bitstring {bitstring} has length {len(bitstring)}, expected {self.N}."
                )

            total_magnetisation = 0
            state = int(bitstring, 2)

            for i in range(self.N):
                spin = 1 if (state >> i) & 1 else -1
                total_magnetisation += spin

            probability = count / total_shots
            M2_expectation += (total_magnetisation ** 2) * probability

        order_param = np.sqrt(M2_expectation) / self.N

        return order_param

    def to_sparse_pauli(self):
        """
        Convert a Hamiltonian to Pauli string representation.
        Qiskit Pauli strings are ordered left-to-right as q_{N-1} ... q_0.
        Therefore site i corresponds to string index N - 1 - i.
        :return: Sparse N-qubit operator in a Pauli basis representation.
        """
        # Initialise arrays
        pauli_strings = []
        coeffs = []

        # Spin interaction, Pauli Z gates
        for i in range(self.N):
            pauli_label = ["I"] * self.N
            pauli_label[self.N - 1 - i] = "Z"
            pauli_label[self.N - 1 - (i + 1) % self.N] = "Z"
            pauli_strings.append("".join(pauli_label))
            coeffs.append(-1 * self.spin_strength)

        for i in range(self.N):
            pauli_label = ["I"] * self.N
            pauli_label[self.N - 1 - i] = "X"
            pauli_strings.append("".join(pauli_label))
            coeffs.append(-1 * self.field_strength)

        return SparsePauliOp(pauli_strings, coeffs)

    def magnetization_sparce_pauli(self):
        """
        Function that takes in the number of qubits for the magnetic order parameter and puts into
        its Pauli string representation
        """
        # Initialise arrays
        pauli_strings = []

        for i in range(self.N):
            pauli_label = ["I"] * self.N
            pauli_label[self.N - 1 - i] = "Z"
            pauli_label[self.N - 1 - (i + 1) % self.N] = "Z"
            pauli_strings.append("".join(pauli_label))

        return SparsePauliOp(pauli_strings)
