import numpy as np
from qiskit.circuit.library import n_local
from qiskit.transpiler import generate_preset_pass_manager
from scipy.optimize import minimize
from tqdm import tqdm


class VQESim:
    """
    Variational quantum eigensolver (VQE) simulation using either a local estimator
    or a sampler-based cost function.
    """

    def __init__(
            self,
            num_qubits,
            hamiltonian,
            ansatz,
            optimizer,
            mode,
            noise,
            estimator=None,
            sampler=None,
            backend=None,
            shots=1024,
            max_iter=750,
            tolerance=1e-2
    ):
        """
        :param num_qubits: Number of qubits in spin chain.
        :param hamiltonian: Sparse Pauli representation of the Hamiltonian.
        :param ansatz: Parametrised quantum circuit for VQE.
        :param optimizer: Classical optimizer Qiskit object for expectation values.
        :param mode: Either "est" for estimator mode or "samp" for sampler mode.
        :param noise: If True, transpile the ansatz for the provided backend and remap
                the Hamiltonian layout. The estimator/sampler itself must still
                be configured to use the desired backend or noise model.
        :param estimator: Qiskit object for expectation values.
        :param sampler: Qiskit object for expectation values.
        :param backend: Noisy backend, only needs setting if noise == True.
        :param shots: Number of shots used for sampler-based or noisy simulations.
                Defaults to 1024. Not used for exact StatevectorEstimator runs.
        :param max_iter: Maximum number of optimizer iterations.
        :param tolerance: Optimizer tolerance.
        """
        if mode not in ["est", "samp"]:
            raise ValueError("Invalid mode: must be either 'est' or 'samp'")
        if mode == "est" and estimator is None:
            raise ValueError("Estimator must be provided when mode='est'.")
        if mode == "samp" and sampler is None:
            raise ValueError("Sampler must be provided when mode='samp'.")
        if noise is True and backend is None:
            raise ValueError("A backend must be set when using a noise model. "
                             "See 'https://qiskit.qotlabs.org/docs/api/qiskit-ibm-runtime/fake-provider' for more info."
                             "")

        self.num_qubits = num_qubits
        self.hamiltonian = hamiltonian
        self.ansatz = ansatz
        self.optimizer = optimizer
        self.mode = mode
        self.noise = noise
        self.estimator = estimator
        self.sampler = sampler
        self.backend = backend
        self.shots = shots
        self.max_iter = max_iter
        self.tolerance = tolerance

        self.active_ansatz = None
        self.active_hamiltonian = None

    def cost_function_estimator(self, params):
        """
        Cost function using an estimator primitive.
        :param params: Random parameter values.
        :return: Cost function.
        """
        pub = (self.active_ansatz, self.active_hamiltonian, [params])
        cost = self.estimator.run([pub]).result()[0].data.evs

        return cost

    def compute_pauli_expectation(self, counts, pauli_label):
        """
        Calculates the expectation value from Pauli strings to be used within the sampler cost function.
        :param counts: Measurement counts
        :param pauli_label: Pauli string labels e.g. "IXXI"
        :return: Expectation value
        """
        total = self.shots
        expectation = 0  # Initialise expectation value

        for bitstring, count in counts.items():
            prob = count / total
            value = 1

            for bit, op in zip(bitstring[::-1], pauli_label):
                if op == "I":
                    continue

                # Z measurement: |0> -> +1, |1> -> -1
                z_val = 1 if bit == "0" else -1
                value *= z_val

            expectation += prob * value

        return expectation

    def cost_function_sampler(self, params):
        """
        Cost function using a sampler primitive.
        :param params: Random parameter values.
        :return: Cost function.
        """
        # Bind parameters
        bound = self.active_ansatz.assign_parameters(params)

        energy = 0.0

        # Loop through sparse Pauli
        for pauli, coeff in zip(self.active_hamiltonian.paulis, self.active_hamiltonian.coeffs):
            # Copy circuit to build measurement circuit
            meas_circuit = bound.copy()
            pauli_label = pauli.to_label()

            for qubit, op in enumerate(pauli_label):
                if op == "X":
                    meas_circuit.h(qubit)  # Perform hadamard in order to rotate to the Z basis

            meas_circuit.measure_all()

            job = self.sampler.run([meas_circuit], shots=self.shots)
            result = job.result()

            # Extract measurement counts
            counts = result[0].data.meas.get_counts()

            expectation = self.compute_pauli_expectation(counts, pauli.to_label())

            energy += coeff * expectation

        return float(np.real(energy))

    def cost_function(self, params):
        """
        Select the cost function based on the simulation mode.
        :param params: Random parameter values.
        """
        if self.mode == "est":
            return self.cost_function_estimator(params)

        if self.mode == "samp":
            return self.cost_function_sampler(params)

        raise ValueError(f"Invalid mode: {self.mode}, must be either 'est' or 'samp'.")

    def _prepare_active(self):
        """
        Prepare the ansatz and Hamiltonian used for the current VQE run.

        If noise=True, transpile the ansatz for the backend and remap the
        Hamiltonian to match the transpiled circuit layout.
        """

        self.active_ansatz = self.ansatz
        self.active_hamiltonian = self.hamiltonian

        if self.noise:
            # Transpile ansatz to fit noise model using a pass manager
            # See 'https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.transpiler.generate_preset_pass_manager'
            pm = generate_preset_pass_manager(backend=self.backend, optimization_level=1)
            self.active_ansatz = pm.run(self.ansatz)

            # Remap Hamiltonian
            self.active_hamiltonian = self.hamiltonian.apply_layout(self.active_ansatz.layout)

    def run(self, n_runs, seed):
        """
        Perform a fixed number of VQE runs for a set of randomised parameters.
        :param n_runs: Number of runs.
        :param seed: Random seed for reproducibility.
        :return: Dictionary containing all result information.
        """
        if self.ansatz is None:
            raise ValueError("Ansatz has not been built yet.")

        # Set seed
        np.random.seed(seed)

        # Get active ansatz and Hamiltonian
        self._prepare_active()

        # Define dict
        results = {
            "energy_histories": [],
            "final_energies": [],
            "nfev": [],
            "pauli_evals": [],
            "params": [],
        }

        # Calculate number of parameters and Pauli terms
        num_params = self.active_ansatz.num_parameters
        num_pauli_terms = len(self.active_hamiltonian)

        # Perform runs
        for run in tqdm(range(n_runs), desc="Running experiments", leave=False):
            energy_history = []

            # Access cost function for specific mode
            def cost_logged(params):
                energy = self.cost_function(params)
                energy_history.append(energy)
                return energy

            # Run optimization
            init_params = np.random.uniform(0, 2 * np.pi, num_params)  # Initial random parameters
            result = minimize(
                cost_logged,
                x0=init_params,
                method=self.optimizer,
                tol=self.tolerance,
                options={"maxiter": self.max_iter}
            )

            # Track number of Pauli string evaluations
            total_pauli = result.nfev * num_pauli_terms

            # Store data
            results["energy_histories"].append(energy_history)
            results["final_energies"].append(result.fun)
            results["nfev"].append(result.nfev)
            results["pauli_evals"].append(total_pauli)
            results["params"].append(result.x)

            print(f"\nRun {run + 1}: final energy = {result.fun}")
            print(f"The number of iterations for this run = {result.nfev}, "
                  f"total number of Pauli evaluations = {total_pauli}")

        return results
