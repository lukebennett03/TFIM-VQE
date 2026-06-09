import numpy as np
from scipy import stats
from qiskit import ClassicalRegister
from qiskit.quantum_info import Statevector


class VQEMagnetisation:
    """
    Calculate the magnetisation using the VQE results. This can be used for both local simulations and full hardware.
    Due to the nature of the order parameter used this class will utilise measurement sampling with finite shots.
    To do the magnetisation calculation we will call the order parameter defined in 'TFIM.py'.

    When using this class with a noise model a sampler must be given in order to perform finite measurement sampling,
    this isn't an issue without noise as we can access the systems entire statevector.
    """

    def __init__(self, results, tfim_model, noise, sampler=None):
        """
        :param results: Dictionary of VQE results containing the final parameters.
        :param tfim_model: TFIM model instance used to compute sampled order parameter.
        :param noise: Bool to determine what type of sampling is done.
        :param sampler: Measurement sampler primitive, required only for noise models.
        """
        if not isinstance(results, dict):
            raise TypeError("In order to use this class you must first get a dictionary from VQE runs.")
        if "params" not in results:
            raise KeyError("results dictionary must contain a 'params' entry.")
        if noise and sampler is None:
            raise ValueError("A sampler must be provided when noise=True.")

        self.results = results
        self.sampler = sampler
        self.tfim_model = tfim_model
        self.noise = noise

        # Initialise array to store all magnetisation's
        self.magnet_runs = []

    def magnetisation(self, ansatz, shots=1024):
        """
        Sample the magnetisation using the VQE final parameters and the magnetic order parameter.
        :param ansatz: Ansatz built in main and used for the VQE.
        :param shots: Measurement shots, default to 1024 to match VQE classes but can be adjusted as needed.
        :return: List of magnetisation values for each run.
        """
        self.magnet_runs = []

        # Extract parameters and qubits
        parameters = self.results["params"]
        N = self.tfim_model.N

        # Compute magnetization for each run
        for params in parameters:
            # Bind circuit
            bound_circuit = ansatz.assign_parameters(params)

            if self.noise:
                # Add measurement
                bound_circuit_meas = bound_circuit.copy()

                # Create classical registers to store measurement result
                creg = ClassicalRegister(N)
                bound_circuit_meas.add_register(creg)

                # Get layout of transpiled circuit (ansatz -> device qubits)
                physical_qubits = [ansatz.layout.final_index_layout()[i] for i in range(N)]

                # Perform measurements
                for qubit_idx, q in enumerate(physical_qubits):
                    bound_circuit_meas.measure(q, qubit_idx)

                # Sample the circuit
                job = self.sampler.run([(bound_circuit_meas,)], shots=shots)
                result = job.result()[0]

                # Get counts from whatever register exists
                register_name = list(result.data.__dict__.keys())[0]
                counts = getattr(result.data, register_name).get_counts()
                # counts = result.data.meas.get_counts()

                # Compute magnetisation from bitstring counts
                magnetisation = self.tfim_model.sampled_order_parameter(counts)
                print(f"Magnetisation: {magnetisation}")

            else:  # When no noise we can access full statevector
                psi_vqe = Statevector.from_instruction(bound_circuit)
                magnetisation = self.tfim_model.order_parameter(psi_vqe)
                print(f"Magnetisation: {magnetisation}")

            self.magnet_runs.append(magnetisation)

        return self.magnet_runs

    def mean_magnetisation(self):
        """
        Return the mean magnetisation over all VQE runs.
        """
        if len(self.magnet_runs) == 0:
            raise ValueError("No magnetisation values have been calculated yet.")

        return np.mean(self.magnet_runs)

    def sem_magnetisation(self):
        """
        Return the standard error of the mean magnetisation.
        """
        if len(self.magnet_runs) <= 1:
            return 0.0

        return stats.sem(self.magnet_runs)
