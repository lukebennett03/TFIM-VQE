from qiskit.circuit.library import n_local


class VQEAnsatz:
    """
    Build ansatz circuits for VQE.
    """

    def __init__(self, num_qubits):
        """
        :param num_qubits: Number of qubits within the ansatz.
        """
        if num_qubits <= 0:
            raise ValueError("The number of qubits must be positive.")

        self.num_qubits = num_qubits
        self.circuit = None

    def build_n_local(self,
                      rotation,
                      entanglement_gates,
                      entanglement_strat,
                      rep):
        """
        Build a specifci type of ansatz built into Qiskit known as 'n_local' which has the form of a hardware efficient
        ansatz (HEA).
        :param rotation: Rotation gates used within circuit.
        :param entanglement_gates: Entanglement gates used within ansatz.
        :param entanglement_strat: Type of entanglement.
        :param rep: Number of rotation and entanglement gate repetitions.
        :return: Circuit.
        """
        self.circuit = n_local(
            num_qubits=self.num_qubits,
            rotation_blocks=rotation,
            entanglement_blocks=entanglement_gates,
            entanglement=entanglement_strat,
            reps=rep,
            insert_barriers=True
        )
        return self.ansatz
