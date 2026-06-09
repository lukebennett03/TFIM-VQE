from qiskit_ibm_runtime import EstimatorV2, SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

import TFIM
from VQE_simulation import VQESim
from phase_transition import VQEMagnetisation as VQE_m
from ansatz import VQEAnsatz

# Classical
# ---------------------------------------------------------------------
# Define 4 qubit TFIM
model = TFIM.TFIM(N=4, field_strength=1.0, spin_strength=1.0)

# Get Hamiltonian as a matrix
H = model.hamiltonian_matrix()

# Diagonalise for ground state and its corresponding energy
E0, psi0 = model.ground_state()

# Get order parameter
m = model.order_parameter(psi0)

print(E0)
print(m)
# ---------------------------------------------------------------------

# Quantum
# ---------------------------------------------------------------------
# Sparse Pauli Hamiltonian
sparse_H = model.to_sparse_pauli()

# Define shots and backend
shots = 1024
backend = FakeManilaV2()

# Define estimator and sampler
estimator = EstimatorV2(backend, options={"default_shots": shots})
sampler = SamplerV2(backend)

# Define ansatz object and build
ansatz_builder = VQEAnsatz(num_qubits=4)
ansatz = ansatz_builder.build_n_local(
    rotation="ry",
    entanglement_gates="cx",
    entanglement_strat="linear",
    rep=2,)

# Initialise VQE object using backend-based EstimatorV2
vqe = VQESim(
    num_qubits=4,
    hamiltonian=sparse_H,
    optimizer="COBYLA",
    mode="est",
    noise=True,
    estimator=estimator,
    backend=backend,
    shots=shots
)

# Perform VQE runs
results = vqe.run(n_runs=10, seed=10)

# Initialise magnetisation object
mag_calc = VQE_m(
    results=results,
    tfim_model=model,
    noise=True,
    sampler=sampler
)

# Calculate mag for all runs
magnet_runs = mag_calc.magnetisation(vqe.active_ansatz)

# Mean and std
mean_m = mag_calc.mean_magnetisation()
err_m = mag_calc.sem_magnetisation()

print(mean_m, err_m)






