# TFIM-VQE

Object-oriented Python implementation of variational quantum eigensolver simulations for the one-dimensional transverse field Ising model.

This repository contains code developed as part of the accompanying research: (arXiv submission currently on hold. Will update with doi once accepted). The project was initially developed using exploratory notebooks, which were later expanded into an object-oriented structure to make the simulations easier to run.

The original notebooks are also included. These provide more detailed examples of the development process and contain additional workflows, including error mitigation and execution on quantum hardware.

## Structure

- `Src/TFIM.py` — construction of the TFIM Hamiltonian, exact diagonalisation, and order parameter calculations.
- `Src/ansatz.py` — ansatz circuit construction.
- `Src/VQE_simulation.py` — VQE simulation using estimator or sampler primitives.
- `Src/phase_transition.py` — magnetisation/order-parameter calculations from VQE results.
- `Src/main.py` — minimal example implementation.
- `Notebooks/` — original exploratory notebooks containing more detailed calculations and examples.

## Installation

Install the required packages with:

```bash
pip install -r requirements.txt

## Basic usage

Run the minimal example with:

python Src/main.py
```

## Notebooks

The `Notebooks/` directory contains the original exploratory notebooks used during the project. These are not always written in the same object-oriented style as the reusable Python modules,
 but they are included for transparency and to provide additional examples for adaptation.

## Data
All accompanying data can be found at the following location [https://doi.org/10.5281/zenodo.20126040](https://doi.org/10.5281/zenodo.20126040)

## Further development

This work could benefit from several extensions. For the classical benchmarking, more advanced methods than exact diagonalisation would allow larger spin chains to be studied. 
For the quantum algorithm, additional built-in ansatz choices could be implemented, such as `EfficientSU2`. If the number of spins/qubits is increased, adaptive ansatz methods may 
also lead to improved performance.

The current implementation focuses primarily on local gradient-free optimisers. Future work could explore stochastic optimisers, such as differential evolution,
 as well as further error-mitigation strategies and hardware-specific optimisations.