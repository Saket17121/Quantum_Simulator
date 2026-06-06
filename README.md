# Quantum Circuit Simulator

A desktop quantum circuit simulator built with Python, Tkinter, and NumPy.

## Features


| Feature               | Description                                                             |
| --------------------- | ----------------------------------------------------------------------- |
| Circuit builder       | Drag gates (H, X, Y, Z, S, T, CNOT, Toffoli, Rx/Ry/Rz) onto qubit wires |
| Bloch sphere          | 3D Bloch sphere visualization per qubit                                 |
| State vector          | Live table of amplitudes, phases, and probabilities                     |
| Probability histogram | Bar chart of measurement probabilities                                  |
| Gate matrix viewer    | Unitary matrix of any gate or the full circuit                          |
| Noise simulation      | Depolarizing, bit-flip, phase-flip, amplitude-damping per qubit         |
| Built-in algorithms   | Bell state, QFT, Deutsch-Jozsa, Grover                                  |
| Measurement tools     | Single collapse, repeated shot sampling                                 |
| Export / import       | JSON circuit files, OpenQASM 2.0 export, PNG image export               |
| Density matrix        | Heatmap of                                                              |
| Entanglement metrics  | Von Neumann entropy per qubit, Wootters concurrence (2-qubit)           |
| Step-by-step mode     | Animate gate application one step at a time with forward/backward       |


## Requirements

- Python 3.9+
- Tkinter (bundled with most Python distributions)
- NumPy ≥ 1.24
- Matplotlib ≥ 3.7

## Installation

```bash
# 1. Clone / download the project folder
cd Quantum_Simulator

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run
python main.py
```

On Windows you can also double-click `main.py` if Python is associated with .py files.

## Project structure

```
QC/
├── main.py             # Application window & event wiring
├── quantum_engine.py   # GateLibrary, QuantumCircuit, SimulatorEngine, NoiseModel
├── visualizations.py   # All matplotlib panels (Bloch, histogram, density matrix, …)
├── circuit_canvas.py   # Tkinter Canvas circuit editor + gate palette
├── requirements.txt
└── README.md
```

## Usage tips

- **Add gates**: drag from the coloured gate buttons in the palette onto a qubit wire.
- **Remove a gate**: right-click the gate box on the canvas.
- **Step-by-step**: tick "Step mode" then use Next/Prev to advance one circuit step at a time.
- **Noise**: menu → Noise → Configure noise to assign a noise channel and error rate to each qubit.
- **Built-in algorithms**: menu → Algorithms to load pre-built circuits.
- **Save/load**: menu → File → Save/Open JSON to persist circuits.

## Architecture

```
main.py  (QuantumSimApp)
  ├── quantum_engine.py
  │     ├── GateLibrary    – static gate matrices
  │     ├── GateOp         – single gate instruction
  │     ├── QuantumCircuit – ordered list of GateOps, serialisation, built-in algos
  │     ├── NoiseModel     – Kraus operators for noise channels
  │     └── SimulatorEngine– density-matrix simulation, entanglement metrics
  ├── circuit_canvas.py
  │     ├── CircuitCanvas  – interactive Tkinter canvas
  │     └── GatePalette    – draggable gate buttons
  └── visualizations.py
        ├── BlochSpherePanel
        ├── ProbabilityHistogram
        ├── StateVectorPanel
        ├── DensityMatrixPanel
        ├── EntanglementPanel
        ├── GateMatrixPanel
        └── ShotStatsPanel
```

