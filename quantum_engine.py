"""
quantum_engine.py
Core simulation logic: GateLibrary, QuantumCircuit, SimulatorEngine.
All matrix math uses NumPy; no UI code lives here.
"""

import numpy as np
import json
from typing import List, Tuple, Optional, Dict, Any
from copy import deepcopy

# ─────────────────────────────────────────────
# Gate Library
# ─────────────────────────────────────────────

class GateLibrary:
    """Static repository of common quantum gate matrices (2x2 or 4x4 unitaries)."""

    # Single-qubit gates
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)                        # Pauli-X (NOT)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)                     # Pauli-Y
    Z = np.array([[1, 0], [0, -1]], dtype=complex)                       # Pauli-Z
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)          # Hadamard
    S = np.array([[1, 0], [0, 1j]], dtype=complex)                       # Phase (S)
    T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)  # T gate

    # Two-qubit gate (control, target layout built dynamically)
    CNOT = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]], dtype=complex)

    # Three-qubit Toffoli (CCX) built as 8x8
    TOFFOLI = np.eye(8, dtype=complex)
    TOFFOLI[6:8, 6:8] = np.array([[0,1],[1,0]])  # flip target when both controls are |1⟩

    @staticmethod
    def Rx(theta: float) -> np.ndarray:
        """Rotation around X axis by angle theta."""
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        return np.array([[c, -1j*s], [-1j*s, c]], dtype=complex)

    @staticmethod
    def Ry(theta: float) -> np.ndarray:
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        return np.array([[c, -s], [s, c]], dtype=complex)

    @staticmethod
    def Rz(theta: float) -> np.ndarray:
        return np.array([[np.exp(-1j*theta/2), 0], [0, np.exp(1j*theta/2)]], dtype=complex)

    @classmethod
    def get(cls, name: str, **kwargs) -> np.ndarray:
        """Retrieve gate matrix by name string."""
        name = name.upper()
        mapping = {
            "I": cls.I, "X": cls.X, "Y": cls.Y, "Z": cls.Z,
            "H": cls.H, "S": cls.S, "T": cls.T,
            "CNOT": cls.CNOT, "CX": cls.CNOT,
            "TOFFOLI": cls.TOFFOLI, "CCX": cls.TOFFOLI,
        }
        if name == "RX":  return cls.Rx(kwargs.get("theta", 0))
        if name == "RY":  return cls.Ry(kwargs.get("theta", 0))
        if name == "RZ":  return cls.Rz(kwargs.get("theta", 0))
        return mapping.get(name, cls.I)


# ─────────────────────────────────────────────
# Gate instruction dataclass
# ─────────────────────────────────────────────

class GateOp:
    """A single gate operation placed on the circuit."""
    def __init__(self, name: str, qubits: List[int], params: Optional[Dict] = None):
        self.name   = name.upper()
        self.qubits = qubits       # e.g. [0] for H, [0,1] for CNOT, [0,1,2] for Toffoli
        self.params = params or {} # e.g. {"theta": 1.57} for rotation gates
        self.step   = 0            # circuit column index (set by QuantumCircuit)

    def to_dict(self) -> dict:
        return {"name": self.name, "qubits": self.qubits,
                "params": self.params, "step": self.step}

    @staticmethod
    def from_dict(d: dict) -> "GateOp":
        op = GateOp(d["name"], d["qubits"], d.get("params", {}))
        op.step = d.get("step", 0)
        return op

    def matrix(self) -> np.ndarray:
        return GateLibrary.get(self.name, **self.params)


# ─────────────────────────────────────────────
# Noise models
# ─────────────────────────────────────────────

class NoiseModel:
    """
    Kraus operators for common single-qubit noise channels.
    Each channel returns a list of Kraus matrices {K_i} such that Σ K_i†K_i = I.
    """

    @staticmethod
    def depolarizing(p: float) -> List[np.ndarray]:
        """Depolarizing channel with error rate p."""
        I, X, Y, Z = GateLibrary.I, GateLibrary.X, GateLibrary.Y, GateLibrary.Z
        return [
            np.sqrt(1 - p) * I,
            np.sqrt(p / 3)  * X,
            np.sqrt(p / 3)  * Y,
            np.sqrt(p / 3)  * Z,
        ]

    @staticmethod
    def bit_flip(p: float) -> List[np.ndarray]:
        return [np.sqrt(1-p) * GateLibrary.I, np.sqrt(p) * GateLibrary.X]

    @staticmethod
    def phase_flip(p: float) -> List[np.ndarray]:
        return [np.sqrt(1-p) * GateLibrary.I, np.sqrt(p) * GateLibrary.Z]

    @staticmethod
    def amplitude_damping(gamma: float) -> List[np.ndarray]:
        return [
            np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex),
            np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex),
        ]


# ─────────────────────────────────────────────
# Quantum Circuit
# ─────────────────────────────────────────────

class QuantumCircuit:
    """
    Stores the circuit description (list of GateOp) and qubit count.
    Does NOT run simulation — that's SimulatorEngine's job.
    """

    def __init__(self, n_qubits: int = 4):
        self.n_qubits = n_qubits
        self.ops: List[GateOp] = []

    def add_gate(self, name: str, qubits: List[int], params: Optional[Dict] = None) -> GateOp:
        op = GateOp(name, qubits, params)
        # Assign step = first free column for all involved qubits
        occupied = {(o.step, q) for o in self.ops for q in o.qubits}
        step = 0
        while any((step, q) in occupied for q in qubits):
            step += 1
        op.step = step
        self.ops.append(op)
        return op

    def remove_gate(self, op: GateOp):
        if op in self.ops:
            self.ops.remove(op)

    def clear(self):
        self.ops.clear()

    def n_steps(self) -> int:
        return max((o.step for o in self.ops), default=-1) + 1

    # ── Serialisation ──────────────────────────────────────

    def to_dict(self) -> dict:
        return {"n_qubits": self.n_qubits, "ops": [o.to_dict() for o in self.ops]}

    @staticmethod
    def from_dict(d: dict) -> "QuantumCircuit":
        qc = QuantumCircuit(d["n_qubits"])
        qc.ops = [GateOp.from_dict(o) for o in d["ops"]]
        return qc

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @staticmethod
    def from_json(s: str) -> "QuantumCircuit":
        return QuantumCircuit.from_dict(json.loads(s))

    def to_qasm(self) -> str:
        """Export as OpenQASM 2.0 string."""
        lines = ["OPENQASM 2.0;", 'include "qelib1.inc";',
                 f"qreg q[{self.n_qubits}];", f"creg c[{self.n_qubits}];"]
        for op in sorted(self.ops, key=lambda o: o.step):
            name = op.name.lower()
            qs   = ", ".join(f"q[{q}]" for q in op.qubits)
            if name in ("rx", "ry", "rz"):
                theta = op.params.get("theta", 0)
                lines.append(f"{name}({theta:.6f}) {qs};")
            else:
                # Map internal names to QASM names
                qasm_map = {"toffoli": "ccx", "cnot": "cx"}
                lines.append(f"{qasm_map.get(name, name)} {qs};")
        return "\n".join(lines)

    # ── Built-in algorithms ────────────────────────────────

    @staticmethod
    def bell_state() -> "QuantumCircuit":
        qc = QuantumCircuit(2)
        qc.add_gate("H", [0])
        qc.add_gate("CNOT", [0, 1])
        return qc

    @staticmethod
    def qft(n: int = 4) -> "QuantumCircuit":
        """Quantum Fourier Transform on n qubits."""
        qc = QuantumCircuit(n)
        for j in range(n):
            qc.add_gate("H", [j])
            for k in range(j + 1, n):
                theta = np.pi / (2 ** (k - j))
                qc.add_gate("RZ", [k], {"theta": theta})
        return qc

    @staticmethod
    def deutsch_jozsa(n: int = 3) -> "QuantumCircuit":
        """Constant oracle (all-zero) variant for n input qubits + 1 ancilla."""
        qc = QuantumCircuit(n + 1)
        qc.add_gate("X", [n])          # ancilla → |1⟩
        for i in range(n + 1):
            qc.add_gate("H", [i])      # superposition
        # constant oracle: do nothing
        for i in range(n):
            qc.add_gate("H", [i])      # final Hadamards
        return qc

    @staticmethod
    def grover(n: int = 2) -> "QuantumCircuit":
        """Single Grover iteration targeting |11...1⟩."""
        qc = QuantumCircuit(n)
        for i in range(n):
            qc.add_gate("H", [i])
        # Oracle: flip phase of |11...1⟩ via multi-controlled Z approximation
        for i in range(n):
            qc.add_gate("Z", [i])
        if n >= 2:
            qc.add_gate("H", [n - 1])
            qc.add_gate("CNOT", [n - 2, n - 1])
            qc.add_gate("H", [n - 1])
        # Diffusion
        for i in range(n):
            qc.add_gate("H", [i])
        for i in range(n):
            qc.add_gate("X", [i])
        return qc


# ─────────────────────────────────────────────
# Simulator Engine
# ─────────────────────────────────────────────

class SimulatorEngine:
    """
    Runs the simulation.  Maintains a density matrix (rho) so it can handle
    both pure states and noisy mixed states uniformly.
    """

    def __init__(self, n_qubits: int = 4):
        self.n_qubits  = n_qubits
        self.dim       = 2 ** n_qubits
        self.rho       = self._zero_state_rho()   # density matrix
        self._history: List[np.ndarray] = []       # for undo/redo
        self.noise_config: Dict[int, Tuple[str, float]] = {}  # qubit → (model, p)

    # ── State initialisation ───────────────────────────────

    def _zero_state_rho(self) -> np.ndarray:
        """Return density matrix for |000...0⟩."""
        psi = np.zeros(self.dim, dtype=complex)
        psi[0] = 1.0
        return np.outer(psi, psi.conj())

    def reset(self):
        self._push_history()
        self.rho = self._zero_state_rho()

    # ── State accessors ────────────────────────────────────

    @property
    def state_vector(self) -> Optional[np.ndarray]:
        """Return state vector if rho is a pure state, else None."""
        eigenvalues, eigenvectors = np.linalg.eigh(self.rho)
        idx = np.argmax(eigenvalues)
        if eigenvalues[idx] > 0.999:
            return eigenvectors[:, idx]
        return None

    @property
    def probabilities(self) -> np.ndarray:
        """Measurement probabilities for each computational basis state."""
        return np.real(np.diag(self.rho)).clip(0, 1)

    def bloch_vector(self, qubit: int) -> Tuple[float, float, float]:
        """
        Compute the Bloch vector (x,y,z) for a single qubit by
        tracing out all other qubits → reduced density matrix.
        """
        rho_q = self._partial_trace(qubit)
        x = 2 * np.real(rho_q[0, 1])
        y = 2 * np.imag(rho_q[1, 0])
        z = np.real(rho_q[0, 0] - rho_q[1, 1])
        return float(x), float(y), float(z)

    def _partial_trace(self, keep_qubit: int) -> np.ndarray:
        """Trace out all qubits except keep_qubit → 2x2 reduced density matrix."""
        n  = self.n_qubits
        rho_reshaped = self.rho.reshape([2] * (2 * n))
        # Sum over all qubits except keep_qubit
        axes_to_trace = [i for i in range(n) if i != keep_qubit]
        result = rho_reshaped
        offset = 0
        for ax in axes_to_trace:
            adj = ax - offset
            result = np.trace(result, axis1=adj, axis2=adj + (n - offset))
            offset += 1
        return result.reshape(2, 2)

    # ── Gate application ───────────────────────────────────

    def apply_gate(self, op: GateOp):
        """Apply a GateOp to the current density matrix."""
        self._push_history()
        U = self._build_full_unitary(op)
        self.rho = U @ self.rho @ U.conj().T
        # Apply noise to each target qubit if configured
        for q in op.qubits:
            if q in self.noise_config:
                model, p = self.noise_config[q]
                self._apply_noise(q, model, p)

    def _build_full_unitary(self, op: GateOp) -> np.ndarray:
        """
        Embed the gate's matrix into the full 2^n × 2^n Hilbert space
        using tensor products and appropriate qubit ordering.
        """
        n   = self.n_qubits
        dim = 2 ** n
        name = op.name

        if name in ("CNOT", "CX") and len(op.qubits) == 2:
            return self._cnot_full(op.qubits[0], op.qubits[1])

        if name in ("TOFFOLI", "CCX") and len(op.qubits) == 3:
            return self._toffoli_full(op.qubits[0], op.qubits[1], op.qubits[2])

        # Single-qubit gate: tensor with identities on other qubits
        gate = op.matrix()
        q    = op.qubits[0]
        ops_list = [np.eye(2, dtype=complex)] * n
        ops_list[q] = gate
        U = ops_list[0]
        for m in ops_list[1:]:
            U = np.kron(U, m)
        return U

    def _cnot_full(self, ctrl: int, tgt: int) -> np.ndarray:
        """Build CNOT with arbitrary control/target qubit indices."""
        n   = self.n_qubits
        dim = 2 ** n
        U   = np.zeros((dim, dim), dtype=complex)
        for state in range(dim):
            bits = [(state >> (n - 1 - q)) & 1 for q in range(n)]
            if bits[ctrl] == 1:
                bits[tgt] ^= 1
            new_state = sum(bits[q] << (n - 1 - q) for q in range(n))
            U[new_state, state] = 1.0
        return U

    def _toffoli_full(self, c1: int, c2: int, tgt: int) -> np.ndarray:
        n   = self.n_qubits
        dim = 2 ** n
        U   = np.zeros((dim, dim), dtype=complex)
        for state in range(dim):
            bits = [(state >> (n - 1 - q)) & 1 for q in range(n)]
            if bits[c1] == 1 and bits[c2] == 1:
                bits[tgt] ^= 1
            new_state = sum(bits[q] << (n - 1 - q) for q in range(n))
            U[new_state, state] = 1.0
        return U

    # ── Noise channel application ──────────────────────────

    def _apply_noise(self, qubit: int, model: str, p: float):
        """Apply Kraus operators for the noise model on a single qubit."""
        model_map = {
            "depolarizing":    NoiseModel.depolarizing,
            "bit_flip":        NoiseModel.bit_flip,
            "phase_flip":      NoiseModel.phase_flip,
            "amplitude_damping": NoiseModel.amplitude_damping,
        }
        kraus = model_map.get(model, NoiseModel.depolarizing)(p)
        n, dim = self.n_qubits, self.dim
        new_rho = np.zeros((dim, dim), dtype=complex)
        for K in kraus:
            # Embed single-qubit Kraus operator into full space
            ops_list = [np.eye(2, dtype=complex)] * n
            ops_list[qubit] = K
            K_full = ops_list[0]
            for m in ops_list[1:]:
                K_full = np.kron(K_full, m)
            new_rho += K_full @ self.rho @ K_full.conj().T
        self.rho = new_rho

    # ── Measurement ────────────────────────────────────────

    def measure_all(self) -> int:
        """Collapse to a random basis state according to probabilities."""
        probs = self.probabilities
        outcome = int(np.random.choice(self.dim, p=probs / probs.sum()))
        # Project rho → |outcome⟩⟨outcome|
        psi = np.zeros(self.dim, dtype=complex)
        psi[outcome] = 1.0
        self.rho = np.outer(psi, psi.conj())
        return outcome

    def sample_shots(self, n_shots: int = 1024) -> Dict[int, int]:
        """Sample n_shots measurements without collapsing the state."""
        probs = self.probabilities
        probs = probs / probs.sum()
        samples = np.random.choice(self.dim, size=n_shots, p=probs)
        counts: Dict[int, int] = {}
        for s in samples:
            counts[s] = counts.get(s, 0) + 1
        return counts

    # ── Entanglement metrics ───────────────────────────────

    def von_neumann_entropy(self, qubit: int = 0) -> float:
        """
        Von Neumann entropy S(ρ_A) = -Tr(ρ_A log ρ_A) for the reduced
        density matrix of qubit A.  0 = no entanglement, 1 = max entangled.
        """
        rho_q = self._partial_trace(qubit)
        eigenvalues = np.linalg.eigvalsh(rho_q).clip(1e-15, None)
        return float(-np.sum(eigenvalues * np.log2(eigenvalues)))

    def concurrence(self) -> float:
        """
        Wootters concurrence for a 2-qubit state.
        Returns 0 for separable, 1 for maximally entangled.
        Only valid for n_qubits == 2.
        """
        if self.n_qubits != 2:
            return 0.0
        # Spin-flip operator
        sigma_y = GateLibrary.Y
        F = np.kron(sigma_y, sigma_y)
        rho_tilde = F @ self.rho.conj() @ F
        R = self.rho @ rho_tilde
        eigenvalues = np.sqrt(np.abs(np.linalg.eigvals(R)))
        eigenvalues = np.sort(eigenvalues)[::-1]
        C = max(0.0, float(np.real(eigenvalues[0] - eigenvalues[1] - eigenvalues[2] - eigenvalues[3])))
        return C

    # ── Circuit-level run methods ──────────────────────────

    def run_circuit(self, circuit: QuantumCircuit):
        """Apply all gates in the circuit in step order."""
        self.n_qubits = circuit.n_qubits
        self.dim      = 2 ** self.n_qubits
        self.reset()
        for op in sorted(circuit.ops, key=lambda o: o.step):
            self.apply_gate(op)

    def run_up_to_step(self, circuit: QuantumCircuit, max_step: int):
        """Run circuit up to (and including) step max_step for step-by-step mode."""
        self.n_qubits = circuit.n_qubits
        self.dim      = 2 ** self.n_qubits
        self.rho      = self._zero_state_rho()
        self._history.clear()
        for op in sorted(circuit.ops, key=lambda o: o.step):
            if op.step <= max_step:
                self.apply_gate(op)

    # ── Undo / redo ────────────────────────────────────────

    def _push_history(self):
        self._history.append(self.rho.copy())
        if len(self._history) > 200:
            self._history.pop(0)

    def undo(self):
        if self._history:
            self.rho = self._history.pop()

    # ── Full circuit unitary ───────────────────────────────

    def full_unitary(self, circuit: QuantumCircuit) -> np.ndarray:
        """Compute the overall unitary of the circuit (pure-state only, no noise)."""
        n   = circuit.n_qubits
        dim = 2 ** n
        U   = np.eye(dim, dtype=complex)
        for op in sorted(circuit.ops, key=lambda o: o.step):
            eng = SimulatorEngine(n)
            gate_U = eng._build_full_unitary(op)
            U = gate_U @ U
        return U
