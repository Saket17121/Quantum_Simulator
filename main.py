"""
main.py
Quantum Circuit Simulator — main application window.
Run:  python main.py
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import numpy as np
import json
import os

from quantum_engine import QuantumCircuit, SimulatorEngine, GateLibrary, GateOp
from visualizations import (BlochSpherePanel, ProbabilityHistogram,
                             StateVectorPanel, DensityMatrixPanel,
                             EntanglementPanel, GateMatrixPanel, ShotStatsPanel)
from circuit_canvas import CircuitCanvas, GatePalette


# ─────────────────────────────────────────────
# Dark theme helper
# ─────────────────────────────────────────────

def apply_dark_theme(root: tk.Tk):
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass
    bg, fg, sel = "#0f0f1a", "#ccccdd", "#7c3aed"
    style.configure(".",           background=bg, foreground=fg,
                    fieldbackground=bg, troughcolor="#1e1e2e")
    style.configure("TFrame",      background=bg)
    style.configure("TLabel",      background=bg, foreground=fg)
    style.configure("TButton",     background="#1e1e2e", foreground=fg,
                    focuscolor=sel)
    style.map("TButton",           background=[("active", "#2a2a4a")])
    style.configure("TNotebook",   background=bg, tabposition="n")
    style.configure("TNotebook.Tab", background="#1e1e2e", foreground=fg,
                    padding=[10, 4])
    style.map("TNotebook.Tab",     background=[("selected", "#2a2a4a")],
              foreground=[("selected", "#a855f7")])
    style.configure("Treeview",    background="#1e1e2e", foreground=fg,
                    fieldbackground="#1e1e2e", rowheight=22)
    style.configure("Treeview.Heading", background="#1e1e2e", foreground="#8888aa")
    style.configure("TScrollbar",  background="#1e1e2e", troughcolor="#0f0f1a",
                    arrowcolor=fg)
    style.configure("TCombobox",   fieldbackground="#1e1e2e", background="#1e1e2e",
                    foreground=fg)
    style.configure("TScale",      background=bg, troughcolor="#2a2a4a")
    root.configure(bg=bg)


# ─────────────────────────────────────────────
# Main Application
# ─────────────────────────────────────────────

class QuantumSimApp(tk.Tk):

    DEFAULT_QUBITS = 4

    def __init__(self):
        super().__init__()
        self.title("Quantum Circuit Simulator")
        self.geometry("1400x860")
        self.minsize(1100, 700)

        # Core simulation objects
        self.circuit = QuantumCircuit(self.DEFAULT_QUBITS)
        self.engine  = SimulatorEngine(self.DEFAULT_QUBITS)

        # Step-by-step state
        self._step_mode   = False
        self._current_step = -1

        apply_dark_theme(self)
        self._build_menu()
        self._build_toolbar()
        self._build_main_layout()
        self._update_all()

    # ── Menu ────────────────────────────────────────────────

    def _build_menu(self):
        menubar = tk.Menu(self, bg="#1e1e2e", fg="#ccccdd",
                          activebackground="#2a2a4a", activeforeground="#a855f7",
                          relief="flat")

        # File
        file_menu = tk.Menu(menubar, tearoff=0, bg="#1e1e2e", fg="#ccccdd",
                            activebackground="#2a2a4a")
        file_menu.add_command(label="New circuit",       command=self._new_circuit)
        file_menu.add_command(label="Open JSON…",        command=self._open_json)
        file_menu.add_command(label="Save JSON…",        command=self._save_json)
        file_menu.add_command(label="Export QASM…",      command=self._export_qasm)
        file_menu.add_separator()
        file_menu.add_command(label="Export circuit image…", command=self._export_image)
        file_menu.add_separator()
        file_menu.add_command(label="Exit",              command=self.quit)
        menubar.add_cascade(label="File",  menu=file_menu)

        # Algorithms
        algo_menu = tk.Menu(menubar, tearoff=0, bg="#1e1e2e", fg="#ccccdd",
                            activebackground="#2a2a4a")
        algo_menu.add_command(label="Bell state (2 qubits)",     command=lambda: self._load_algo("bell"))
        algo_menu.add_command(label="QFT (4 qubits)",            command=lambda: self._load_algo("qft"))
        algo_menu.add_command(label="Deutsch-Jozsa (3+1 qubits)",command=lambda: self._load_algo("dj"))
        algo_menu.add_command(label="Grover (2 qubits)",         command=lambda: self._load_algo("grover"))
        menubar.add_cascade(label="Algorithms", menu=algo_menu)

        # Noise
        noise_menu = tk.Menu(menubar, tearoff=0, bg="#1e1e2e", fg="#ccccdd",
                             activebackground="#2a2a4a")
        noise_menu.add_command(label="Configure noise…", command=self._configure_noise)
        noise_menu.add_command(label="Clear all noise",  command=self._clear_noise)
        menubar.add_cascade(label="Noise", menu=noise_menu)

        # View
        view_menu = tk.Menu(menubar, tearoff=0, bg="#1e1e2e", fg="#ccccdd",
                            activebackground="#2a2a4a")
        view_menu.add_command(label="Show full circuit unitary", command=self._show_circuit_unitary)
        menubar.add_cascade(label="View", menu=view_menu)

        self.config(menu=menubar)

    # ── Toolbar ─────────────────────────────────────────────

    def _build_toolbar(self):
        bar = ttk.Frame(self)
        bar.pack(side=tk.TOP, fill=tk.X, padx=4, pady=2)

        # Qubit count
        ttk.Label(bar, text="Qubits:").pack(side=tk.LEFT, padx=(4,2))
        self._qubit_var = tk.IntVar(value=self.DEFAULT_QUBITS)
        spin = ttk.Spinbox(bar, from_=2, to=8, textvariable=self._qubit_var,
                           width=3, command=self._on_qubit_change)
        spin.pack(side=tk.LEFT, padx=(0,8))

        # Buttons
        for label, cmd in [
            ("▶  Run",      self._run_full),
            ("⟳  Reset",    self._reset_state),
            ("⎀  Measure",  self._measure_once),
        ]:
            ttk.Button(bar, text=label, command=cmd, width=10).pack(side=tk.LEFT, padx=2)

        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=2)

        # Step mode
        self._step_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Step mode", variable=self._step_var,
                        command=self._toggle_step_mode).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="◀ Prev", command=self._step_prev, width=7).pack(side=tk.LEFT, padx=1)
        ttk.Button(bar, text="Next ▶", command=self._step_next, width=7).pack(side=tk.LEFT, padx=1)

        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=2)

        # Shots
        ttk.Label(bar, text="Shots:").pack(side=tk.LEFT, padx=(4,2))
        self._shots_var = tk.IntVar(value=1024)
        ttk.Spinbox(bar, from_=64, to=65536, textvariable=self._shots_var,
                    width=6).pack(side=tk.LEFT, padx=(0,4))
        ttk.Button(bar, text="Sample shots", command=self._sample_shots,
                   width=12).pack(side=tk.LEFT, padx=2)

        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=2)

        # Undo
        ttk.Button(bar, text="↩ Undo", command=self._undo, width=7).pack(side=tk.LEFT, padx=2)

        # Status label (right-aligned)
        self._status_var = tk.StringVar(value="Ready")
        ttk.Label(bar, textvariable=self._status_var,
                  foreground="#666688").pack(side=tk.RIGHT, padx=8)

    # ── Main layout ─────────────────────────────────────────

    def _build_main_layout(self):
        # Paned: left = circuit area, right = analysis tabs
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0,4))

        # ── Left: circuit builder ──────────────────────────
        left = ttk.Frame(paned)
        paned.add(left, weight=3)

        # Gate palette
        self.cc = CircuitCanvas(left, self.circuit, on_change=self._on_circuit_change)
        palette = GatePalette(left, self.cc)
        palette.pack(side=tk.TOP, fill=tk.X, padx=4, pady=4)
        self.cc.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # ── Right: tabbed analysis panels ─────────────────
        right = ttk.Frame(paned)
        paned.add(right, weight=2)

        nb = ttk.Notebook(right)
        nb.pack(fill=tk.BOTH, expand=True)

        # Bloch sphere tab
        bloch_tab = ttk.Frame(nb)
        nb.add(bloch_tab, text="Bloch sphere")
        self.bloch = BlochSpherePanel(bloch_tab)
        self.bloch.pack(fill=tk.BOTH, expand=True)
        # Qubit selector
        qsel_frame = ttk.Frame(bloch_tab)
        qsel_frame.pack(fill=tk.X, padx=4, pady=2)
        ttk.Label(qsel_frame, text="Qubit:").pack(side=tk.LEFT)
        self._bloch_qubit = tk.IntVar(value=0)
        self._bloch_spin = ttk.Spinbox(qsel_frame, from_=0,
                                       to=self.circuit.n_qubits-1,
                                       textvariable=self._bloch_qubit,
                                       width=3, command=self._update_bloch)
        self._bloch_spin.pack(side=tk.LEFT, padx=4)

        # Probability histogram
        prob_tab = ttk.Frame(nb)
        nb.add(prob_tab, text="Probabilities")
        self.prob_hist = ProbabilityHistogram(prob_tab)
        self.prob_hist.pack(fill=tk.BOTH, expand=True)

        # State vector
        sv_tab = ttk.Frame(nb)
        nb.add(sv_tab, text="State vector")
        self.sv_panel = StateVectorPanel(sv_tab)
        self.sv_panel.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # Density matrix
        dm_tab = ttk.Frame(nb)
        nb.add(dm_tab, text="Density matrix")
        self.dm_panel = DensityMatrixPanel(dm_tab)
        self.dm_panel.pack(fill=tk.BOTH, expand=True)

        # Entanglement
        ent_tab = ttk.Frame(nb)
        nb.add(ent_tab, text="Entanglement")
        self.ent_panel = EntanglementPanel(ent_tab)
        self.ent_panel.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # Gate matrix
        gm_tab = ttk.Frame(nb)
        nb.add(gm_tab, text="Gate matrix")
        self.gm_panel = GateMatrixPanel(gm_tab)
        self.gm_panel.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # Shot stats
        ss_tab = ttk.Frame(nb)
        nb.add(ss_tab, text="Shot stats")
        self.ss_panel = ShotStatsPanel(ss_tab)
        self.ss_panel.pack(fill=tk.BOTH, expand=True)

    # ── Update helpers ──────────────────────────────────────

    def _update_all(self):
        """Refresh all analysis panels from current engine state."""
        self._update_bloch()
        self.prob_hist.update(self.engine)
        self.sv_panel.update(self.engine)
        self.dm_panel.update(self.engine)
        self.ent_panel.update(self.engine)
        # Show first gate matrix if circuit has gates
        if self.circuit.ops:
            op = sorted(self.circuit.ops, key=lambda o: o.step)[0]
            self.gm_panel.show_matrix(op.matrix(), f"Gate: {op.name}")

    def _update_bloch(self):
        q = self._bloch_qubit.get()
        q = max(0, min(q, self.engine.n_qubits - 1))
        self.bloch.selected_qubit = q
        self.bloch.update(self.engine)

    # ── Circuit events ──────────────────────────────────────

    def _on_circuit_change(self):
        """Called whenever the circuit is modified via the canvas."""
        if not self._step_mode:
            self._run_full()
        self._status_var.set(f"Circuit: {len(self.circuit.ops)} gates, "
                             f"{self.circuit.n_steps()} steps")

    def _on_qubit_change(self):
        n = self._qubit_var.get()
        self.circuit = QuantumCircuit(n)
        self.engine  = SimulatorEngine(n)
        self._bloch_spin.config(to=n-1)
        self.cc.circuit = self.circuit
        self.cc.draw()
        self._update_all()

    # ── Toolbar actions ─────────────────────────────────────

    def _run_full(self):
        self.engine.noise_config = getattr(self, "_noise_config", {})
        self.engine.run_circuit(self.circuit)
        self._update_all()
        self._status_var.set("Simulation complete")

    def _reset_state(self):
        self.engine.reset()
        self._update_all()
        self._status_var.set("State reset to |0…0⟩")

    def _measure_once(self):
        outcome = self.engine.measure_all()
        n = self.engine.n_qubits
        label = format(outcome, f"0{n}b")
        self._update_all()
        self._status_var.set(f"Measured: |{label}⟩")

    def _sample_shots(self):
        n_shots = self._shots_var.get()
        counts  = self.engine.sample_shots(n_shots)
        self.ss_panel.show_counts(counts, self.engine.n_qubits, n_shots)
        self._status_var.set(f"Sampled {n_shots} shots")

    def _undo(self):
        self.engine.undo()
        self._update_all()
        self._status_var.set("Undo applied")

    # ── Step mode ───────────────────────────────────────────

    def _toggle_step_mode(self):
        self._step_mode = self._step_var.get()
        if self._step_mode:
            self._current_step = -1
            self._status_var.set("Step mode ON — use Next/Prev")
        else:
            self.cc.clear_highlight()
            self._run_full()

    def _step_next(self):
        if not self._step_mode:
            return
        max_s = self.circuit.n_steps() - 1
        self._current_step = min(self._current_step + 1, max_s)
        self._run_to_step(self._current_step)

    def _step_prev(self):
        if not self._step_mode:
            return
        self._current_step = max(self._current_step - 1, -1)
        if self._current_step < 0:
            self.engine.reset()
            self.cc.clear_highlight()
        else:
            self._run_to_step(self._current_step)

    def _run_to_step(self, step: int):
        self.engine.noise_config = getattr(self, "_noise_config", {})
        self.engine.run_up_to_step(self.circuit, step)
        self.cc.highlight_step(step)
        self._update_all()
        self._status_var.set(f"Step {step} of {self.circuit.n_steps()-1}")

    # ── Algorithm loaders ────────────────────────────────────

    def _load_algo(self, name: str):
        algo_map = {
            "bell":   QuantumCircuit.bell_state,
            "qft":    lambda: QuantumCircuit.qft(4),
            "dj":     lambda: QuantumCircuit.deutsch_jozsa(3),
            "grover": lambda: QuantumCircuit.grover(2),
        }
        self.circuit = algo_map[name]()
        self.engine  = SimulatorEngine(self.circuit.n_qubits)
        self._qubit_var.set(self.circuit.n_qubits)
        self._bloch_spin.config(to=self.circuit.n_qubits-1)
        self.cc.circuit = self.circuit
        self.cc.draw()
        self._run_full()
        self._status_var.set(f"Loaded: {name}")

    # ── Noise configuration ──────────────────────────────────

    def _configure_noise(self):
        """Pop-up dialog to set noise model per qubit."""
        win = tk.Toplevel(self)
        win.title("Noise configuration")
        win.geometry("400x320")
        win.configure(bg="#0f0f1a")
        ttk.Label(win, text="Set noise model per qubit:",
                  font=("Segoe UI", 11, "bold")).pack(pady=(12, 6))

        cfg = getattr(self, "_noise_config", {})
        rows = []
        models = ["none", "depolarizing", "bit_flip", "phase_flip", "amplitude_damping"]

        for q in range(self.circuit.n_qubits):
            f = ttk.Frame(win)
            f.pack(fill=tk.X, padx=12, pady=2)
            ttk.Label(f, text=f"q{q}:", width=4).pack(side=tk.LEFT)
            model_var = tk.StringVar(value=cfg.get(q, ("none", 0.0))[0] if q in cfg else "none")
            p_var     = tk.DoubleVar(value=cfg.get(q, ("none", 0.01))[1] if q in cfg else 0.01)
            cb = ttk.Combobox(f, textvariable=model_var, values=models, width=18, state="readonly")
            cb.pack(side=tk.LEFT, padx=4)
            ttk.Label(f, text="p=").pack(side=tk.LEFT)
            ttk.Entry(f, textvariable=p_var, width=6).pack(side=tk.LEFT)
            rows.append((q, model_var, p_var))

        def apply_noise():
            new_cfg = {}
            for q, mv, pv in rows:
                if mv.get() != "none":
                    new_cfg[q] = (mv.get(), float(pv.get()))
            self._noise_config = new_cfg
            self.engine.noise_config = new_cfg
            win.destroy()
            self._run_full()
            n_noisy = len(new_cfg)
            self._status_var.set(f"Noise applied to {n_noisy} qubit(s)")

        ttk.Button(win, text="Apply", command=apply_noise).pack(pady=10)

    def _clear_noise(self):
        self._noise_config = {}
        self.engine.noise_config = {}
        self._run_full()
        self._status_var.set("Noise cleared")

    # ── Circuit unitary viewer ────────────────────────────────

    def _show_circuit_unitary(self):
        U = self.engine.full_unitary(self.circuit)
        self.gm_panel.show_matrix(U, "Full circuit unitary U")
        self._status_var.set("Circuit unitary shown in Gate matrix tab")

    # ── File I/O ─────────────────────────────────────────────

    def _new_circuit(self):
        if messagebox.askyesno("New circuit", "Clear the current circuit?"):
            self.circuit.clear()
            self.engine.reset()
            self.cc.draw()
            self._update_all()
            self._status_var.set("New circuit")

    def _open_json(self):
        path = filedialog.askopenfilename(
            filetypes=[("JSON circuit", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path) as f:
                self.circuit = QuantumCircuit.from_json(f.read())
            self.engine = SimulatorEngine(self.circuit.n_qubits)
            self._qubit_var.set(self.circuit.n_qubits)
            self.cc.circuit = self.circuit
            self.cc.draw()
            self._run_full()
            self._status_var.set(f"Opened: {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Load error", str(e))

    def _save_json(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON circuit", "*.json"), ("All files", "*.*")])
        if not path:
            return
        with open(path, "w") as f:
            f.write(self.circuit.to_json())
        self._status_var.set(f"Saved: {os.path.basename(path)}")

    def _export_qasm(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".qasm",
            filetypes=[("OpenQASM", "*.qasm"), ("All files", "*.*")])
        if not path:
            return
        with open(path, "w") as f:
            f.write(self.circuit.to_qasm())
        self._status_var.set(f"Exported QASM: {os.path.basename(path)}")

    def _export_image(self):
        """Export the circuit canvas as a PNG image."""
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("All files", "*.*")])
        if not path:
            return
        try:
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches
            from quantum_engine import QuantumCircuit
            from circuit_canvas import GATE_COLORS, MARGIN_LEFT, MARGIN_TOP, WIRE_SPACING, STEP_WIDTH, GATE_W, GATE_H

            n  = self.circuit.n_qubits
            ns = max(self.circuit.n_steps() + 1, 6)
            fig_w = (MARGIN_LEFT + ns * STEP_WIDTH + 40) / 96
            fig_h = (MARGIN_TOP + n * WIRE_SPACING + 40) / 96
            fig, ax = plt.subplots(figsize=(max(fig_w, 6), max(fig_h, 3)))
            ax.set_facecolor("#0f0f1a")
            fig.patch.set_facecolor("#0f0f1a")

            scale = 0.01  # canvas px → matplotlib units
            for q in range(n):
                y = (MARGIN_TOP + q * WIRE_SPACING) * scale
                ax.axhline(y=y, color="#4a4a6a", linewidth=0.8)
                ax.text(-0.03, y, f"q{q}", color="#8888aa", fontsize=8,
                        ha="right", va="center")

            for op in self.circuit.ops:
                x  = (MARGIN_LEFT + op.step * STEP_WIDTH) * scale
                q  = op.qubits[0]
                y  = (MARGIN_TOP + q * WIRE_SPACING) * scale
                color = GATE_COLORS.get(op.name, "#555577")
                rect = mpatches.FancyBboxPatch(
                    (x - GATE_W/2*scale, y - GATE_H/2*scale),
                    GATE_W*scale, GATE_H*scale,
                    boxstyle="round,pad=0.003", facecolor=color, edgecolor="black")
                ax.add_patch(rect)
                ax.text(x, y, op.name, color="white", fontsize=6,
                        ha="center", va="center", fontweight="bold")

            total_w = (MARGIN_LEFT + ns * STEP_WIDTH + 40) * scale
            total_h = (MARGIN_TOP + n * WIRE_SPACING + 40) * scale
            ax.set_xlim(-0.1, total_w)
            ax.set_ylim(-0.05, total_h)
            ax.invert_yaxis()
            ax.axis("off")
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            self._status_var.set(f"Image saved: {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Export error", str(e))


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    app = QuantumSimApp()
    app.mainloop()
