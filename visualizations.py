"""
visualizations.py
All matplotlib-based panels embedded in Tkinter frames.
"""

import numpy as np
import tkinter as tk
from tkinter import ttk
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from quantum_engine import SimulatorEngine


# ─────────────────────────────────────────────
# Base panel
# ─────────────────────────────────────────────

class BasePanel(ttk.Frame):
    """Common base for all matplotlib-embedded panels."""

    def __init__(self, master, figsize=(5, 4), **kw):
        super().__init__(master, **kw)
        self.fig = Figure(figsize=figsize, dpi=90)
        self.fig.patch.set_facecolor("#1e1e2e")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def refresh(self):
        self.canvas.draw_idle()


# ─────────────────────────────────────────────
# Bloch Sphere
# ─────────────────────────────────────────────

class BlochSpherePanel(BasePanel):
    """3D Bloch sphere for one selected qubit."""

    def __init__(self, master, **kw):
        super().__init__(master, figsize=(4, 4), **kw)
        self.ax: Axes3D = self.fig.add_subplot(111, projection="3d")
        self._draw_sphere_skeleton()
        self.selected_qubit = 0

    def _draw_sphere_skeleton(self):
        ax = self.ax
        ax.set_facecolor("#1e1e2e")
        # Wireframe sphere
        u = np.linspace(0, 2*np.pi, 40)
        v = np.linspace(0, np.pi, 20)
        xs = np.outer(np.cos(u), np.sin(v))
        ys = np.outer(np.sin(u), np.sin(v))
        zs = np.outer(np.ones_like(u), np.cos(v))
        ax.plot_wireframe(xs, ys, zs, color="#444466", linewidth=0.3, alpha=0.5)
        # Axes lines
        for start, end, lbl, pos in [
            ([-1.3,0,0], [1.3,0,0], "x", (1.4,0,0)),
            ([0,-1.3,0], [0,1.3,0], "y", (0,1.4,0)),
            ([0,0,-1.3], [0,0,1.3], "z", (0,0,1.4)),
        ]:
            ax.plot(*zip(start, end), color="#888899", linewidth=1)
            ax.text(*pos, lbl, color="#ccccdd", fontsize=10)
        ax.set_xlim([-1.5,1.5]); ax.set_ylim([-1.5,1.5]); ax.set_zlim([-1.5,1.5])
        ax.set_title("Bloch sphere", color="#ccccdd", fontsize=10)
        ax.axis("off")

    def update(self, engine: "SimulatorEngine"):
        ax = self.ax
        # Remove old quiver if any
        while ax.collections:
            ax.collections[-1].remove()
        # Remove old quiver arrows (Line3DCollection) — rebuild from scratch
        self.ax.cla()
        self._draw_sphere_skeleton()
        x, y, z = engine.bloch_vector(self.selected_qubit)
        # Draw state vector arrow
        ax.quiver(0, 0, 0, x, y, z, color="#a855f7", linewidth=2.5,
                  arrow_length_ratio=0.15)
        # State label
        ax.text(x*1.1, y*1.1, z*1.1,
                f"({x:.2f},{y:.2f},{z:.2f})", color="#e0e0ff", fontsize=7)
        ax.set_title(f"Bloch sphere — qubit {self.selected_qubit}", color="#ccccdd", fontsize=10)
        self.refresh()


# ─────────────────────────────────────────────
# Probability Histogram
# ─────────────────────────────────────────────

class ProbabilityHistogram(BasePanel):
    """Bar chart of measurement probabilities."""

    def __init__(self, master, **kw):
        super().__init__(master, figsize=(5, 3), **kw)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#1e1e2e")

    def update(self, engine: "SimulatorEngine"):
        ax = self.ax
        ax.cla()
        ax.set_facecolor("#1e1e2e")
        probs = engine.probabilities
        n     = engine.n_qubits
        labels = [format(i, f"0{n}b") for i in range(len(probs))]
        colors = ["#a855f7" if p > 0.01 else "#444455" for p in probs]
        ax.bar(range(len(probs)), probs, color=colors, edgecolor="none")
        # Only show x-labels if few states
        if len(labels) <= 16:
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, fontsize=7, color="#aaaacc")
        else:
            ax.set_xticks([])
        ax.set_ylim(0, 1.05)
        ax.set_title("Measurement probabilities", color="#ccccdd", fontsize=10)
        ax.set_ylabel("P", color="#aaaacc", fontsize=9)
        ax.tick_params(colors="#aaaacc")
        for spine in ax.spines.values():
            spine.set_color("#444455")
        self.refresh()


# ─────────────────────────────────────────────
# State Vector Table
# ─────────────────────────────────────────────

class StateVectorPanel(ttk.Frame):
    """Scrollable table: basis state | amplitude | phase | probability."""

    COLS = ("State", "Re(α)", "Im(α)", "Phase (°)", "P")

    def __init__(self, master, **kw):
        super().__init__(master, **kw)
        self._build_table()

    def _build_table(self):
        scrollbar = ttk.Scrollbar(self, orient=tk.VERTICAL)
        self.tree = ttk.Treeview(self, columns=self.COLS, show="headings",
                                 yscrollcommand=scrollbar.set, height=8)
        scrollbar.config(command=self.tree.yview)
        for col in self.COLS:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=80, anchor=tk.CENTER)
        self.tree.column("State", width=60)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def update(self, engine: "SimulatorEngine"):
        for row in self.tree.get_children():
            self.tree.delete(row)
        n    = engine.n_qubits
        probs = engine.probabilities
        sv   = engine.state_vector
        for i in range(engine.dim):
            label = format(i, f"0{n}b")
            if sv is not None:
                a  = sv[i]
                re = f"{np.real(a):.4f}"
                im = f"{np.imag(a):.4f}"
                ph = f"{np.degrees(np.angle(a)):.1f}"
            else:
                re = im = ph = "—"
            p = f"{probs[i]:.4f}"
            tag = "highlight" if probs[i] > 0.01 else ""
            self.tree.insert("", tk.END, values=(label, re, im, ph, p), tags=(tag,))
        self.tree.tag_configure("highlight", foreground="#a855f7")


# ─────────────────────────────────────────────
# Density Matrix Heatmap
# ─────────────────────────────────────────────

class DensityMatrixPanel(BasePanel):
    """Heatmap of |ρ_ij| values."""

    def __init__(self, master, **kw):
        super().__init__(master, figsize=(4, 3.5), **kw)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#1e1e2e")

    def update(self, engine: "SimulatorEngine"):
        ax = self.ax
        ax.cla()
        ax.set_facecolor("#1e1e2e")
        rho = np.abs(engine.rho)
        # Truncate to first 16x16 for readability when n_qubits > 4
        cap = min(rho.shape[0], 16)
        rho = rho[:cap, :cap]
        im = ax.imshow(rho, cmap="magma", vmin=0, vmax=1,
                       interpolation="nearest", aspect="auto")
        self.fig.colorbar(im, ax=ax, fraction=0.03)
        ax.set_title("|ρ| density matrix", color="#ccccdd", fontsize=10)
        ax.tick_params(colors="#aaaacc", labelsize=7)
        for spine in ax.spines.values():
            spine.set_color("#444455")
        self.refresh()


# ─────────────────────────────────────────────
# Entanglement metrics panel
# ─────────────────────────────────────────────

class EntanglementPanel(ttk.Frame):
    """Shows von Neumann entropy per qubit + concurrence for 2-qubit circuits."""

    def __init__(self, master, **kw):
        super().__init__(master, **kw)
        self._build()

    def _build(self):
        ttk.Label(self, text="Entanglement metrics", font=("Segoe UI", 11, "bold")).pack(pady=(8, 4))
        self.text = tk.Text(self, height=10, font=("Courier", 9),
                            bg="#1e1e2e", fg="#ccccdd",
                            insertbackground="white", relief="flat")
        self.text.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)

    def update(self, engine: "SimulatorEngine"):
        self.text.config(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        lines = ["Von Neumann entropy S(ρ_q) per qubit:\n"]
        for q in range(engine.n_qubits):
            s = engine.von_neumann_entropy(q)
            bar = "█" * int(s * 20) + "░" * (20 - int(s * 20))
            lines.append(f"  q{q}: {s:.4f}  {bar}")
        if engine.n_qubits == 2:
            c = engine.concurrence()
            lines.append(f"\nConcurrence (2-qubit): {c:.4f}")
            lines.append("(0 = separable, 1 = maximally entangled)")
        self.text.insert(tk.END, "\n".join(lines))
        self.text.config(state=tk.DISABLED)


# ─────────────────────────────────────────────
# Gate matrix viewer
# ─────────────────────────────────────────────

class GateMatrixPanel(ttk.Frame):
    """Shows the unitary matrix of a selected gate or the full circuit."""

    def __init__(self, master, **kw):
        super().__init__(master, **kw)
        self._build()

    def _build(self):
        ttk.Label(self, text="Gate / circuit matrix", font=("Segoe UI", 11, "bold")).pack(pady=(8, 4))
        self.text = tk.Text(self, height=14, font=("Courier", 8),
                            bg="#1e1e2e", fg="#ccccdd",
                            insertbackground="white", relief="flat",
                            wrap=tk.NONE)
        sx = ttk.Scrollbar(self, orient=tk.HORIZONTAL, command=self.text.xview)
        sy = ttk.Scrollbar(self, orient=tk.VERTICAL,   command=self.text.yview)
        self.text.config(xscrollcommand=sx.set, yscrollcommand=sy.set)
        sy.pack(side=tk.RIGHT, fill=tk.Y)
        sx.pack(side=tk.BOTTOM, fill=tk.X)
        self.text.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)

    def show_matrix(self, matrix: np.ndarray, title: str = ""):
        self.text.config(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        if title:
            self.text.insert(tk.END, f"{title}\n{'─'*40}\n")
        n = matrix.shape[0]
        for row in matrix:
            vals = []
            for v in row:
                r, i = np.real(v), np.imag(v)
                if abs(i) < 1e-10:
                    vals.append(f"{r:+.3f}     ")
                elif abs(r) < 1e-10:
                    vals.append(f"{i:+.3f}j    ")
                else:
                    vals.append(f"{r:+.3f}{i:+.3f}j")
            self.text.insert(tk.END, "  ".join(vals) + "\n")
        self.text.config(state=tk.DISABLED)


# ─────────────────────────────────────────────
# Shot statistics panel
# ─────────────────────────────────────────────

class ShotStatsPanel(BasePanel):
    """Bar chart of repeated-shot measurement results."""

    def __init__(self, master, **kw):
        super().__init__(master, figsize=(5, 3), **kw)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#1e1e2e")

    def show_counts(self, counts: dict, n_qubits: int, n_shots: int):
        ax = self.ax
        ax.cla()
        ax.set_facecolor("#1e1e2e")
        states = sorted(counts.keys())
        values = [counts[s] for s in states]
        labels = [format(s, f"0{n_qubits}b") for s in states]
        ax.bar(range(len(states)), values, color="#22d3ee", edgecolor="none")
        ax.set_xticks(range(len(states)))
        ax.set_xticklabels(labels, rotation=45, fontsize=7, color="#aaaacc")
        ax.set_title(f"Shot statistics  ({n_shots} shots)", color="#ccccdd", fontsize=10)
        ax.set_ylabel("Counts", color="#aaaacc", fontsize=9)
        ax.tick_params(colors="#aaaacc")
        for spine in ax.spines.values():
            spine.set_color("#444455")
        self.refresh()
