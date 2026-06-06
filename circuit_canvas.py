"""
circuit_canvas.py
Tkinter Canvas widget for building quantum circuits visually.
Supports drag-and-drop gate placement, removal, and step-by-step highlight.
"""

import tkinter as tk
from tkinter import ttk
from typing import Callable, Optional, List, TYPE_CHECKING

if TYPE_CHECKING:
    from quantum_engine import QuantumCircuit, GateOp

# ── Layout constants ──────────────────────────────────────
WIRE_SPACING  = 60      # vertical pixels between qubit wires
STEP_WIDTH    = 70      # horizontal pixels per circuit step
MARGIN_LEFT   = 70      # left margin (qubit labels)
MARGIN_TOP    = 40      # top margin
GATE_W, GATE_H = 44, 28 # gate box dimensions

GATE_COLORS = {
    "H":       "#7c3aed",
    "X":       "#dc2626",
    "Y":       "#d97706",
    "Z":       "#0891b2",
    "S":       "#059669",
    "T":       "#db2777",
    "CNOT":    "#6366f1",
    "CX":      "#6366f1",
    "TOFFOLI": "#16a34a",
    "CCX":     "#16a34a",
    "RX":      "#b45309",
    "RY":      "#7e22ce",
    "RZ":      "#155e75",
}

WIRE_COLOR    = "#4a4a6a"
BG_COLOR      = "#0f0f1a"
LABEL_COLOR   = "#8888aa"
STEP_HL_COLOR = "#2a2a4a"  # highlighted step column background


class CircuitCanvas(ttk.Frame):
    """
    Interactive canvas showing qubit wires and draggable gate boxes.
    Fires on_change callback whenever the circuit is modified.
    """

    def __init__(self, master, circuit, on_change: Callable, **kw):
        super().__init__(master, **kw)
        self.circuit   = circuit
        self.on_change = on_change
        self._drag_gate: Optional[str] = None     # gate being dragged from palette
        self._drag_item = None                    # canvas item id during drag
        self._hovered_op: Optional["GateOp"] = None
        self._current_step: int = -1              # -1 = no highlight

        self._build_ui()
        self.draw()

    # ── UI construction ────────────────────────────────────

    def _build_ui(self):
        # Scrollable canvas
        h_scroll = ttk.Scrollbar(self, orient=tk.HORIZONTAL)
        v_scroll = ttk.Scrollbar(self, orient=tk.VERTICAL)
        self.canvas = tk.Canvas(self, bg=BG_COLOR,
                                xscrollcommand=h_scroll.set,
                                yscrollcommand=v_scroll.set)
        h_scroll.config(command=self.canvas.xview)
        v_scroll.config(command=self.canvas.yview)
        h_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        # Bindings
        self.canvas.bind("<ButtonPress-1>",   self._on_click)
        self.canvas.bind("<ButtonPress-3>",   self._on_right_click)
        self.canvas.bind("<Motion>",           self._on_motion)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

    # ── Drawing ────────────────────────────────────────────

    def draw(self):
        c = self.canvas
        c.delete("all")
        n  = self.circuit.n_qubits
        ns = max(self.circuit.n_steps() + 2, 8)  # at least 8 columns visible
        width  = MARGIN_LEFT + ns * STEP_WIDTH + 30
        height = MARGIN_TOP  + n  * WIRE_SPACING + 30
        c.config(scrollregion=(0, 0, width, height))

        # Highlighted step column
        if self._current_step >= 0:
            x1 = MARGIN_LEFT + self._current_step * STEP_WIDTH - STEP_WIDTH // 2
            x2 = x1 + STEP_WIDTH
            y1, y2 = MARGIN_TOP - 10, MARGIN_TOP + n * WIRE_SPACING + 10
            c.create_rectangle(x1, y1, x2, y2, fill=STEP_HL_COLOR, outline="")

        # Qubit wires
        for q in range(n):
            y = self._wire_y(q)
            c.create_line(MARGIN_LEFT - 20, y, width - 10, y,
                          fill=WIRE_COLOR, width=1)
            c.create_text(MARGIN_LEFT - 25, y, text=f"q{q}",
                          fill=LABEL_COLOR, anchor=tk.E, font=("Courier", 10))

        # Step column index labels
        for s in range(ns):
            x = MARGIN_LEFT + s * STEP_WIDTH
            c.create_text(x, MARGIN_TOP - 18, text=str(s),
                          fill="#555577", font=("Courier", 9))

        # Gates
        for op in self.circuit.ops:
            self._draw_op(op)

    def _wire_y(self, qubit: int) -> int:
        return MARGIN_TOP + qubit * WIRE_SPACING

    def _gate_x(self, step: int) -> int:
        return MARGIN_LEFT + step * STEP_WIDTH

    def _draw_op(self, op: "GateOp"):
        c    = self.canvas
        name = op.name
        x    = self._gate_x(op.step)

        if name in ("CNOT", "CX") and len(op.qubits) == 2:
            ctrl, tgt = op.qubits
            yc, yt = self._wire_y(ctrl), self._wire_y(tgt)
            # Connection line
            c.create_line(x, yc, x, yt, fill="#6366f1", width=2, tags=("gate",))
            # Control dot
            c.create_oval(x-6, yc-6, x+6, yc+6, fill="#6366f1", outline="", tags=("gate",))
            # Target circle with cross
            r = 14
            c.create_oval(x-r, yt-r, x+r, yt+r,
                          fill="#1e1e3a", outline="#6366f1", width=2, tags=("gate",))
            c.create_line(x-r, yt, x+r, yt, fill="#6366f1", width=1.5, tags=("gate",))
            c.create_line(x, yt-r, x, yt+r, fill="#6366f1", width=1.5, tags=("gate",))
            tag = f"op_{id(op)}"
            c.create_oval(x-r, yt-r, x+r, yt+r,
                          fill="", outline="", tags=("gate", tag))
            c.tag_bind(tag, "<ButtonPress-3>", lambda e, o=op: self._remove_op(o))
            return

        if name in ("TOFFOLI", "CCX") and len(op.qubits) == 3:
            c1, c2, tgt = op.qubits
            yc1, yc2, yt = self._wire_y(c1), self._wire_y(c2), self._wire_y(tgt)
            miny, maxy = min(yc1, yc2, yt), max(yc1, yc2, yt)
            c.create_line(x, miny, x, maxy, fill="#16a34a", width=2, tags=("gate",))
            for yc in (yc1, yc2):
                c.create_oval(x-6, yc-6, x+6, yc+6, fill="#16a34a", outline="", tags=("gate",))
            r = 14
            c.create_oval(x-r, yt-r, x+r, yt+r,
                          fill="#1e1e3a", outline="#16a34a", width=2, tags=("gate",))
            c.create_line(x-r, yt, x+r, yt, fill="#16a34a", width=1.5, tags=("gate",))
            c.create_line(x, yt-r, x, yt+r, fill="#16a34a", width=1.5, tags=("gate",))
            tag = f"op_{id(op)}"
            c.create_oval(x-r, yt-r, x+r, yt+r, fill="", outline="", tags=("gate", tag))
            c.tag_bind(tag, "<ButtonPress-3>", lambda e, o=op: self._remove_op(o))
            return

        # Single-qubit gate box
        q = op.qubits[0]
        y = self._wire_y(q)
        color = GATE_COLORS.get(name, "#555577")
        hw, hh = GATE_W // 2, GATE_H // 2
        tag = f"op_{id(op)}"
        c.create_rectangle(x - hw, y - hh, x + hw, y + hh,
                           fill=color, outline="#000000",
                           width=1, tags=("gate", tag))
        c.create_text(x, y, text=name, fill="white",
                      font=("Courier", 9, "bold"), tags=("gate", tag))
        c.tag_bind(tag, "<ButtonPress-3>", lambda e, o=op: self._remove_op(o))

    # ── Drag & drop from palette ───────────────────────────

    def start_drag(self, gate_name: str):
        """Called by the gate palette when user starts dragging."""
        self._drag_gate = gate_name

    def _on_motion(self, event):
        if self._drag_gate is None:
            return
        c = self.canvas
        cx = c.canvasx(event.x)
        cy = c.canvasy(event.y)
        if self._drag_item:
            c.delete(self._drag_item)
        color = GATE_COLORS.get(self._drag_gate, "#555577")
        hw, hh = GATE_W // 2, GATE_H // 2
        self._drag_item = c.create_rectangle(cx-hw, cy-hh, cx+hw, cy+hh,
                                             fill=color, outline="white",
                                             width=1, dash=(4, 2))
        c.create_text(cx, cy, text=self._drag_gate, fill="white",
                      font=("Courier", 9, "bold"), tags=("ghost",))

    def _on_release(self, event):
        if self._drag_gate is None:
            return
        c  = self.canvas
        cx = int(c.canvasx(event.x))
        cy = int(c.canvasy(event.y))
        if self._drag_item:
            c.delete(self._drag_item)
            self._drag_item = None
        c.delete("ghost")
        self._place_gate(self._drag_gate, cx, cy)
        self._drag_gate = None

    def _place_gate(self, name: str, cx: int, cy: int):
        """Compute qubit/step from canvas coordinates and add gate to circuit."""
        n = self.circuit.n_qubits
        # Nearest qubit wire
        qubit = round((cy - MARGIN_TOP) / WIRE_SPACING)
        qubit = max(0, min(n - 1, qubit))
        # Nearest step column
        step_float = (cx - MARGIN_LEFT) / STEP_WIDTH
        step = max(0, round(step_float))

        if name in ("CNOT", "CX"):
            ctrl = qubit
            tgt  = (qubit + 1) % n
            # Force gate at given step by using add_gate and fixing step
            op = self.circuit.add_gate("CNOT", [ctrl, tgt])
            op.step = step
        elif name in ("TOFFOLI", "CCX"):
            c1 = qubit
            c2 = (qubit + 1) % n
            tg = (qubit + 2) % n
            op = self.circuit.add_gate("TOFFOLI", [c1, c2, tg])
            op.step = step
        else:
            op = self.circuit.add_gate(name, [qubit])
            op.step = step

        self.draw()
        self.on_change()

    def _on_click(self, event):
        # Clicking on an existing gate is handled per-tag; blank click is ignored
        pass

    def _on_right_click(self, event):
        # Right-click on gate box handled by per-tag binding above
        pass

    def _remove_op(self, op: "GateOp"):
        self.circuit.remove_gate(op)
        self.draw()
        self.on_change()

    # ── Step highlight ─────────────────────────────────────

    def highlight_step(self, step: int):
        self._current_step = step
        self.draw()

    def clear_highlight(self):
        self._current_step = -1
        self.draw()


# ─────────────────────────────────────────────
# Gate Palette
# ─────────────────────────────────────────────

PALETTE_GATES = ["H", "X", "Y", "Z", "S", "T", "CNOT", "TOFFOLI", "RX", "RY", "RZ"]

class GatePalette(ttk.Frame):
    """Row of draggable gate buttons that initiate a drag onto the canvas."""

    def __init__(self, master, canvas_widget: CircuitCanvas, **kw):
        super().__init__(master, **kw)
        self.canvas_widget = canvas_widget
        self._build()

    def _build(self):
        ttk.Label(self, text="Gates:", font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(4,8))
        for name in PALETTE_GATES:
            color = GATE_COLORS.get(name, "#555577")
            btn = tk.Button(self, text=name, bg=color, fg="white",
                            font=("Courier", 8, "bold"),
                            relief="flat", bd=0, padx=6, pady=3,
                            cursor="hand2",
                            activebackground=color, activeforeground="white")
            btn.pack(side=tk.LEFT, padx=2)
            # Bind drag start
            btn.bind("<ButtonPress-1>",   lambda e, n=name: self._start(n))
            btn.bind("<B1-Motion>",        lambda e: self._relay_motion(e))
            btn.bind("<ButtonRelease-1>", lambda e: self._relay_release(e))

    def _start(self, name: str):
        self.canvas_widget.start_drag(name)

    def _relay_motion(self, event):
        # Translate motion event to canvas coordinates and relay
        cw = self.canvas_widget.canvas
        x = event.widget.winfo_rootx() + event.x - cw.winfo_rootx()
        y = event.widget.winfo_rooty() + event.y - cw.winfo_rooty()
        fake = type("E", (), {"x": x, "y": y})()
        self.canvas_widget._on_motion(fake)

    def _relay_release(self, event):
        cw = self.canvas_widget.canvas
        x = event.widget.winfo_rootx() + event.x - cw.winfo_rootx()
        y = event.widget.winfo_rooty() + event.y - cw.winfo_rooty()
        fake = type("E", (), {"x": x, "y": y})()
        self.canvas_widget._on_release(fake)
