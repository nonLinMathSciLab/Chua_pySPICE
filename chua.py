"""PySpice builders and analysis helpers for Chua's circuit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import os
import sys
import warnings

import numpy as np


@dataclass(frozen=True)
class ChuaCircuitParameters:
    """Physical component values for the base Chua circuit."""

    c1_nf: float = 10.0
    c2_nf: float = 100.0
    l_mh: float = 18.0
    r_ohm: float = 1800.0
    inductor_series_ohm: float = 13.5
    initial_vc1_v: float = 2.0
    initial_vc2_v: float = 0.0


@dataclass(frozen=True)
class OpAmpDiodeParameters:
    """Kennedy-style two-op-amp nonlinear resistor values."""

    r1_ohm: float = 220.0
    r2_ohm: float = 220.0
    r3_ohm: float = 2200.0
    r4_ohm: float = 22000.0
    r5_ohm: float = 22000.0
    r6_ohm: float = 3300.0
    esat_v: float = 8.3
    gain: float = 1e5


@dataclass(frozen=True)
class SimulationParameters:
    """Transient simulation controls."""

    step_us: float = 5.0
    end_ms: float = 100.0
    max_step_us: float = 5.0
    discard_ms: float = 20.0
    method: str = "gear"
    maxord: int = 2
    reltol: float = 1e-4
    abstol: float = 1e-9
    vntol: float = 1e-6
    gmin: float = 1e-12


def opamp_equivalent_breakpoints_and_slopes(
    params: OpAmpDiodeParameters,
) -> dict[str, float]:
    """Return the five-segment Chua diode slopes implied by the op-amp network."""

    bp_inner = params.r6_ohm / (params.r5_ohm + params.r6_ohm) * params.esat_v
    bp_outer = params.r3_ohm / (params.r2_ohm + params.r3_ohm) * params.esat_v
    m_inner = -1.0 / params.r3_ohm - 1.0 / params.r6_ohm
    m_middle = -1.0 / params.r3_ohm + 1.0 / params.r4_ohm
    m_outer = 1.0 / params.r1_ohm + 1.0 / params.r4_ohm
    return {
        "bp_inner_v": bp_inner,
        "bp_outer_v": bp_outer,
        "m_inner_s": m_inner,
        "m_middle_s": m_middle,
        "m_outer_s": m_outer,
    }


def five_segment_current(v: float, params: OpAmpDiodeParameters | None = None) -> float:
    """Evaluate the odd-symmetric five-segment Chua diode current."""

    values = opamp_equivalent_breakpoints_and_slopes(params or OpAmpDiodeParameters())
    bp_inner = values["bp_inner_v"]
    bp_outer = values["bp_outer_v"]
    m_inner = values["m_inner_s"]
    m_middle = values["m_middle_s"]
    m_outer = values["m_outer_s"]

    sign = 1.0 if v >= 0.0 else -1.0
    av = abs(v)
    if av <= bp_inner:
        return m_inner * v
    inner_i = m_inner * bp_inner
    if av <= bp_outer:
        return sign * (inner_i + m_middle * (av - bp_inner))
    outer_start_i = inner_i + m_middle * (bp_outer - bp_inner)
    return sign * (outer_start_i + m_outer * (av - bp_outer))


def five_segment_pwl_expression(
    voltage_expression: str = "V(vc1)",
    params: OpAmpDiodeParameters | None = None,
    outer_voltage_v: float = 20.0,
) -> str:
    """Build an ngspice ``pwl`` expression for a behavioral current source."""

    values = opamp_equivalent_breakpoints_and_slopes(params or OpAmpDiodeParameters())
    bp_inner = values["bp_inner_v"]
    bp_outer = values["bp_outer_v"]
    points = [
        -outer_voltage_v,
        five_segment_current(-outer_voltage_v, params),
        -bp_outer,
        five_segment_current(-bp_outer, params),
        -bp_inner,
        five_segment_current(-bp_inner, params),
        0.0,
        0.0,
        bp_inner,
        five_segment_current(bp_inner, params),
        bp_outer,
        five_segment_current(bp_outer, params),
        outer_voltage_v,
        five_segment_current(outer_voltage_v, params),
    ]
    return f"pwl({voltage_expression}, " + ", ".join(f"{value:.12g}" for value in points) + ")"


def three_segment_abs_expression(
    voltage_expression: str = "V(vc1)",
    m0_s: float = -0.409e-3,
    m1_s: float = -0.756e-3,
    bp_v: float = 1.08,
) -> str:
    """Build the canonical three-segment expression.

    This expression is useful as a reference, but the five-segment PWL expression is
    the default simulation path because it includes eventual passivity.
    """

    return (
        f"({m1_s})*{voltage_expression}"
        f"+0.5*({m0_s - m1_s})"
        f"*(abs({voltage_expression}+{bp_v})-abs({voltage_expression}-{bp_v}))"
    )


def build_piecewise_chua_circuit(
    circuit_params: ChuaCircuitParameters | None = None,
    diode_params: OpAmpDiodeParameters | None = None,
    simulation_params: SimulationParameters | None = None,
):
    """Build Chua's circuit with the diode as a PySpice behavioral current source."""

    from PySpice.Spice.Netlist import Circuit

    cp = circuit_params or ChuaCircuitParameters()
    dp = diode_params or OpAmpDiodeParameters()
    sp = simulation_params or SimulationParameters()

    circuit = Circuit("Chua piecewise diode")
    _add_simulation_options(circuit, sp)
    _add_base_chua_elements(circuit, cp)
    circuit.B("chua", "vc1", circuit.gnd, current_expression=five_segment_pwl_expression("V(vc1)", dp))
    circuit.raw_spice += f".ic v(vc1)={cp.initial_vc1_v} v(vc2)={cp.initial_vc2_v}\n"
    return circuit


def build_opamp_chua_circuit(
    circuit_params: ChuaCircuitParameters | None = None,
    diode_params: OpAmpDiodeParameters | None = None,
    simulation_params: SimulationParameters | None = None,
):
    """Build Chua's circuit with the nonlinear resistor made from op-amp models and resistors."""

    from PySpice.Spice.Netlist import Circuit
    from PySpice.Unit import u_Ohm

    cp = circuit_params or ChuaCircuitParameters()
    dp = diode_params or OpAmpDiodeParameters()
    sp = simulation_params or SimulationParameters()

    circuit = Circuit("Chua op-amp diode")
    _add_simulation_options(circuit, sp)
    _add_base_chua_elements(circuit, cp)

    # The saturated VCVS approximates each op amp's transfer curve. The sign is
    # chosen to match the negative-resistance-converter orientation in Kennedy's deck.
    circuit.B(
        "op1",
        "op1out",
        circuit.gnd,
        voltage_expression=_saturated_opamp_expression("vc1", "op1neg", dp),
    )
    circuit.R(1, "vc1", "op1out", dp.r1_ohm @ u_Ohm)
    circuit.R(2, "op1out", "op1neg", dp.r2_ohm @ u_Ohm)
    circuit.R(3, "op1neg", circuit.gnd, dp.r3_ohm @ u_Ohm)

    circuit.B(
        "op2",
        "op2out",
        circuit.gnd,
        voltage_expression=_saturated_opamp_expression("vc1", "op2neg", dp),
    )
    circuit.R(4, "vc1", "op2out", dp.r4_ohm @ u_Ohm)
    circuit.R(5, "op2out", "op2neg", dp.r5_ohm @ u_Ohm)
    circuit.R(6, "op2neg", circuit.gnd, dp.r6_ohm @ u_Ohm)

    op1out, op1neg = _nrc_initial_nodes(cp.initial_vc1_v, dp.r2_ohm, dp.r3_ohm, dp.esat_v)
    op2out, op2neg = _nrc_initial_nodes(cp.initial_vc1_v, dp.r5_ohm, dp.r6_ohm, dp.esat_v)
    circuit.raw_spice += (
        f".ic v(vc1)={cp.initial_vc1_v} v(vc2)={cp.initial_vc2_v} "
        f"v(op1out)={op1out} v(op1neg)={op1neg} "
        f"v(op2out)={op2out} v(op2neg)={op2neg}\n"
    )
    return circuit


def simulate_circuit(circuit, simulation_params: SimulationParameters | None = None) -> dict[str, np.ndarray]:
    """Run transient analysis and return the main state vectors."""

    from PySpice.Unit import u_ms, u_us

    sp = simulation_params or SimulationParameters()
    simulator = circuit.simulator(temperature=25, nominal_temperature=25)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        analysis = simulator.transient(
            step_time=sp.step_us @ u_us,
            end_time=sp.end_ms @ u_ms,
            max_time=sp.max_step_us @ u_us,
            use_initial_condition=True,
        )
    time_s = np.asarray(analysis.time, dtype=float)
    vc1 = np.asarray(analysis["vc1"], dtype=float)
    vc2 = np.asarray(analysis["vc2"], dtype=float)
    l_current = np.asarray(analysis.branches["l1"], dtype=float)
    return {"time_s": time_s, "vc1_v": vc1, "vc2_v": vc2, "il_a": l_current}


def run_chua_case(
    r_ohm: float = 1800.0,
    c1_nf: float = 10.0,
    diode_model: str = "piecewise",
    diode_params: OpAmpDiodeParameters | None = None,
    simulation_params: SimulationParameters | None = None,
) -> dict:
    """Build, simulate, and summarize one Chua circuit case.

    ``diode_model="piecewise"`` is the most robust choice for interactive sweeps.
    ``diode_model="opamp"`` uses the expanded two-op-amp behavioral model.
    """

    dp = diode_params or OpAmpDiodeParameters()
    sp = simulation_params or SimulationParameters()
    cp = ChuaCircuitParameters(r_ohm=float(r_ohm), c1_nf=float(c1_nf))
    if diode_model == "piecewise":
        circuit = build_piecewise_chua_circuit(cp, dp, sp)
    elif diode_model == "opamp":
        circuit = build_opamp_chua_circuit(cp, dp, sp)
    else:
        raise ValueError("diode_model must be 'piecewise' or 'opamp'")

    data = simulate_circuit(circuit, sp)
    metrics = compute_metrics(data, sp)
    return {
        "r_ohm": float(r_ohm),
        "c1_nf": float(c1_nf),
        "diode_model": diode_model,
        "circuit": circuit,
        "data": data,
        "metrics": metrics,
        "label": classify_observation(metrics),
        "peaks": local_maxima_after_discard(data, sp),
        "simulation_params": sp,
    }


def sweep_r(
    r_values_ohm,
    c1_nf: float = 10.0,
    diode_model: str = "piecewise",
    diode_params: OpAmpDiodeParameters | None = None,
    simulation_params: SimulationParameters | None = None,
) -> list[dict]:
    """Run an R sweep and keep failures as rows for notebook inspection."""

    rows = []
    for r_ohm in r_values_ohm:
        try:
            row = run_chua_case(
                r_ohm=float(r_ohm),
                c1_nf=c1_nf,
                diode_model=diode_model,
                diode_params=diode_params,
                simulation_params=simulation_params,
            )
            row["ok"] = True
        except Exception as exc:  # noqa: BLE001 - notebook helper should report all simulator failures
            row = {
                "r_ohm": float(r_ohm),
                "c1_nf": float(c1_nf),
                "diode_model": diode_model,
                "ok": False,
                "label": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "peaks": np.array([]),
            }
        rows.append(row)
    return rows


def sweep_c1(
    c1_values_nf,
    r_ohm: float = 1800.0,
    diode_model: str = "piecewise",
    diode_params: OpAmpDiodeParameters | None = None,
    simulation_params: SimulationParameters | None = None,
) -> list[dict]:
    """Run a C1 sweep and keep failures as rows for notebook inspection."""

    rows = []
    for c1_nf in c1_values_nf:
        try:
            row = run_chua_case(
                r_ohm=r_ohm,
                c1_nf=float(c1_nf),
                diode_model=diode_model,
                diode_params=diode_params,
                simulation_params=simulation_params,
            )
            row["ok"] = True
        except Exception as exc:  # noqa: BLE001 - notebook helper should report all simulator failures
            row = {
                "r_ohm": float(r_ohm),
                "c1_nf": float(c1_nf),
                "diode_model": diode_model,
                "ok": False,
                "label": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "peaks": np.array([]),
            }
        rows.append(row)
    return rows


def local_maxima_after_discard(
    data: dict[str, np.ndarray],
    simulation_params: SimulationParameters | None = None,
    key: str = "vc1_v",
    max_points: int = 120,
    relative_prominence: float = 0.02,
) -> np.ndarray:
    """Return local maxima after the transient discard window.

    This small NumPy-only peak picker is intended for visual bifurcation diagrams,
    not for rigorous nonlinear-dynamics classification.
    """

    sp = simulation_params or SimulationParameters()
    time_s = data["time_s"]
    y = data[key][time_s >= sp.discard_ms * 1e-3]
    if len(y) < 3:
        return np.array([])

    peak_mask = (y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])
    peaks = y[1:-1][peak_mask]
    if len(peaks) == 0:
        return peaks

    span = float(np.ptp(y))
    if span > 0.0:
        threshold = float(np.min(y)) + relative_prominence * span
        peaks = peaks[peaks >= threshold]

    if len(peaks) > max_points:
        peaks = peaks[-max_points:]
    return peaks


def plot_bifurcation(sweep_rows: list[dict], parameter: str):
    """Plot local maxima of vC1 for an R or C1 sweep."""

    plt = _pyplot()

    if parameter not in {"r_ohm", "c1_nf"}:
        raise ValueError("parameter must be 'r_ohm' or 'c1_nf'")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for row in sweep_rows:
        if not row.get("ok", False):
            continue
        peaks = row["peaks"]
        ax.scatter(np.full_like(peaks, row[parameter], dtype=float), peaks, s=9, color="black", alpha=0.55)

    ax.set_xlabel("R [ohm]" if parameter == "r_ohm" else "C1 [nF]")
    ax.set_ylabel("local maxima of vC1 [V]")
    ax.set_title("Bifurcation-style peak plot")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def plot_representative_timeseries(
    sweep_rows: list[dict],
    parameter: str,
    values: list[float] | None = None,
    max_points: int = 4000,
):
    """Plot vC1 and vC2 time series for representative sweep rows."""

    plt = _pyplot()

    selected_rows = representative_rows(sweep_rows, parameter, values)
    fig, axes = plt.subplots(len(selected_rows), 1, figsize=(10, 2.7 * len(selected_rows)), squeeze=False)

    for ax, row in zip(axes.flat, selected_rows, strict=False):
        data = post_discard_data(row, max_points=max_points)
        ax.plot(data["time_ms"], data["vc1_v"], lw=0.8, label="vC1")
        ax.plot(data["time_ms"], data["vc2_v"], lw=0.8, label="vC2")
        ax.set_title(_row_title(row, parameter))
        ax.set_xlabel("time [ms]")
        ax.set_ylabel("voltage [V]")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.25)

    fig.tight_layout()
    return fig


def plot_representative_xy(
    sweep_rows: list[dict],
    parameter: str,
    values: list[float] | None = None,
    max_points: int = 3000,
):
    """Plot vC1-vC2 trajectories for representative sweep rows."""

    plt = _pyplot()

    selected_rows = representative_rows(sweep_rows, parameter, values)
    cols = min(2, len(selected_rows))
    rows = int(math.ceil(len(selected_rows) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols, 4.5 * rows), squeeze=False)

    for ax, row in zip(axes.flat, selected_rows, strict=False):
        data = post_discard_data(row, max_points=max_points)
        ax.plot(data["vc1_v"], data["vc2_v"], lw=0.5)
        ax.set_title(_row_title(row, parameter))
        ax.set_xlabel("vC1 [V]")
        ax.set_ylabel("vC2 [V]")
        ax.grid(True, alpha=0.25)

    for ax in axes.flat[len(selected_rows) :]:
        ax.axis("off")

    fig.tight_layout()
    return fig


def plot_representative_3d(
    sweep_rows: list[dict],
    parameter: str,
    values: list[float] | None = None,
    max_points: int = 2500,
):
    """Plot representative vC1-vC2-iL trajectories with Plotly."""

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    selected_rows = representative_rows(sweep_rows, parameter, values)
    cols = min(2, len(selected_rows))
    rows = int(math.ceil(len(selected_rows) / cols))
    specs = [[{"type": "scene"} for _ in range(cols)] for _ in range(rows)]
    titles = [_row_title(row, parameter) for row in selected_rows]

    fig = make_subplots(rows=rows, cols=cols, specs=specs, subplot_titles=titles)
    for index, row in enumerate(selected_rows):
        data = post_discard_data(row, max_points=max_points)
        subplot_row = index // cols + 1
        subplot_col = index % cols + 1
        fig.add_trace(
            go.Scatter3d(
                x=data["vc1_v"],
                y=data["vc2_v"],
                z=data["il_ma"],
                mode="lines",
                line={"width": 0.5},
                showlegend=False,
            ),
            row=subplot_row,
            col=subplot_col,
        )

    fig.update_layout(height=360 * rows, margin={"l": 0, "r": 0, "t": 55, "b": 0})
    for scene_name in [name for name in fig.layout if str(name).startswith("scene")]:
        fig.layout[scene_name].update(
            xaxis_title="vC1 [V]",
            yaxis_title="vC2 [V]",
            zaxis_title="iL [mA]",
        )
    return fig


def representative_rows(sweep_rows: list[dict], parameter: str, values: list[float] | None = None) -> list[dict]:
    """Select successful rows nearest to requested parameter values."""

    if parameter not in {"r_ohm", "c1_nf"}:
        raise ValueError("parameter must be 'r_ohm' or 'c1_nf'")

    ok_rows = [row for row in sweep_rows if row.get("ok", False)]
    if not ok_rows:
        return []

    if values is None:
        indices = np.linspace(0, len(ok_rows) - 1, min(4, len(ok_rows)), dtype=int)
        return [ok_rows[int(index)] for index in indices]

    selected = []
    used = set()
    for value in values:
        nearest_index, nearest_row = min(
            enumerate(ok_rows),
            key=lambda item: abs(float(item[1][parameter]) - float(value)),
        )
        if nearest_index not in used:
            selected.append(nearest_row)
            used.add(nearest_index)
    return selected


def post_discard_data(row: dict, max_points: int = 3000) -> dict[str, np.ndarray]:
    """Return downsampled post-discard trajectory arrays from a sweep row."""

    data = row["data"]
    simulation_params = row["simulation_params"]
    mask = data["time_s"] >= simulation_params.discard_ms * 1e-3
    indices = np.flatnonzero(mask)
    if len(indices) > max_points:
        indices = indices[np.linspace(0, len(indices) - 1, max_points, dtype=int)]
    return {
        "time_ms": data["time_s"][indices] * 1e3,
        "vc1_v": data["vc1_v"][indices],
        "vc2_v": data["vc2_v"][indices],
        "il_ma": data["il_a"][indices] * 1e3,
    }


def compute_metrics(data: dict[str, np.ndarray], simulation_params: SimulationParameters | None = None) -> dict[str, float]:
    """Compute lightweight amplitude diagnostics."""

    sp = simulation_params or SimulationParameters()
    time_s = data["time_s"]
    vc1 = data["vc1_v"]
    mask = time_s >= sp.discard_ms * 1e-3
    if mask.sum() < 8:
        mask = np.ones_like(time_s, dtype=bool)
    x = vc1[mask]
    centered = x - np.mean(x)

    sign_changes = int(np.sum(np.diff(np.signbit(centered)) != 0))
    peak_to_peak = float(np.ptp(x))
    rms = float(np.sqrt(np.mean(centered**2)))
    positive_fraction = float(np.mean(x > 0.0))
    return {
        "samples": int(len(time_s)),
        "post_discard_samples": int(len(x)),
        "vc1_min_v": float(np.min(x)),
        "vc1_max_v": float(np.max(x)),
        "vc1_peak_to_peak_v": peak_to_peak,
        "vc1_rms_v": rms,
        "vc1_positive_fraction": positive_fraction,
        "vc1_zero_crossings": sign_changes,
    }


def classify_observation(metrics: dict[str, float]) -> str:
    """Assign a simple amplitude label."""

    if metrics["vc1_peak_to_peak_v"] < 0.2:
        return "settled"
    return "oscillating"


def _row_title(row: dict, parameter: str) -> str:
    if parameter == "r_ohm":
        return f"R={row['r_ohm']:.0f} ohm"
    return f"C1={row['c1_nf']:.2f} nF"


def plot_piecewise_circuit_diagram(
    save_path: Path | None = None,
    circuit_params: ChuaCircuitParameters | None = None,
    diode_label: str = "Bchua\nI = g(VC1)",
    title: str = "Chua circuit with behavioral current source",
):
    """Draw a compact schematic of the behavioral-current-source Chua circuit."""

    plt = _pyplot()

    cp = circuit_params or ChuaCircuitParameters()
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    _setup_schematic_axes(ax)

    ground_y = 0.0
    vc1 = (2.0, 3.0)
    vc2 = (5.5, 3.0)
    ax.plot([vc1[0], vc2[0]], [vc1[1], vc2[1]], color="black", lw=1.6)
    _draw_resistor(ax, (3.0, 3.0), (4.5, 3.0), f"R = {cp.r_ohm:.0f} ohm")

    ax.plot([vc1[0], vc1[0]], [3.0, 2.35], color="black", lw=1.6)
    _draw_capacitor(ax, (vc1[0], 2.35), (vc1[0], 0.75), f"C1 = {cp.c1_nf:g} nF")
    _draw_ground(ax, vc1[0], ground_y)

    ax.plot([vc2[0], vc2[0]], [3.0, 2.35], color="black", lw=1.6)
    _draw_capacitor(ax, (vc2[0], 2.35), (vc2[0], 0.75), f"C2 = {cp.c2_nf:g} nF")
    _draw_ground(ax, vc2[0], ground_y)

    _draw_behavioral_current_source(ax, (1.0, 2.1), (1.0, 0.75), diode_label)
    ax.plot([1.0, vc1[0]], [2.1, 3.0], color="black", lw=1.6)
    _draw_ground(ax, 1.0, ground_y)

    _draw_inductor(ax, (6.6, 3.0), (6.6, 1.6), f"L = {cp.l_mh:g} mH")
    _draw_resistor(ax, (6.6, 1.45), (6.6, 0.65), f"RL = {cp.inductor_series_ohm:g} ohm")
    ax.plot([vc2[0], 6.6], [vc2[1], 3.0], color="black", lw=1.6)
    _draw_ground(ax, 6.6, ground_y)

    ax.text(vc1[0], 3.25, "vc1", ha="center", va="bottom", fontsize=11)
    ax.text(vc2[0], 3.25, "vc2", ha="center", va="bottom", fontsize=11)
    ax.set_title(title)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180)
    return fig


def plot_opamp_diode_diagram(
    save_path: Path | None = None,
    diode_params: OpAmpDiodeParameters | None = None,
):
    """Draw the two negative-resistance converters used for the op-amp diode."""

    plt = _pyplot()

    dp = diode_params or OpAmpDiodeParameters()
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    _setup_schematic_axes(ax)
    ax.set_ylim(-1.3, 3.8)

    ax.text(0.8, 3.1, "vc1", ha="center", fontsize=11)
    ax.plot([0.8, 1.4], [3.0, 3.0], color="black", lw=1.6)
    _draw_nrc(ax, 1.4, 2.1, "A1", dp.r1_ohm, dp.r2_ohm, dp.r3_ohm)
    _draw_nrc(ax, 1.4, 0.65, "A2", dp.r4_ohm, dp.r5_ohm, dp.r6_ohm)
    ax.plot([0.8, 1.4], [1.55, 1.55], color="black", lw=1.6)
    ax.plot([0.8, 0.8], [1.55, 3.0], color="black", lw=1.6)
    ax.text(4.9, 3.35, f"op-amp saturation: +/- {dp.esat_v:g} V", ha="center", fontsize=10)
    ax.text(4.9, 3.0, "two NRC branches in parallel implement Chua diode", ha="center", fontsize=10)
    ax.set_title("Op-amp and resistor realization of Chua diode")
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180)
    return fig


def _pyplot():
    """Import pyplot without overriding an active notebook backend."""

    import matplotlib

    if "matplotlib.pyplot" not in sys.modules and "DISPLAY" not in os.environ and "MPLBACKEND" not in os.environ:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _add_base_chua_elements(circuit, params: ChuaCircuitParameters) -> None:
    from PySpice.Unit import u_mH, u_nF, u_Ohm

    circuit.R("couple", "vc2", "vc1", params.r_ohm @ u_Ohm)
    circuit.C(1, "vc1", circuit.gnd, params.c1_nf @ u_nF)
    circuit.C(2, "vc2", circuit.gnd, params.c2_nf @ u_nF)
    circuit.L(1, "vc2", "lser", params.l_mh @ u_mH)
    circuit.R("lser", "lser", circuit.gnd, params.inductor_series_ohm @ u_Ohm)


def _add_simulation_options(circuit, params: SimulationParameters) -> None:
    circuit.raw_spice += (
        f".options method={params.method} maxord={params.maxord} "
        f"reltol={params.reltol} abstol={params.abstol} "
        f"vntol={params.vntol} gmin={params.gmin}\n"
    )


def _saturated_opamp_expression(non_inverting_node: str, inverting_node: str, params: OpAmpDiodeParameters) -> str:
    vd = f"V({non_inverting_node},{inverting_node})"
    return f"min(max({params.gain}*{vd}, {-params.esat_v}), {params.esat_v})"


def _nrc_initial_nodes(v_input: float, feedback_ohm: float, ground_ohm: float, esat_v: float) -> tuple[float, float]:
    breakpoint = ground_ohm / (feedback_ohm + ground_ohm) * esat_v
    if abs(v_input) <= breakpoint:
        return v_input * (1.0 + feedback_ohm / ground_ohm), v_input
    output = math.copysign(esat_v, v_input)
    negative_input = output * ground_ohm / (feedback_ohm + ground_ohm)
    return output, negative_input


def _setup_schematic_axes(ax) -> None:
    ax.set_xlim(0.0, 7.6)
    ax.set_ylim(-0.25, 3.8)
    ax.set_aspect("equal")
    ax.axis("off")


def _draw_ground(ax, x: float, y: float) -> None:
    ax.plot([x, x], [y + 0.15, y + 0.4], color="black", lw=1.4)
    ax.plot([x - 0.25, x + 0.25], [y + 0.15, y + 0.15], color="black", lw=1.4)
    ax.plot([x - 0.16, x + 0.16], [y + 0.07, y + 0.07], color="black", lw=1.2)
    ax.plot([x - 0.08, x + 0.08], [y, y], color="black", lw=1.0)


def _draw_capacitor(ax, start: tuple[float, float], end: tuple[float, float], label: str) -> None:
    x = start[0]
    ax.plot([x, x], [start[1], start[1] - 0.45], color="black", lw=1.4)
    ax.plot([x - 0.32, x + 0.32], [start[1] - 0.45, start[1] - 0.45], color="black", lw=1.4)
    ax.plot([x - 0.32, x + 0.32], [start[1] - 0.65, start[1] - 0.65], color="black", lw=1.4)
    ax.plot([x, x], [start[1] - 0.65, end[1]], color="black", lw=1.4)
    ax.text(x + 0.42, (start[1] + end[1]) / 2, label, va="center", fontsize=9)


def _draw_resistor(ax, start: tuple[float, float], end: tuple[float, float], label: str) -> None:
    x1, y1 = start
    x2, y2 = end
    if abs(y2 - y1) < abs(x2 - x1):
        xs = np.linspace(x1, x2, 9)
        ys = np.array([y1, y1 + 0.13, y1 - 0.13, y1 + 0.13, y1 - 0.13, y1 + 0.13, y1 - 0.13, y1 + 0.13, y1])
        ax.plot(xs, ys, color="black", lw=1.4)
        ax.text((x1 + x2) / 2, y1 + 0.34, label, ha="center", fontsize=9)
    else:
        ys = np.linspace(y1, y2, 9)
        xs = np.array([x1, x1 + 0.13, x1 - 0.13, x1 + 0.13, x1 - 0.13, x1 + 0.13, x1 - 0.13, x1 + 0.13, x1])
        ax.plot(xs, ys, color="black", lw=1.4)
        ax.text(x1 + 0.38, (y1 + y2) / 2, label, va="center", fontsize=9)


def _draw_inductor(ax, start: tuple[float, float], end: tuple[float, float], label: str) -> None:
    x = start[0]
    top = start[1]
    ax.plot([x, x], [top, top - 0.18], color="black", lw=1.4)
    y = np.linspace(top - 0.18, end[1], 120)
    phase = np.linspace(0, 5 * np.pi, len(y))
    ax.plot(x + 0.18 * np.sin(phase), y, color="black", lw=1.4)
    ax.text(x + 0.42, (start[1] + end[1]) / 2, label, va="center", fontsize=9)


def _draw_behavioral_current_source(ax, start: tuple[float, float], end: tuple[float, float], label: str) -> None:
    import matplotlib.pyplot as plt

    x = start[0]
    cy = (start[1] + end[1]) / 2
    radius = 0.32
    ax.plot([x, x], [start[1], cy + radius], color="black", lw=1.4)
    ax.plot([x, x], [cy - radius, end[1]], color="black", lw=1.4)
    circle = plt.Circle((x, cy), radius, fill=False, color="black", lw=1.4)
    ax.add_patch(circle)
    ax.arrow(x, cy + 0.18, 0, -0.28, head_width=0.08, head_length=0.08, color="black", length_includes_head=True)
    ax.text(x - 0.72, cy, label, ha="center", va="center", fontsize=9)


def _draw_nrc(ax, x: float, y: float, name: str, r_in: float, r_feedback: float, r_ground: float) -> None:
    import matplotlib.pyplot as plt

    ax.plot([x, x + 0.7], [y, y], color="black", lw=1.4)
    _draw_resistor(ax, (x + 0.7, y), (x + 1.7, y), f"{r_in:g} ohm")
    triangle = plt.Polygon([[x + 2.0, y - 0.45], [x + 2.0, y + 0.45], [x + 2.75, y]], fill=False, color="black", lw=1.4)
    ax.add_patch(triangle)
    ax.text(x + 2.2, y, name, ha="center", va="center", fontsize=10)
    ax.plot([x + 1.7, x + 2.0], [y, y], color="black", lw=1.4)
    ax.plot([x + 2.75, x + 3.35], [y, y], color="black", lw=1.4)
    _draw_resistor(ax, (x + 3.35, y), (x + 4.35, y), f"{r_feedback:g} ohm")
    ax.plot([x + 4.35, x + 4.35], [y, y - 0.55], color="black", lw=1.4)
    _draw_resistor(ax, (x + 4.35, y - 0.55), (x + 4.35, y - 1.15), f"{r_ground:g} ohm")
    _draw_ground(ax, x + 4.35, y - 1.75)
