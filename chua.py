"""PySpice builders and analysis helpers for Chua's circuit."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import csv
import json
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


def plot_case_overview(result: dict):
    """Create a notebook-friendly overview figure for one simulation result."""

    plt = _pyplot()

    data = result["data"]
    metrics = result["metrics"]
    t_ms = data["time_s"] * 1e3
    title = (
        f"R={result['r_ohm']:.0f} ohm, C1={result['c1_nf']:.2f} nF, "
        f"{result['label']}"
    )

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ax = axes[0, 0]
    ax.plot(t_ms, data["vc1_v"], lw=0.8, label="vC1")
    ax.plot(t_ms, data["vc2_v"], lw=0.8, label="vC2")
    ax.set_xlabel("time [ms]")
    ax.set_ylabel("voltage [V]")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.25)

    ax = axes[0, 1]
    ax.plot(data["vc1_v"], data["vc2_v"], lw=0.45)
    ax.set_xlabel("vC1 [V]")
    ax.set_ylabel("vC2 [V]")
    ax.grid(True, alpha=0.25)

    ax = axes[1, 0]
    ax.plot(data["vc1_v"], data["il_a"] * 1e3, lw=0.45)
    ax.set_xlabel("vC1 [V]")
    ax.set_ylabel("iL [mA]")
    ax.grid(True, alpha=0.25)

    ax = axes[1, 1]
    labels = ["p2p [V]", "entropy", "pos frac"]
    values = [
        metrics["vc1_peak_to_peak_v"],
        metrics["spectral_entropy"],
        metrics["vc1_positive_fraction"],
    ]
    ax.bar(labels, values, color=["#2f6f9f", "#b45f3c", "#4d8b57"])
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_title("diagnostics")

    fig.suptitle(title)
    fig.tight_layout()
    return fig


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


def plot_sweep_metrics_inline(sweep_rows: list[dict], parameter: str):
    """Plot compact metrics for an R or C1 sweep in a notebook."""

    plt = _pyplot()

    if parameter not in {"r_ohm", "c1_nf"}:
        raise ValueError("parameter must be 'r_ohm' or 'c1_nf'")

    ok_rows = [row for row in sweep_rows if row.get("ok", False)]
    x = np.array([row[parameter] for row in ok_rows], dtype=float)
    p2p = np.array([row["metrics"]["vc1_peak_to_peak_v"] for row in ok_rows], dtype=float)
    entropy = np.array([row["metrics"]["spectral_entropy"] for row in ok_rows], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    axes[0].plot(x, p2p, marker="o", lw=1.2)
    axes[0].set_ylabel("vC1 peak-to-peak [V]")
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(x, entropy, marker="o", lw=1.2, color="#b45f3c")
    axes[1].set_ylabel("spectral entropy")
    axes[1].grid(True, alpha=0.25)
    xlabel = "R [ohm]" if parameter == "r_ohm" else "C1 [nF]"
    for ax in axes:
        ax.set_xlabel(xlabel)
    fig.tight_layout()
    return fig


def compute_metrics(data: dict[str, np.ndarray], simulation_params: SimulationParameters | None = None) -> dict[str, float]:
    """Compute lightweight diagnostics for oscillation and sweep comparisons."""

    sp = simulation_params or SimulationParameters()
    time_s = data["time_s"]
    vc1 = data["vc1_v"]
    mask = time_s >= sp.discard_ms * 1e-3
    if mask.sum() < 8:
        mask = np.ones_like(time_s, dtype=bool)
    t = time_s[mask]
    x = vc1[mask]
    centered = x - np.mean(x)

    sign_changes = int(np.sum(np.diff(np.signbit(centered)) != 0))
    peak_to_peak = float(np.ptp(x))
    rms = float(np.sqrt(np.mean(centered**2)))
    positive_fraction = float(np.mean(x > 0.0))
    spectral_entropy = _spectral_entropy(centered)
    dominant_frequency_hz = _dominant_frequency(t, centered)
    return {
        "samples": int(len(time_s)),
        "post_discard_samples": int(len(x)),
        "vc1_min_v": float(np.min(x)),
        "vc1_max_v": float(np.max(x)),
        "vc1_peak_to_peak_v": peak_to_peak,
        "vc1_rms_v": rms,
        "vc1_positive_fraction": positive_fraction,
        "vc1_zero_crossings": sign_changes,
        "dominant_frequency_hz": dominant_frequency_hz,
        "spectral_entropy": spectral_entropy,
        "phase_vc1_vc2_area_estimate": _phase_area_estimate(data["vc1_v"][mask], data["vc2_v"][mask]),
    }


def classify_observation(metrics: dict[str, float]) -> str:
    """Assign a coarse visual-inspection label for sweep summaries."""

    if metrics["vc1_peak_to_peak_v"] < 0.2:
        return "settled"
    if 0.35 < metrics["vc1_positive_fraction"] < 0.65 and metrics["spectral_entropy"] > 0.45:
        return "chaos-like"
    if metrics["spectral_entropy"] > 0.25:
        return "quasi-periodic-like"
    return "periodic-like"


def save_timeseries_csv(path: Path, data: dict[str, np.ndarray]) -> None:
    """Save transient data to CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "vc1_v", "vc2_v", "il_a"])
        for row in zip(data["time_s"], data["vc1_v"], data["vc2_v"], data["il_a"], strict=True):
            writer.writerow([f"{value:.12g}" for value in row])


def save_json(path: Path, payload: dict) -> None:
    """Save JSON with stable indentation."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def save_run_metadata(
    path: Path,
    circuit_params: ChuaCircuitParameters,
    diode_params: OpAmpDiodeParameters,
    simulation_params: SimulationParameters,
    metrics: dict[str, float],
) -> None:
    """Save parameters and metrics for a single run."""

    save_json(
        path,
        {
            "circuit": asdict(circuit_params),
            "diode": asdict(diode_params),
            "simulation": asdict(simulation_params),
            "derived_diode": opamp_equivalent_breakpoints_and_slopes(diode_params),
            "metrics": metrics,
            "observation_label": classify_observation(metrics),
        },
    )


def plot_standard_outputs(
    output_dir: Path,
    data: dict[str, np.ndarray],
    metrics: dict[str, float],
    diode_params: OpAmpDiodeParameters | None = None,
    title_prefix: str = "Chua",
) -> None:
    """Save the standard visualizations for a Chua circuit run."""

    plt = _pyplot()

    output_dir.mkdir(parents=True, exist_ok=True)
    t_ms = data["time_s"] * 1e3

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_ms, data["vc1_v"], lw=0.8, label="vC1")
    ax.plot(t_ms, data["vc2_v"], lw=0.8, label="vC2")
    ax.set_title(f"{title_prefix} transient")
    ax.set_xlabel("time [ms]")
    ax.set_ylabel("voltage [V]")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "timeseries_vc1_vc2.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(data["vc1_v"], data["vc2_v"], lw=0.45)
    ax.set_title(f"{title_prefix} phase: vC1-vC2")
    ax.set_xlabel("vC1 [V]")
    ax.set_ylabel("vC2 [V]")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "phase_vc1_vc2.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(data["vc1_v"], data["il_a"] * 1e3, lw=0.45)
    ax.set_title(f"{title_prefix} phase: vC1-iL")
    ax.set_xlabel("vC1 [V]")
    ax.set_ylabel("iL [mA]")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "phase_vc1_il.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    xs = np.linspace(-9.0, 9.0, 600)
    ys = np.array([five_segment_current(float(x), diode_params) for x in xs]) * 1e3
    ax.plot(xs, ys, lw=1.2)
    ax.set_title("Chua diode v-i characteristic")
    ax.set_xlabel("v [V]")
    ax.set_ylabel("i [mA]")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "chua_diode_vi.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    labels = ["p2p [V]", "entropy", "pos frac"]
    values = [metrics["vc1_peak_to_peak_v"], metrics["spectral_entropy"], metrics["vc1_positive_fraction"]]
    ax.bar(labels, values, color=["#3b6ea8", "#a85c3b", "#4f8f5b"])
    ax.set_title(f"{title_prefix} diagnostics")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "diagnostics.png", dpi=160)
    plt.close(fig)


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


def plot_opamp_chua_circuit_diagram(
    save_path: Path | None = None,
    circuit_params: ChuaCircuitParameters | None = None,
    diode_params: OpAmpDiodeParameters | None = None,
):
    """Draw Chua's circuit with the op-amp diode expanded in the same schematic."""

    plt = _pyplot()

    cp = circuit_params or ChuaCircuitParameters()
    dp = diode_params or OpAmpDiodeParameters()
    fig, ax = plt.subplots(figsize=(12.0, 6.8))
    ax.set_xlim(0.0, 11.2)
    ax.set_ylim(-1.75, 5.8)
    ax.set_aspect("equal")
    ax.axis("off")

    vc1 = (3.0, 5.0)
    vc2 = (7.0, 5.0)

    ax.plot([vc1[0], vc2[0]], [vc1[1], vc2[1]], color="black", lw=1.6)
    _draw_resistor(ax, (4.2, 5.0), (5.8, 5.0), f"R = {cp.r_ohm:.0f} ohm")

    ax.plot([vc1[0], vc1[0]], [5.0, 4.35], color="black", lw=1.6)
    _draw_capacitor(ax, (vc1[0], 4.35), (vc1[0], 2.75), f"C1 = {cp.c1_nf:g} nF")
    _draw_ground(ax, vc1[0], 2.0)

    ax.plot([vc2[0], vc2[0]], [5.0, 4.35], color="black", lw=1.6)
    _draw_capacitor(ax, (vc2[0], 4.35), (vc2[0], 2.75), f"C2 = {cp.c2_nf:g} nF")
    _draw_ground(ax, vc2[0], 2.0)

    inductor_x = 9.3
    ax.plot([vc2[0], inductor_x], [vc2[1], 5.0], color="black", lw=1.6)
    _draw_inductor(ax, (inductor_x, 5.0), (inductor_x, 3.6), f"L = {cp.l_mh:g} mH")
    _draw_resistor(ax, (inductor_x, 3.45), (inductor_x, 2.6), f"RL = {cp.inductor_series_ohm:g} ohm")
    _draw_ground(ax, inductor_x, 1.9)

    input_bus_x = 0.8
    branch_x = 1.05
    branch1_y = 2.25
    branch2_y = 0.55
    ax.plot([vc1[0], input_bus_x], [vc1[1], vc1[1]], color="black", lw=1.6)
    ax.plot([input_bus_x, input_bus_x], [vc1[1], branch2_y], color="black", lw=1.6)
    ax.plot([input_bus_x, branch_x], [branch1_y, branch1_y], color="black", lw=1.6)
    ax.plot([input_bus_x, branch_x], [branch2_y, branch2_y], color="black", lw=1.6)
    _draw_nrc(ax, branch_x, branch1_y, "A1", dp.r1_ohm, dp.r2_ohm, dp.r3_ohm)
    _draw_nrc(ax, branch_x, branch2_y, "A2", dp.r4_ohm, dp.r5_ohm, dp.r6_ohm)

    ax.text(vc1[0], 5.25, "vc1", ha="center", va="bottom", fontsize=11)
    ax.text(vc2[0], 5.25, "vc2", ha="center", va="bottom", fontsize=11)
    ax.text(0.45, 5.1, "Chua diode\ninput", ha="center", va="bottom", fontsize=9)
    ax.text(
        5.0,
        -1.45,
        f"op-amp saturation: +/- {dp.esat_v:g} V; two NRC branches in parallel form NR",
        ha="center",
        va="center",
        fontsize=10,
    )
    ax.set_title("Chua circuit with expanded op-amp diode")
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180)
    return fig


def plot_sweep_outputs(output_dir: Path, rows: list[dict[str, float]]) -> None:
    """Save sweep heatmaps and representative classification plots."""

    plt = _pyplot()

    output_dir.mkdir(parents=True, exist_ok=True)
    r_values = sorted({row["r_ohm"] for row in rows})
    c1_values = sorted({row["c1_nf"] for row in rows})
    entropy = np.full((len(c1_values), len(r_values)), np.nan)
    p2p = np.full_like(entropy, np.nan)
    for row in rows:
        i = c1_values.index(row["c1_nf"])
        j = r_values.index(row["r_ohm"])
        entropy[i, j] = row["spectral_entropy"]
        p2p[i, j] = row["vc1_peak_to_peak_v"]

    for name, values, label in [
        ("sweep_spectral_entropy.png", entropy, "spectral entropy"),
        ("sweep_vc1_peak_to_peak.png", p2p, "vC1 peak-to-peak [V]"),
    ]:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        image = ax.imshow(values, origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(r_values)), [f"{v:.0f}" for v in r_values])
        ax.set_yticks(range(len(c1_values)), [f"{v:.1f}" for v in c1_values])
        ax.set_xlabel("R [ohm]")
        ax.set_ylabel("C1 [nF]")
        ax.set_title(label)
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(output_dir / name, dpi=170)
        plt.close(fig)


def write_sweep_csv(path: Path, rows: list[dict[str, float]]) -> None:
    """Write sweep metrics to CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "r_ohm",
        "c1_nf",
        "observation_label",
        "vc1_peak_to_peak_v",
        "spectral_entropy",
        "dominant_frequency_hz",
        "vc1_positive_fraction",
        "phase_vc1_vc2_area_estimate",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})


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


def _spectral_entropy(x: np.ndarray) -> float:
    if len(x) < 8 or float(np.std(x)) == 0.0:
        return 0.0
    window = np.hanning(len(x))
    spectrum = np.abs(np.fft.rfft(x * window))[1:] ** 2
    total = float(np.sum(spectrum))
    if total <= 0.0:
        return 0.0
    p = spectrum / total
    entropy = -np.sum(p * np.log(p + 1e-30))
    return float(entropy / math.log(len(p)))


def _dominant_frequency(t: np.ndarray, x: np.ndarray) -> float:
    if len(t) < 8 or float(np.std(x)) == 0.0:
        return 0.0
    dt = float(np.median(np.diff(t)))
    frequencies = np.fft.rfftfreq(len(x), dt)[1:]
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))[1:]
    if len(frequencies) == 0:
        return 0.0
    return float(frequencies[int(np.argmax(spectrum))])


def _phase_area_estimate(x: np.ndarray, y: np.ndarray, bins: int = 80) -> float:
    if len(x) < 8:
        return 0.0
    hist, x_edges, y_edges = np.histogram2d(x, y, bins=bins)
    occupied = np.count_nonzero(hist)
    return float(occupied * np.diff(x_edges).mean() * np.diff(y_edges).mean())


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
