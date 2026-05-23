# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.2
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Chua Circuit R Bifurcation Check
#
# この Notebook では、実機で精密に調整しやすい可変抵抗 `R` を sweep して Chua 回路の分岐を確認します。
#
# `research/literature/RobustOpAmpRealizationOfChuaCircuit.pdf` では、可変抵抗 `R` を 2.0 kOhm から下げると、
# dc equilibrium、Hopf bifurcation、period-doubling、Rossler-type attractor、Double Scroll attractor へ進むことが説明されています。
#
# ここでは `C1=10 nF` を固定し、op-amp 風の Chua diode 実装で `R` を下げたときの `vC1` 局所最大値、診断指標、
# 代表的な相図・3D 軌道を確認します。

# %%
from pathlib import Path
import csv
import math
import sys

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from scipy.signal import find_peaks
from plotly.subplots import make_subplots

try:
    ipython = get_ipython()  # type: ignore[name-defined]
except NameError:
    ipython = None
if ipython is not None:
    ipython.run_line_magic("matplotlib", "inline")

repo_root = Path.cwd()
if repo_root.name == "notebooks":
    repo_root = repo_root.parent
sys.path.insert(0, str(repo_root))

from chua import (  # noqa: E402
    ChuaCircuitParameters,
    OpAmpDiodeParameters,
    SimulationParameters,
    build_opamp_chua_circuit,
    classify_observation,
    compute_metrics,
    plot_opamp_diode_diagram,
    plot_piecewise_circuit_diagram,
    simulate_circuit,
)

output_dir = repo_root / "results" / "notebooks" / "2026-05-12-chua-r-bifurcation"
output_dir.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Simulation Setup
#
# 実回路では `C1` より `R` のほうが連続的かつ精密に動かしやすいため、ここでは `C1=10 nF` を固定します。
#
# 分岐図では、各 `R` で transient の前半を捨て、残った `vC1` の局所最大値を点として描きます。
#
# この Notebook の Chua diode は、実回路実装へ進むため、5 セグメント PWL behavioral current source ではなく
# op-amp 風の飽和 VCVS + 抵抗ネットワークで実装します。

# %%
diode_params = OpAmpDiodeParameters()
base_circuit_params = ChuaCircuitParameters(c1_nf=10.0, r_ohm=1800.0)
simulation_params = SimulationParameters(end_ms=90.0, discard_ms=35.0)
hopf_simulation_params = SimulationParameters(end_ms=160.0, discard_ms=80.0)

r_values_ohm = np.linspace(2200.0, 1500.0, 36)
hopf_zoom_r_values_ohm = np.linspace(2020.0, 1850.0, 35)
reference_r_values_ohm = [2200.0, 1920.0, 1900.0, 1800.0, 1550.0]
representative_cases = [
    {"r_ohm": 2200.0, "case_label": "fixed point", "simulation_params": hopf_simulation_params},
    {"r_ohm": 1920.0, "case_label": "post-Hopf small periodic orbit", "simulation_params": hopf_simulation_params},
    {"r_ohm": 1900.0, "case_label": "periodic orbit", "simulation_params": hopf_simulation_params},
    {"r_ohm": 1800.0, "case_label": "quasi-periodic candidate", "simulation_params": simulation_params},
    {"r_ohm": 1550.0, "case_label": "chaos-like candidate", "simulation_params": simulation_params},
]

fig = plot_piecewise_circuit_diagram(
    output_dir / "circuit_diagram.png",
    base_circuit_params,
    diode_label="NR\nop-amp diode",
    title="Chua circuit with op-amp diode",
)
plt.show()

fig = plot_opamp_diode_diagram(output_dir / "opamp_diode_diagram.png", diode_params)
plt.show()

# %% [markdown]
# ## Helper Functions

# %%
def local_maxima_after_discard(data, simulation_params, max_points=100, prominence_floor=0.03, relative_prominence=0.02):
    time_s = data["time_s"]
    vc1 = data["vc1_v"]
    mask = time_s >= simulation_params.discard_ms * 1e-3
    y = vc1[mask]

    if len(y) < 8:
        return np.array([])

    min_distance = max(2, len(y) // 140)
    prominence = max(prominence_floor, relative_prominence * np.ptp(y))
    peak_indices, _ = find_peaks(y, distance=min_distance, prominence=prominence)
    peaks = y[peak_indices]

    if len(peaks) > max_points:
        peaks = peaks[-max_points:]
    return peaks


def simulate_for_r(r_ohm, sim_params=simulation_params, peak_prominence_floor=0.03, relative_prominence=0.02):
    circuit_params = ChuaCircuitParameters(c1_nf=base_circuit_params.c1_nf, r_ohm=float(r_ohm))
    circuit = build_opamp_chua_circuit(circuit_params, diode_params, sim_params)
    data = simulate_circuit(circuit, sim_params)
    metrics = compute_metrics(data, sim_params)
    label = classify_observation(metrics)
    peaks = local_maxima_after_discard(
        data,
        sim_params,
        prominence_floor=peak_prominence_floor,
        relative_prominence=relative_prominence,
    )
    return {
        "r_ohm": float(r_ohm),
        "circuit": circuit,
        "data": data,
        "metrics": metrics,
        "label": label,
        "peaks": peaks,
        "ok": True,
        "simulation_params": sim_params,
    }


def try_simulate_for_r(r_ohm, sim_params=simulation_params, peak_prominence_floor=0.03, relative_prominence=0.02):
    try:
        return simulate_for_r(
            r_ohm,
            sim_params=sim_params,
            peak_prominence_floor=peak_prominence_floor,
            relative_prominence=relative_prominence,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "r_ohm": float(r_ohm),
            "label": "failed",
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "simulation_params": sim_params,
            "peaks": np.array([]),
        }


def post_discard_signal(data, simulation_params, key="vc1_v"):
    time_s = data["time_s"]
    mask = time_s >= simulation_params.discard_ms * 1e-3
    return data[key][mask]


def attractor_after_discard(data, simulation_params, max_points=3500):
    time_s = data["time_s"]
    mask = time_s >= simulation_params.discard_ms * 1e-3
    indices = np.flatnonzero(mask)
    if len(indices) > max_points:
        indices = indices[np.linspace(0, len(indices) - 1, max_points, dtype=int)]

    return {
        "time_ms": data["time_s"][indices] * 1e3,
        "vc1_v": data["vc1_v"][indices],
        "vc2_v": data["vc2_v"][indices],
        "il_ma": data["il_a"][indices] * 1e3,
    }

# %% [markdown]
# ## R Sweep

# %%
results = []
for r_ohm in r_values_ohm:
    result = try_simulate_for_r(r_ohm)
    results.append(result)
    if result["ok"]:
        print(
            f"R={result['r_ohm']:.1f} ohm",
            result["label"],
            f"peaks={len(result['peaks'])}",
            f"entropy={result['metrics']['spectral_entropy']:.3f}",
            f"p2p={result['metrics']['vc1_peak_to_peak_v']:.3f} V",
        )
    else:
        print(f"R={result['r_ohm']:.1f} ohm failed: {result['error_type']}: {result['error']}")

successful_results = [result for result in results if result["ok"]]

with (output_dir / "r_sweep_summary.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["r_ohm", "status", "label", "peak_count", "spectral_entropy", "vc1_peak_to_peak_v", "phase_area", "error"])
    for result in results:
        if result["ok"]:
            writer.writerow(
                [
                    f"{result['r_ohm']:.6g}",
                    "ok",
                    result["label"],
                    len(result["peaks"]),
                    f"{result['metrics']['spectral_entropy']:.12g}",
                    f"{result['metrics']['vc1_peak_to_peak_v']:.12g}",
                    f"{result['metrics']['phase_vc1_vc2_area_estimate']:.12g}",
                    "",
                ]
            )
        else:
            writer.writerow([f"{result['r_ohm']:.6g}", "failed", result["label"], 0, "", "", "", result["error"]])

# %% [markdown]
# ## Bifurcation Diagram
#
# 横軸は `R`、縦軸は transient 後半の `vC1` 局所最大値です。
#
# `R` は実機で高い側から下げて調整する想定なので、横軸は「右へ行くほど `R` が小さい」向きにしています。

# %%
fig, ax = plt.subplots(figsize=(9, 5))
for result in successful_results:
    x = np.full_like(result["peaks"], result["r_ohm"], dtype=float)
    ax.scatter(x, result["peaks"], s=8, color="black", alpha=0.55, linewidths=0)

for r_ohm in reference_r_values_ohm:
    ax.axvline(r_ohm, color="#a85c3b", lw=1.0, ls="--", alpha=0.75)
    ax.text(r_ohm, ax.get_ylim()[1], f"{r_ohm / 1000:g} kOhm", rotation=90, va="top", ha="right", color="#7a3f29")

ax.invert_xaxis()
ax.set_title("Bifurcation diagram from R sweep")
ax.set_xlabel("R [Ohm], decreasing to the right")
ax.set_ylabel("local maxima of vC1 [V]")
ax.grid(True, alpha=0.25)
fig.tight_layout()
fig.savefig(output_dir / "bifurcation_r_vc1_peaks.png", dpi=180)
plt.show()

# %% [markdown]
# ## Metrics Along R

# %%
r = np.array([result["r_ohm"] for result in successful_results])
entropy = np.array([result["metrics"]["spectral_entropy"] for result in successful_results])
p2p = np.array([result["metrics"]["vc1_peak_to_peak_v"] for result in successful_results])
area = np.array([result["metrics"]["phase_vc1_vc2_area_estimate"] for result in successful_results])

fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
axes[0].plot(r, entropy, marker="o", lw=1)
axes[0].set_ylabel("spectral entropy")
axes[1].plot(r, p2p, marker="o", lw=1, color="#3b6ea8")
axes[1].set_ylabel("vC1 p2p [V]")
axes[2].plot(r, area, marker="o", lw=1, color="#4f8f5b")
axes[2].set_ylabel("phase area")
axes[2].set_xlabel("R [Ohm]")
for ax in axes:
    ax.grid(True, alpha=0.25)
axes[-1].invert_xaxis()
fig.suptitle("R sweep diagnostics")
fig.tight_layout()
fig.savefig(output_dir / "r_sweep_metrics.png", dpi=180)
plt.show()

# %% [markdown]
# ## Hopf Transition Zoom
#
# `R` が大きい側では dc equilibrium が安定し、`R` を下げると Hopf 分岐を経て周期軌道が出る可能性があります。
# そのため、`R=2020 Ohm` から `1850 Ohm` までを細かく掃引し、`vC1` の局所最大値と peak-to-peak 振幅を確認します。

# %%
hopf_results = []
for r_ohm in hopf_zoom_r_values_ohm:
    result = try_simulate_for_r(
        r_ohm,
        sim_params=hopf_simulation_params,
        peak_prominence_floor=1e-5,
        relative_prominence=0.01,
    )
    hopf_results.append(result)
    if result["ok"]:
        y = post_discard_signal(result["data"], hopf_simulation_params)
        result["post_vc1_min_v"] = float(np.min(y))
        result["post_vc1_max_v"] = float(np.max(y))
        print(
            f"R={result['r_ohm']:.1f} ohm",
            result["label"],
            f"peaks={len(result['peaks'])}",
            f"p2p={result['metrics']['vc1_peak_to_peak_v']:.6f} V",
        )
    else:
        print(f"R={result['r_ohm']:.1f} ohm failed: {result['error_type']}: {result['error']}")

successful_hopf_results = [result for result in hopf_results if result["ok"]]

with (output_dir / "hopf_zoom_r_summary.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["r_ohm", "status", "label", "peak_count", "vc1_min_v", "vc1_max_v", "vc1_peak_to_peak_v", "spectral_entropy", "error"])
    for result in hopf_results:
        if result["ok"]:
            writer.writerow(
                [
                    f"{result['r_ohm']:.6g}",
                    "ok",
                    result["label"],
                    len(result["peaks"]),
                    f"{result['post_vc1_min_v']:.12g}",
                    f"{result['post_vc1_max_v']:.12g}",
                    f"{result['metrics']['vc1_peak_to_peak_v']:.12g}",
                    f"{result['metrics']['spectral_entropy']:.12g}",
                    "",
                ]
            )
        else:
            writer.writerow([f"{result['r_ohm']:.6g}", "failed", result["label"], 0, "", "", "", "", result["error"]])

# %%
fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
for result in successful_hopf_results:
    if result["metrics"]["vc1_peak_to_peak_v"] > 1e-4:
        x = np.full_like(result["peaks"], result["r_ohm"], dtype=float)
        axes[0].scatter(x, result["peaks"], s=9, color="black", alpha=0.55, linewidths=0)

hopf_r = np.array([result["r_ohm"] for result in successful_hopf_results])
hopf_p2p = np.array([result["metrics"]["vc1_peak_to_peak_v"] for result in successful_hopf_results])
hopf_min = np.array([result["post_vc1_min_v"] for result in successful_hopf_results])
hopf_max = np.array([result["post_vc1_max_v"] for result in successful_hopf_results])

axes[0].plot(hopf_r, hopf_max, color="#3b6ea8", lw=1.0, label="post-discard max")
axes[0].plot(hopf_r, hopf_min, color="#a85c3b", lw=1.0, label="post-discard min")
axes[0].set_ylabel("vC1 extrema [V]")
axes[0].legend(loc="upper right")
axes[0].grid(True, alpha=0.25)

axes[1].plot(hopf_r, hopf_p2p, marker="o", lw=1.0, color="#4f8f5b")
axes[1].set_ylabel("vC1 p2p [V]")
axes[1].set_xlabel("R [Ohm], decreasing to the right")
axes[1].grid(True, alpha=0.25)

axes[-1].invert_xaxis()
fig.suptitle("Large-R Hopf transition zoom")
fig.tight_layout()
fig.savefig(output_dir / "hopf_zoom_r_transition.png", dpi=180)
plt.show()

# %% [markdown]
# ## Representative Phase Plots
#
# 固定点、Hopf 分岐後の周期軌道、より小さい `R` 側の複雑な軌道候補を確認します。

# %%
representative_results = []
for case in representative_cases:
    result = simulate_for_r(case["r_ohm"], sim_params=case["simulation_params"])
    result["case_label"] = case["case_label"]
    representative_results.append(result)

fig, axes = plt.subplots(1, len(representative_results), figsize=(18, 4))
for ax, result in zip(np.ravel(axes), representative_results, strict=True):
    data = result["data"]
    ax.plot(data["vc1_v"], data["vc2_v"], lw=0.45)
    ax.set_title(
        f"{result['case_label']}\nR={result['r_ohm'] / 1000:.3g} kOhm, "
        f"H={result['metrics']['spectral_entropy']:.3f}, peaks={len(result['peaks'])}"
    )
    ax.set_xlabel("vC1 [V]")
    ax.set_ylabel("vC2 [V]")
    ax.grid(True, alpha=0.25)
fig.tight_layout()
fig.savefig(output_dir / "representative_phase_plots.png", dpi=180)
plt.show()

# %% [markdown]
# ## Representative 3D Attractors
#
# 2D 相図だけでは軌道の折り返しや奥行きが見えにくいため、`vC1`, `vC2`, `iL` の 3D 軌道も確認します。

# %%
scene_cols = 3
scene_rows = math.ceil(len(representative_results) / scene_cols)
fig3d = make_subplots(
    rows=scene_rows,
    cols=scene_cols,
    specs=[[{"type": "scene"} for _ in range(scene_cols)] for _ in range(scene_rows)],
    subplot_titles=[
        f"{result['case_label']}<br>R={result['r_ohm'] / 1000:.3g} kOhm" for result in representative_results
    ],
)

for index, result in enumerate(representative_results):
    row = index // scene_cols + 1
    col = index % scene_cols + 1
    phase = attractor_after_discard(result["data"], result["simulation_params"])
    fig3d.add_trace(
        go.Scatter3d(
            x=phase["vc1_v"],
            y=phase["vc2_v"],
            z=phase["il_ma"],
            mode="lines",
            line={"width": 3, "color": phase["time_ms"], "colorscale": "Viridis"},
            hovertemplate="vC1=%{x:.3f} V<br>vC2=%{y:.3f} V<br>iL=%{z:.3f} mA<extra></extra>",
        ),
        row=row,
        col=col,
    )
    fig3d.update_scenes(
        xaxis_title="vC1 [V]",
        yaxis_title="vC2 [V]",
        zaxis_title="iL [mA]",
        aspectmode="cube",
        row=row,
        col=col,
    )

fig3d.update_layout(
    title="Representative 3D attractors after discard",
    height=460 * scene_rows,
    showlegend=False,
    margin={"l": 0, "r": 0, "t": 70, "b": 0},
)
fig3d.write_html(output_dir / "representative_3d_attractors.html", include_plotlyjs="cdn")
fig3d.show()

# %% [markdown]
# ## Representative Time Series

# %%
fig, axes = plt.subplots(len(representative_results), 1, figsize=(10, 8), sharex=True)
for ax, result in zip(axes, representative_results, strict=True):
    data = result["data"]
    t_ms = data["time_s"] * 1e3
    ax.plot(t_ms, data["vc1_v"], lw=0.8, label="vC1")
    ax.plot(t_ms, data["vc2_v"], lw=0.8, label="vC2")
    ax.set_ylabel(f"{result['case_label']}\nR={result['r_ohm'] / 1000:.3g} kOhm\n[V]")
    ax.grid(True, alpha=0.25)
axes[-1].set_xlabel("time [ms]")
axes[0].legend(loc="upper right")
fig.suptitle("Representative transient waveforms")
fig.tight_layout()
fig.savefig(output_dir / "representative_timeseries.png", dpi=180)
plt.show()

# %% [markdown]
# ## Provisional Judgment
#
# この Notebook の観察では、`C1=10 nF` 固定で `R` を下げると、固定点から Hopf 的な遷移を経て周期軌道に入り、
# さらに小さい `R` 側で準周期的またはカオス的な挙動候補が現れます。
#
# 実機では `R` を連続的に調整し、まず `R=2.0 kOhm` 付近から下げながら `R=1.94〜1.92 kOhm` 付近の発振開始を確認するのがよさそうです。

# %%
print(f"saved outputs to: {output_dir}")
