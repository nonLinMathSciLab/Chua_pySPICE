# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Chua Circuit Experiments with PySpice
#
# この Notebook は、PySpice/ngspice で Chua 回路を動かしながら、`R` sweep と `C1` sweep をすぐ試すための入口です。
#
# 既定では収束しやすい 5 セグメント PWL の Chua diode モデルを使います。op-amp 風モデルも `diode_model="opamp"` で試せますが、一部パラメータでは ngspice の transient 解析が収束しないことがあります。

# %%
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

repo_root = Path.cwd()
if repo_root.name == "notebooks":
    repo_root = repo_root.parent
sys.path.insert(0, str(repo_root))

from chua import (  # noqa: E402
    SimulationParameters,
    plot_bifurcation,
    plot_case_overview,
    plot_piecewise_circuit_diagram,
    plot_sweep_metrics_inline,
    run_chua_case,
    sweep_c1,
    sweep_r,
)

output_dir = repo_root / "results" / "notebook"
output_dir.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Base Circuit
#
# まず標準値近傍の 1 ケースを動かします。`end_ms` を長くすると相図は見やすくなりますが、sweep は遅くなります。

# %%
simulation_params = SimulationParameters(
    step_us=10.0,
    max_step_us=10.0,
    end_ms=60.0,
    discard_ms=20.0,
)

fig = plot_piecewise_circuit_diagram()
plt.show()

case = run_chua_case(
    r_ohm=1800.0,
    c1_nf=10.0,
    diode_model="piecewise",
    simulation_params=simulation_params,
)

print(case["label"])
print(case["metrics"])
fig = plot_case_overview(case)
plt.show()

# %% [markdown]
# ## R Sweep
#
# `C1=10 nF` を固定し、結合抵抗 `R` を変えます。下の分岐風プロットは、discard 後の `vC1` 局所最大値を各 `R` に対して描いています。

# %%
r_values_ohm = np.linspace(2200.0, 1500.0, 18)
r_results = sweep_r(
    r_values_ohm,
    c1_nf=10.0,
    diode_model="piecewise",
    simulation_params=simulation_params,
)

for result in r_results:
    if result["ok"]:
        print(
            f"R={result['r_ohm']:.1f} ohm",
            result["label"],
            f"peaks={len(result['peaks'])}",
            f"p2p={result['metrics']['vc1_peak_to_peak_v']:.3f} V",
            f"entropy={result['metrics']['spectral_entropy']:.3f}",
        )
    else:
        print(f"R={result['r_ohm']:.1f} ohm failed: {result['error']}")

fig = plot_bifurcation(r_results, "r_ohm")
plt.show()

fig = plot_sweep_metrics_inline(r_results, "r_ohm")
plt.show()

# %% [markdown]
# ## C1 Sweep
#
# `R=1800 ohm` を固定し、`C1` を変えます。文献例では `C1` を下げる方向で挙動が変化します。

# %%
c1_values_nf = np.linspace(14.0, 6.0, 18)
c1_results = sweep_c1(
    c1_values_nf,
    r_ohm=1800.0,
    diode_model="piecewise",
    simulation_params=simulation_params,
)

for result in c1_results:
    if result["ok"]:
        print(
            f"C1={result['c1_nf']:.2f} nF",
            result["label"],
            f"peaks={len(result['peaks'])}",
            f"p2p={result['metrics']['vc1_peak_to_peak_v']:.3f} V",
            f"entropy={result['metrics']['spectral_entropy']:.3f}",
        )
    else:
        print(f"C1={result['c1_nf']:.2f} nF failed: {result['error']}")

fig = plot_bifurcation(c1_results, "c1_nf")
plt.show()

fig = plot_sweep_metrics_inline(c1_results, "c1_nf")
plt.show()

# %% [markdown]
# ## Inspect Representative Cases
#
# 気になる sweep 点を選んで、時系列と相図を詳しく見ます。

# %%
representative_r = 1800.0
representative_c1 = 8.5

representative = run_chua_case(
    r_ohm=representative_r,
    c1_nf=representative_c1,
    diode_model="piecewise",
    simulation_params=simulation_params,
)

fig = plot_case_overview(representative)
plt.show()

