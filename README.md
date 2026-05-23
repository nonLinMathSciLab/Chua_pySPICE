# Chua Circuit PySpice Experiments

PySpice/ngspice で Chua 回路をシミュレーションします。

[`chua_experiments.ipynb`](chua_experiments.ipynb) は標準ケースの時系列・相図を表示します。
そのまま `R` と `C1` の sweep、分岐図風のピークプロット、簡易メトリクス表示まで実行できます。

## What Is Included

- [`chua.py`](chua.py): PySpice の回路生成、transient 実行、メトリクス計算、Notebook 用プロット関数
- [`chua_experiments.ipynb`](chua_experiments.ipynb): 公開用のメイン Notebook
- `2026-05-11-*`, `2026-05-12-*`: 元の検証実験を残したスクリプトと Notebook
- [`.devcontainer/`](.devcontainer): PySpice と ngspice を含む開発コンテナ

## Requirements

Python パッケージだけでなく、ngspice の共有ライブラリが必要です。

Debian/Ubuntu 例:

```bash
sudo apt-get update
sudo apt-get install -y ngspice libngspice0 libngspice0-dev
python -m pip install -r requirements.txt
```

VS Code Dev Containers を使う場合は、このリポジトリをコンテナで開くと必要な Python パッケージと ngspice が入ります。

## Quick Start

```bash
jupyter lab
```

Jupyter Lab が開いたら、[`chua_experiments.ipynb`](chua_experiments.ipynb) を実行してください。

Python スクリプトから 1 ケースだけ試す場合:

```python
from chua import SimulationParameters, run_chua_case, plot_case_overview

sim = SimulationParameters(end_ms=60.0, discard_ms=20.0, step_us=10.0, max_step_us=10.0)
result = run_chua_case(r_ohm=1800.0, c1_nf=10.0, simulation_params=sim)
print(result["label"], result["metrics"]["vc1_peak_to_peak_v"])
fig = plot_case_overview(result)
```

## Sweep Examples

```python
import numpy as np
from chua import SimulationParameters, sweep_r, sweep_c1, plot_bifurcation

sim = SimulationParameters(end_ms=60.0, discard_ms=20.0, step_us=10.0, max_step_us=10.0)

r_results = sweep_r(np.linspace(2200.0, 1500.0, 18), c1_nf=10.0, simulation_params=sim)
fig = plot_bifurcation(r_results, "r_ohm")

c1_results = sweep_c1(np.linspace(14.0, 6.0, 18), r_ohm=1800.0, simulation_params=sim)
fig = plot_bifurcation(c1_results, "c1_nf")
```

## Diode Models

既定値は `diode_model="piecewise"` です。op-amp 回路から導いた 5 セグメント PWL の behavioral current source なので、Notebook の sweep で安定して動かしやすいモデルです。

`diode_model="opamp"` を指定すると、飽和 VCVS と抵抗ネットワークで Chua diode を展開したモデルを使います。このモデルは実装の意味が見えやすい一方で、低抵抗・小さい `C1` の一部条件では ngspice が `Timestep too small` で失敗することがあります。

## Notes

このリポジトリの分類ラベルは、振幅・スペクトルエントロピー・相図占有面積による観察用の簡易ラベルです。厳密な力学系分類ではありません。研究用途で分類を詰める場合は、長時間解析、ポアンカレ断面、リアプノフ指数などで補強してください。

