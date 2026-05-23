# Chua Circuit PySpice Notebooks

PySpice/ngspice で Chua 回路をシミュレーションするためのシンプルな Notebook 集です。

## Notebooks

- [`chua_experiments.ipynb`](chua_experiments.ipynb): 標準パラメータで 1 ケースを実行し、全体回路図、Chua 素子の回路図、時系列、`vC1`-`vC2` plot を表示します。
- [`chua-r-sweep.ipynb`](chua-r-sweep.ipynb): `C1` を固定して `R` を sweep し、分岐図、代表点の `vC1`-`vC2` plot、Plotly 3D 軌道を表示します。
- [`chua-c1-sweep.ipynb`](chua-c1-sweep.ipynb): `R` を固定して `C1` を sweep し、分岐図、代表点の `vC1`-`vC2` plot、Plotly 3D 軌道を表示します。

## Requirements

Python パッケージに加えて、ngspice の共有ライブラリが必要です。

Debian/Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y ngspice libngspice0 libngspice0-dev
python -m pip install -r requirements.txt
```

VS Code Dev Containers を使う場合は、このリポジトリをコンテナで開けば必要な環境が入ります。

## Quick Start

```bash
jupyter lab
```

まず [`chua_experiments.ipynb`](chua_experiments.ipynb) を開いて、上から順に実行してください。

## Model Notes

Notebook の標準設定では `diode_model = "piecewise"` を使います。これは op-amp + 抵抗ネットワークから導いた Chua diode の 5 セグメント PWL モデルで、Notebook で実験しやすいように収束性を優先しています。

`diode_model = "opamp"` にすると、飽和 VCVS と抵抗ネットワークで Chua 素子を展開したモデルを試せます。ただし一部パラメータでは ngspice が `Timestep too small` で止まることがあります。
