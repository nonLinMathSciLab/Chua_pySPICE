# Chua PySpice Op-Amp Parameter Sweep

timestamp: 2026-05-11

## 目的

Chua diode を op-amp 風の飽和 VCVS + 抵抗ネットワークで実装した状態で、`R` と `C1` を動かし、PWL 実装の parameter sweep と同様に周期的、準周期的、カオス的に見える挙動の変化を観察できるか確認する。

## 小さな仮説

5 セグメント PWL behavioral current source で観察された `R` と `C1` による発振状態の変化は、op-amp 風の Chua diode 実装でも大まかに再現できる。

## 入力データ

外部データは使わない。回路パラメータは `research/literature/RobustOpAmpRealizationOfChuaCircuit.pdf` を初期値の根拠にする。

## 実装方式

この実験の Chua diode は、op-amp 風の飽和 VCVS 2 個と抵抗 6 本で実装する。
op-amp は `±8.3 V` で飽和する behavioral voltage source とし、抵抗値は `R1=220 ohm`, `R2=220 ohm`, `R3=2.2 kohm`, `R4=22 kohm`, `R5=22 kohm`, `R6=3.3 kohm` を使う。

## 実行コマンド

```bash
python 2026-05-11-chua-pyspice-opamp-parameter-sweep/run.py
```

## 主要パラメータ

- `R`: 1500, 1650, 1800, 1950, 2100 ohm
- `C1`: 8.5, 9.5, 10.0, 10.5, 11.5 nF
- `C2`: 100 nF
- `L`: 18 mH
- `RL`: 13.5 ohm
- transient: 80 ms
- discard: 20 ms

## 結果の保存先

`results/2026-05-11-chua-pyspice-opamp-parameter-sweep/`

PWL 実装との差分比較は `opamp_vs_pwl_comparison.csv` に保存する。

## 可視化内容

- `opamp_diode_diagram.png`
- `opamp_chua_circuit_diagram.png`
- `sweep_spectral_entropy.png`
- `sweep_vc1_peak_to_peak.png`
- 代表点ごとの `timeseries_vc1_vc2.png`
- 代表点ごとの `phase_vc1_vc2.png`
- 代表点ごとの `phase_vc1_il.png`
- 代表点ごとの `chua_diode_vi.png`

## 数値評価

2026-05-11 実行結果:

```text
cases = 25
successes = 20
failures = 5
settled = 8
periodic-like = 6
quasi-periodic-like = 4
chaos-like = 2
```

spectral entropy が高かった代表ケース:

```text
R=1800 ohm, C1=8.5 nF: chaos-like, entropy=0.4923, vC1 p2p=9.3110 V
R=1650 ohm, C1=9.5 nF: chaos-like, entropy=0.4765, vC1 p2p=6.3450 V
R=1800 ohm, C1=10.0 nF: quasi-periodic-like, entropy=0.4264, vC1 p2p=8.8887 V
R=1650 ohm, C1=10.5 nF: quasi-periodic-like, entropy=0.4040, vC1 p2p=6.1857 V
R=1500 ohm, C1=11.5 nF: quasi-periodic-like, entropy=0.3983, vC1 p2p=4.2436 V
```

失敗ケース:

```text
R=1500 ohm, C1=8.5 nF
R=1650 ohm, C1=8.5 nF
R=1500 ohm, C1=9.5 nF
R=1500 ohm, C1=10.0 nF
R=1500 ohm, C1=10.5 nF
```

失敗はいずれも ngspice の transient 解析で `op2out` が `Timestep too small` になった。

## 暫定判断

成功した 20 ケースでは、PWL 実装と同様に `R` と `C1` の近傍掃引で静定、周期的、準周期的、カオス的に見える領域の違いが数値指標と代表相図に現れた。
特に `R=1800 ohm, C1=8.5 nF` と `R=1650 ohm, C1=9.5 nF` は PWL 実装と同じく entropy が高く、op-amp 実装でも同様の挙動変化を確認できた。
PWL 実装と op-amp 実装の両方が成功した 20 ケースでは、簡易観察ラベルは 20/20 ケースで一致した。

一方で、低抵抗かつ小さい `C1` の一部ケースでは op-amp 内部ノード `op2out` の収束問題が発生した。これは実装方式を PWL から op-amp 風モデルへ近づけたことで見えた数値解析上の制約であり、今後は op-amp saturation の平滑化、初期条件、解析オプション、または実回路に近い有限帯域モデルで切り分ける。

## 観察、失敗点、次の課題

op-amp 内部ノードの初期値により別の平衡点へ落ちる可能性があるため、収束失敗や静定ケースは netlist と代表波形で切り分ける。
次は、失敗した 5 ケースに対して最大ステップ、`reltol`、op-amp gain、飽和関数の平滑化を小さく比較し、op-amp 実装で安定に掃引できる条件を確認する。
