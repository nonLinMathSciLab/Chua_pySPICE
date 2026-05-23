# Chua PySpice Piecewise Diode

timestamp: 2026-05-11

## 目的

PySpice/ngspice で、Chua diode を behavioral current source として構成し、Chua 回路単体の double-scroll 風の相図を確認する。

## 小さな仮説

文献の practical implementation に近い `C1=10 nF`, `C2=100 nF`, `L=18 mH`, `R=1800 ohm` を使い、op-amp 実装から導かれる 5 セグメント区分線形 Chua diode を PySpice の `B` 素子で表現すれば、double-scroll 風の 2 ローブ相図が得られる。

## 入力データ

外部データは使わない。回路パラメータは `research/literature/RobustOpAmpRealizationOfChuaCircuit.pdf` を初期値の根拠にする。

## 実装方式

この実験の Chua diode は、PySpice/ngspice の `B` 素子による 5 セグメント PWL behavioral current source として実装した。
op-amp + 抵抗ネットワークを直接解く実装ではなく、op-amp 実装から導いた `v-i` 特性を `i=pwl(V(vc1), ...)` として与える確認用実装である。

## 実行コマンド

```bash
python 2026-05-11-chua-pyspice-piecewise-diode/run.py
```

## 可視化内容

- `timeseries_vc1_vc2.png`
- `phase_vc1_vc2.png`
- `phase_vc1_il.png`
- `chua_diode_vi.png`
- `diagnostics.png`

## 結果の保存先

`results/2026-05-11-chua-pyspice-piecewise-diode/`

## 数値評価

2026-05-11 実行結果:

```text
label = quasi-periodic-like
vC1 peak-to-peak = 8.8879 V
vC1 positive fraction = 0.4684
spectral entropy = 0.3896
phase area estimate = 9.3223
```

## 暫定判断

`phase_vc1_vc2.png` で 2 ローブ構造を確認した。文献図との厳密一致ではないが、PySpice の `B` 素子による behavioral current source として Chua diode を構成し、double-scroll 風の相図を得るという最初の仮説は確認できた。

補足として、3 セグメントの `abs()` 式だけでは外側の eventual passivity がなく、長時間 transient で ngspice がタイムステップ限界に落ちた。そのため、この実験では op-amp 実装から導かれる 5 セグメント PWL 特性を採用した。
