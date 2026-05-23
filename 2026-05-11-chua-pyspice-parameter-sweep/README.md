# Chua PySpice Parameter Sweep

timestamp: 2026-05-11

## 目的

`R` と `C1` を動かし、周期的、準周期的、カオス的に見える挙動の変化を観察する。

## 小さな仮説

Chua 回路では `R` と `C1` が発振状態に強く影響するため、Kennedy 論文の標準値近傍を掃引すると、振幅、スペクトル分布、相図の占有面積に変化が現れる。

## 実装方式

この実験の Chua diode は、5 セグメント PWL behavioral current source として実装した。
これは `R` と `C1` の粗い探索を高速に行うための確認用実装であり、実回路実装へ進むための基本実装は op-amp 風の飽和 VCVS + 抵抗ネットワークとする。
今後この sweep を本命の条件探索として使う場合は、op-amp 実装で再実行する。

## 実行コマンド

```bash
python 2026-05-11-chua-pyspice-parameter-sweep/run.py
```

## 結果の保存先

`results/2026-05-11-chua-pyspice-parameter-sweep/`

## 可視化内容

- `sweep_spectral_entropy.png`
- `sweep_vc1_peak_to_peak.png`
- 代表点ごとの `phase_vc1_vc2.png`

## 数値評価

2026-05-11 実行結果:

```text
cases = 25
failures = 0
periodic-like = 11
settled = 8
quasi-periodic-like = 4
chaos-like = 2
```

spectral entropy が高かった代表ケース:

```text
R=1800 ohm, C1=8.5 nF: chaos-like, entropy=0.4865, vC1 p2p=9.3145 V
R=1650 ohm, C1=9.5 nF: chaos-like, entropy=0.4726, vC1 p2p=6.3349 V
R=1500 ohm, C1=11.5 nF: quasi-periodic-like, entropy=0.4268, vC1 p2p=4.2439 V
R=1800 ohm, C1=10.0 nF: quasi-periodic-like, entropy=0.4093, vC1 p2p=8.8879 V
```

## 暫定判断

`R` と `C1` の近傍掃引で、静定、周期的、準周期的、カオス的に見える領域の違いが数値指標と代表相図に現れた。分類は簡易な spectral entropy と振幅に基づく観察ラベルなので、厳密な力学系分類ではない。次の段階では、代表点を長時間解析し、ポアンカレ断面や最大リアプノフ指数などで分類を補強する。
