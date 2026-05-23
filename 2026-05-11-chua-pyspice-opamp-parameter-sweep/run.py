from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chua import (
    ChuaCircuitParameters,
    OpAmpDiodeParameters,
    SimulationParameters,
    build_opamp_chua_circuit,
    classify_observation,
    compute_metrics,
    plot_opamp_chua_circuit_diagram,
    plot_opamp_diode_diagram,
    plot_standard_outputs,
    plot_sweep_outputs,
    save_json,
    save_run_metadata,
    save_timeseries_csv,
    simulate_circuit,
    write_sweep_csv,
)


def run_case(
    output_dir: Path,
    r_ohm: float,
    c1_nf: float,
    diode_params: OpAmpDiodeParameters,
    simulation_params: SimulationParameters,
    save_full_outputs: bool,
) -> dict[str, float]:
    circuit_params = ChuaCircuitParameters(r_ohm=r_ohm, c1_nf=c1_nf)
    circuit = build_opamp_chua_circuit(circuit_params, diode_params, simulation_params)
    data = simulate_circuit(circuit, simulation_params)
    metrics = compute_metrics(data, simulation_params)
    row = {
        "r_ohm": r_ohm,
        "c1_nf": c1_nf,
        "observation_label": classify_observation(metrics),
        **metrics,
    }
    if save_full_outputs:
        case_dir = output_dir / f"case_R{r_ohm:.0f}_C1{c1_nf:.1f}"
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "netlist.cir").write_text(str(circuit))
        save_timeseries_csv(case_dir / "timeseries.csv", data)
        save_run_metadata(case_dir / "metrics.json", circuit_params, diode_params, simulation_params, metrics)
        plot_standard_outputs(case_dir, data, metrics, diode_params, f"op-amp R={r_ohm:.0f} ohm, C1={c1_nf:.1f} nF")
    return row


def main() -> None:
    output_dir = Path("results/2026-05-11-chua-pyspice-opamp-parameter-sweep")
    output_dir.mkdir(parents=True, exist_ok=True)

    diode_params = OpAmpDiodeParameters()
    simulation_params = SimulationParameters(end_ms=80.0, discard_ms=20.0)
    r_values = [1500.0, 1650.0, 1800.0, 1950.0, 2100.0]
    c1_values = [8.5, 9.5, 10.0, 10.5, 11.5]
    representative_cases = {
        (1800.0, 10.0),
        (1500.0, 10.0),
        (2100.0, 10.0),
        (1800.0, 8.5),
        (1800.0, 11.5),
        (1650.0, 9.5),
        (1500.0, 11.5),
    }

    circuit_params = ChuaCircuitParameters()
    plot_opamp_diode_diagram(output_dir / "opamp_diode_diagram.png", diode_params)
    plot_opamp_chua_circuit_diagram(output_dir / "opamp_chua_circuit_diagram.png", circuit_params, diode_params)

    rows: list[dict[str, float]] = []
    failures: list[dict[str, str]] = []
    for c1_nf in c1_values:
        for r_ohm in r_values:
            try:
                rows.append(
                    run_case(
                        output_dir,
                        r_ohm,
                        c1_nf,
                        diode_params,
                        simulation_params,
                        save_full_outputs=(r_ohm, c1_nf) in representative_cases,
                    )
                )
            except Exception as exc:
                failures.append({"r_ohm": str(r_ohm), "c1_nf": str(c1_nf), "error": repr(exc)})

    write_sweep_csv(output_dir / "sweep_metrics.csv", rows)
    save_json(output_dir / "sweep_failures.json", {"failures": failures})
    plot_sweep_outputs(output_dir, rows)
    print(f"saved {output_dir}; successes={len(rows)} failures={len(failures)}")


if __name__ == "__main__":
    main()
