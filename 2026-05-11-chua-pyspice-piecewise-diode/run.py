from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chua import (
    ChuaCircuitParameters,
    OpAmpDiodeParameters,
    SimulationParameters,
    build_piecewise_chua_circuit,
    compute_metrics,
    plot_piecewise_circuit_diagram,
    plot_standard_outputs,
    save_run_metadata,
    save_timeseries_csv,
    simulate_circuit,
)


def main() -> None:
    output_dir = Path("results/2026-05-11-chua-pyspice-piecewise-diode")
    circuit_params = ChuaCircuitParameters()
    diode_params = OpAmpDiodeParameters()
    simulation_params = SimulationParameters()

    circuit = build_piecewise_chua_circuit(circuit_params, diode_params, simulation_params)
    data = simulate_circuit(circuit, simulation_params)
    metrics = compute_metrics(data, simulation_params)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "netlist.cir").write_text(str(circuit))
    save_timeseries_csv(output_dir / "timeseries.csv", data)
    save_run_metadata(output_dir / "metrics.json", circuit_params, diode_params, simulation_params, metrics)
    plot_piecewise_circuit_diagram(output_dir / "circuit_diagram.png", circuit_params)
    plot_standard_outputs(output_dir, data, metrics, diode_params, "Piecewise diode")
    print(f"saved {output_dir}")


if __name__ == "__main__":
    main()
