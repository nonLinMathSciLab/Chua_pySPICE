import shutil

import numpy as np
import pytest

from chua import (
    ChuaCircuitParameters,
    OpAmpDiodeParameters,
    SimulationParameters,
    five_segment_current,
    local_maxima_after_discard,
    run_chua_case,
)


def test_five_segment_current_is_odd_symmetric():
    params = OpAmpDiodeParameters()

    for voltage in [0.2, 1.0, 3.0, 9.0]:
        assert five_segment_current(voltage, params) == pytest.approx(
            -five_segment_current(-voltage, params)
        )


def test_local_maxima_after_discard_finds_peaks():
    time_s = np.linspace(0.0, 1.0, 101)
    data = {
        "time_s": time_s,
        "vc1_v": np.sin(2 * np.pi * 4 * time_s),
        "vc2_v": np.zeros_like(time_s),
        "il_a": np.zeros_like(time_s),
    }

    peaks = local_maxima_after_discard(data, SimulationParameters(discard_ms=0.0))

    assert len(peaks) >= 3
    assert np.max(peaks) > 0.9


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice executable is not installed")
def test_short_piecewise_simulation_runs():
    pytest.importorskip("PySpice")

    sim = SimulationParameters(step_us=20.0, max_step_us=20.0, end_ms=5.0, discard_ms=1.0)
    result = run_chua_case(
        r_ohm=ChuaCircuitParameters().r_ohm,
        c1_nf=ChuaCircuitParameters().c1_nf,
        simulation_params=sim,
    )

    assert result["metrics"]["samples"] > 100
    assert result["metrics"]["vc1_peak_to_peak_v"] > 0.1

