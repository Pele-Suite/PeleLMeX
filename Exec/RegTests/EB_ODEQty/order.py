"""Time order of the external source treatment (composition-test-2d)

composition-test-2d runs at dt = 1e-3; composition-order-2d-dt2 and -dt4
(this directory) run the same case at dt/2 and dt/4. The CO2 mass source
k H(t) rhoY_CO2 has the exact solution rhoY_CO2 = rhoY_CO2(0) exp(k int H),
so each run's error at the final time is known, and halving dt must divide
it by about 4 (ext_sources_SDC, on by default here: measured 2.1; with it
off the order is 1).
"""

import os
import unittest

import numpy as np
from odeqty_common import inp_param, int_H, read_last_dataset

INP = "composition-test-2d.inp"
# Coarsest first; this script runs in the finest run's directory
RUNS = ["composition-test-2d", "composition-order-2d-dt2", "composition-order-2d-dt4"]
EXPECTED, TOL = 2.0, 0.3


def final_error(run_dir):
    """|rhoY_CO2 - exact| at the run's final time, from its temporals"""
    data = read_last_dataset(
        os.path.join(run_dir, "temporals", "tempExtremas"),
        usecols=["time", "max_rho.Y(CO2)"],
    )
    t = data["time"].to_numpy(dtype=float)
    c = data["max_rho.Y(CO2)"].to_numpy(dtype=float)
    ts, k = inp_param(INP, "prob.extRhoYCO2_ts"), inp_param(INP, "prob.extRhoYCO2")
    w = inp_param(INP, "prob.extRhoYCO2_ramp", 0.0)
    return t[-1], abs(c[-1] - c[0] * np.exp(k * int_H(t[-1], ts, w)))


class TimeOrderTestCase(unittest.TestCase):
    def test_order(self):
        """Second order in dt for the CO2 source"""
        here = os.path.basename(os.path.abspath("."))
        self.assertEqual(here, RUNS[-1], "run from the finest run's directory")
        results = [final_error(os.path.join("..", r)) for r in RUNS]
        times = [r[0] for r in results]
        errors = [r[1] for r in results]
        self.assertTrue(
            np.allclose(times, times[0], rtol=1e-12, atol=0),
            f"the runs end at different times: {times}",
        )
        orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
        for r, e in zip(RUNS, errors):
            print(f"{r}: error {e:.4e}")
        print("orders:", orders)
        for o in orders:
            self.assertLess(abs(o - EXPECTED), TOL, f"order {o:.2f}, expected {EXPECTED}")


if __name__ == "__main__":
    unittest.main()
