"""Spark energy in a closed cell (spark-*-2d)

The composition case's single periodic cell is a closed chamber with no
flow: a spark covering it raises the internal energy rho h - p0 by the
energy it deposits divided by the cell volume, exactly, and the thermodynamic
pressure p0 = RhoRT takes up the rest of the enthalpy rise (rho h itself
rises by about gamma E / V). An energy spark must deposit exactly its target
(ramps landed on step ends, with or without ext_sources_SDC); a temperature
spark's reported deposited energy must be the internal energy it added. The
compression then heats the cell beyond the temperature spark's temp: the
spark must warn, with an estimate of the overshoot (305 K for 278 K here).
"""

import os
import re
import unittest

import pandas as pd

ENERGY = 1.0  # peleLM.s1.energy of the energy tests [J/m]
VOLUME = 0.01 * 0.01  # the cell (composition-test-2d.inp), inside the spark
RTOL = 1e-8  # the temporals carry 12 significant digits
TESTS = {
    "spark-energy-2d": "energy",
    "spark-energy-nosdc-2d": "energy",
    "spark-energy-t0-2d": "energy",
    "spark-temp-2d": "temp",
    "spark-temp-sharp-2d": "temp",
}
SPARK_TEMP = 1000.0  # peleLM.s1.temp of spark-temp-2d [K]
ESTIMATE_RTOL = 0.2  # the compression heating estimate against the overshoot


def extremas():
    """The first run's temporals/tempExtremas (a restart appends its own
    block after a repeated header), checked uniform (one cell)"""
    path = os.path.join("temporals", "tempExtremas")
    with open(path) as f:
        header = f.readline()
        rows = 0
        for line in f:
            if line == header:
                break
            rows += 1
    d = pd.read_csv(path, nrows=rows)
    d.columns = [c.strip() for c in d.columns]
    for f in ("rhoh", "RhoRT", "temp"):
        assert (d["min_" + f] == d["max_" + f]).all(), f"{f}: the cell is not uniform"
    return d


def internal_energy_rise(d):
    """V (rho h - p0)(end) - V (rho h - p0)(start)"""
    rhoe = d["max_rhoh"] - d["max_RhoRT"]
    return VOLUME * (rhoe.iloc[-1] - rhoe.iloc[0])


def log_value(log, pattern, what):
    """The last number the log prints after `pattern`"""
    found = re.findall(re.escape(pattern) + r"\s*([\d\.eE+-]+)", log)
    if not found:
        raise AssertionError(f"the log does not report {what}")
    return float(found[-1])


class SparkEnergyTestCase(unittest.TestCase):
    def test_energy(self):
        name = os.path.basename(os.path.abspath("."))
        self.assertIn(name, TESTS, "not a spark test directory")
        with open(name + ".log") as f:
            log = f.read()
        d = extremas()
        added = internal_energy_rise(d)
        reported = log_value(log, "s1 deposited energy:", "the deposited energy")
        print(f"{name}: internal energy added {added:.12g}, reported {reported:.12g}")
        warned = "closed chamber: the pressure rise" in log
        if TESTS[name] == "energy":
            self.assertAlmostEqual(added / ENERGY, 1.0, delta=RTOL)
            self.assertAlmostEqual(reported / ENERGY, 1.0, delta=RTOL)
            self.assertFalse(warned, "compression warning for an energy input")
        else:
            self.assertGreater(added, 0.0)
            self.assertAlmostEqual(reported / added, 1.0, delta=RTOL)
            overshoot = d["max_temp"].iloc[-1] - SPARK_TEMP
            estimate = log_value(
                log, "s1 closed chamber compression heating estimate [K]:", "the estimate"
            )
            print(f"overshoot {overshoot:.6g} K, estimate {estimate:.6g} K")
            self.assertTrue(warned, "no compression warning")
            self.assertLess(abs(estimate / overshoot - 1.0), ESTIMATE_RTOL)


if __name__ == "__main__":
    unittest.main()
