"""Spark energy in a closed cell (spark-*-2d)

The composition case's single periodic cell is a closed chamber with no
flow: a spark covering it raises the internal energy rho h - p0 by the
energy it deposits divided by the cell volume, exactly, and the thermodynamic
pressure p0 = RhoRT takes up the rest of the enthalpy rise (rho h itself
rises by about gamma E / V). An energy spark must deposit exactly its target
(ramps landed on step ends, with or without ext_sources_SDC); a temperature
spark's reported deposited energy must be the internal energy it added.
"""

import os
import re
import unittest

import pandas as pd

ENERGY = 1.0  # peleLM.s1.energy of the energy tests [J/m]
VOLUME = 0.01 * 0.01  # the cell (composition-test-2d.inp), inside the spark
RTOL = 1e-8  # the temporals carry 12 significant digits
TESTS = {"spark-energy-2d": "energy", "spark-energy-nosdc-2d": "energy", "spark-temp-2d": "temp"}


def internal_energy_rise():
    """V (rho h - p0)(end) - V (rho h - p0)(start), from the temporals"""
    d = pd.read_csv(os.path.join("temporals", "tempExtremas"))
    d.columns = [c.strip() for c in d.columns]
    rhoe = d["max_rhoh"] - d["max_RhoRT"]
    for a, b in (("min_rhoh", "max_rhoh"), ("min_RhoRT", "max_RhoRT")):
        assert (d[a] == d[b]).all(), f"{a} != {b}: the cell is not uniform"
    return VOLUME * (rhoe.iloc[-1] - rhoe.iloc[0])


def reported_energy(name):
    """The deposited energy the spark reports when it ends (spark_verbose)"""
    with open(name + ".log") as f:
        found = re.findall(r"s1 deposited energy: ([\d\.eE+-]+)", f.read())
    if not found:
        raise AssertionError("the spark did not report its deposited energy")
    return float(found[-1])


class SparkEnergyTestCase(unittest.TestCase):
    def test_energy(self):
        name = os.path.basename(os.path.abspath("."))
        self.assertIn(name, TESTS, "not a spark test directory")
        added = internal_energy_rise()
        reported = reported_energy(name)
        print(f"{name}: internal energy added {added:.12g}, reported {reported:.12g}")
        if TESTS[name] == "energy":
            self.assertAlmostEqual(added / ENERGY, 1.0, delta=RTOL)
            self.assertAlmostEqual(reported / ENERGY, 1.0, delta=RTOL)
        else:
            self.assertGreater(added, 0.0)
            self.assertAlmostEqual(reported / added, 1.0, delta=RTOL)


if __name__ == "__main__":
    unittest.main()
