"""Helpers shared by this directory's check scripts (test.py, order.py)"""

import re

import numpy as np
import pandas as pd


def read_last_dataset(path, **read_csv_kwargs):
    """Read only the most-recently-appended block from a header-repeating CSV.

    The file is assumed to have the same column-header line at the start
    of every appended block. This finds the last occurrence of that line
    and returns a DataFrame of just the rows after it, with the header
    taken from that line. Extra kwargs are forwarded to pandas.read_csv.
    """
    with open(path) as f:
        header = f.readline().rstrip("\n")
        last_header_lineno = 0  # 0 = the very first header at the top
        for lineno, line in enumerate(f, start=1):
            if line.rstrip("\n") == header:
                last_header_lineno = lineno
    return pd.read_csv(path, skiprows=last_header_lineno, **read_csv_kwargs)


def inp_param(inp_file, key, default=None):
    """Value of `key = value` in an input file (default if absent)"""
    with open(inp_file) as f:
        m = re.search(r"^\s*" + re.escape(key) + r"\s*=\s*([\d\.eE+-]+)", f.read(), re.M)
    if m is None and default is None:
        raise KeyError(key)
    return float(m.group(1)) if m else default


def int_H(time, ts, w):
    """int_0^t H of the CO2 source switch-on H: a smoothstep over
    [ts, ts + w] (a step when w = 0)"""
    tau = np.maximum(time - ts, 0.0)
    if w > 0:
        s = np.minimum(tau / w, 1.0)
        return w * (s**3 - 0.5 * s**4) + np.maximum(tau - w, 0.0)
    return tau
