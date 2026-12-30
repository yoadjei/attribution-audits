"""Run python verify_archive.py Attribution_Audit_Data.zip with NumPy and pandas.

Checks the published S2 archive without extracting it or importing study code.
"""
import hashlib
import io
import sys
import zipfile

import numpy as np
import pandas as pd

DIGEST = "598caefc5eb71feaf800514c25dbb7b12cde99ebfe70290852cbdd73fd8632b5"


def scores(rows, margin):
    """Evaluate the two lower bounds and a feasible mask from paired runs."""
    offset, slopes = rows[:, 0], rows[:, 1:]
    lo = offset + np.minimum(slopes, 0).sum(axis=1)
    hi = offset + np.maximum(slopes, 0).sum(axis=1)
    if lo.min() < -1 - 1e-10 or hi.max() > 1 + 1e-10:
        raise ValueError("Contrast outside the unit interval in absolute value")
    bet = 0.99 / (1 + margin)
    left = np.log1p(bet * (lo - margin))
    right = np.log1p(bet * (hi - margin))
    width = hi - lo
    deriv = bet / (1 + bet * (lo - margin))
    chord = np.divide(right - left, width, out=deriv, where=width > 1e-12)
    totals = (slopes * chord[:, None]).sum(axis=0)
    chosen = offset + slopes[:, totals < 0].sum(axis=1)
    return left.sum(), (left + chord * (chosen - lo)).sum(), np.log1p(
        bet * (chosen - margin)
    ).sum()


def verify(z):
    table = pd.read_csv(z.open("screen.csv"))
    keys = ["root", "case", "seed", "margin", "s"]
    if len(table) != 336 or table.duplicated(keys).any():
        raise ValueError("Expected 336 distinct comparisons")
    for (root, case), block in table.groupby(["root", "case"]):
        with np.load(io.BytesIO(z.read(f"{root}/{case}.npz"))) as data:
            x = data["values"]
        for r in block.itertuples():
            result = scores(r.s * x[r.seed, 0, :, :-1], r.margin)
            np.testing.assert_allclose(result, [r.A, r.B, r.W], atol=1e-9, rtol=0)
    for denominator in (840, 1680, 3360, 6720):
        threshold = np.log(denominator)
        simple = table.A >= threshold
        fixed = table.B >= threshold
        np.testing.assert_array_equal(fixed, table.W >= threshold)
        print("Cutoff", threshold, "simple", simple.sum(), "chord", fixed.sum())
        print(table.loc[fixed & ~simple, keys].to_string(index=False))

    releases = pd.read_csv(z.open("releases/combined.csv"), index_col=0)
    for name, row in releases.iterrows():
        with np.load(io.BytesIO(z.read(f"releases/{name}.npz"))) as data:
            before = data["old"][207:].argmax(1) == data["truth"]
            after = data["new"][207:].argmax(1) == data["truth"]
        np.testing.assert_equal((before & ~after).sum(), int(row.loss))
        np.testing.assert_equal((after & ~before).sum(), int(row.gain))
    np.testing.assert_equal(int(releases.loss.sum()), 59)
    np.testing.assert_equal(int(releases.gain.sum()), 110)
    for rule in ("common", "simple", "raw_abs"):
        selected = releases.nlargest(2, rule)
        np.testing.assert_equal(int(selected.loss.sum()), 23)
        print(rule, list(selected.index), "losses covered", selected.loss.sum())


if __name__ == "__main__":
    with open(sys.argv[1], "rb") as archive:
        if hashlib.file_digest(archive, "sha256").hexdigest() != DIGEST:
            raise SystemExit("Archive differs from Zenodo 10.5281/zenodo.25775804")
    with zipfile.ZipFile(sys.argv[1]) as archive:
        verify(archive)
