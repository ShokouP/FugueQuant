"""An aperture and a line centroid. No telescope data, catalogue, API or GPU."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import tempfile
from pathlib import Path

import numpy as np

from fqsci import Field, photometry, scaled

CENTRES = [(22, 18), (45, 54), (62, 85)]
REST, SEED = 500.0, 0.037
WINDOW = 0.88
ANNULUS = (1.5, 2.7)


def build():
    rng = np.random.default_rng(37)
    y, x = np.indices((97, 113), dtype=float)
    f = 8 + x * 0.006 - y * 0.012 + rng.normal(0, 0.012, x.shape)
    for (cy, cx), strength in zip(CENTRES, [65.0, 5.0, 0.1], strict=True):
        f += strength * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 1.35**2))
    u = np.linspace(-1, 1, 1271)
    w = REST * (1 + SEED) + 3.3 * u + 0.07 * u**2
    g = 1.3 + 5.7 * np.exp(-0.5 * ((w - REST * (1 + SEED)) / 0.13) ** 2)
    g += 0.018 * rng.standard_normal(w.size)
    return {
        "stars": Field(f.astype("<f4"), {"unit": "ADU"}),
        "line": Field(g.astype("<f4"), {"wavelength_unit": "nm"}, {"wave": w}),
    }


def aperture_reference(field):
    a = field.values
    out = []
    for cy, cx in CENTRES:
        disk, sky = [], []
        for dy in range(-10, 11):
            for dx in range(-10, 11):
                rr = dx * dx + dy * dy
                pixel = float(a[cy + dy, cx + dx])
                if rr <= 16:
                    disk.append(pixel)
                if 49 <= rr <= 100:
                    sky.append(pixel)
        out.append(math.fsum(disk) - len(disk) * statistics.mean(sky))
    return np.asarray(out)


def line_reference(field):
    w = field.aux["wave"].tolist()
    g = field.values.tolist()
    centre = REST * (1 + SEED)
    sky = statistics.median(v for x, v in zip(w, g) if ANNULUS[0] <= abs(x - centre) <= ANNULUS[1])
    masses = [
        (0.5 * (w[i + 1] - w[i - 1]) * max(0.0, g[i] - sky), x)
        for i, x in enumerate(w)
        if abs(x - centre) <= WINDOW
    ]
    mass = math.fsum(v for v, x in masses)
    return np.asarray([math.fsum(v * x for v, x in masses) / mass / REST - 1.0])


def query(name, path, **opts):
    if name == "stars":
        return photometry.aperture(path, CENTRES, 4, background=(7, 10), unit="ADU", **opts)
    return np.asarray(
        [
            photometry.line_redshift(
                path, REST, SEED, WINDOW, ANNULUS, axis="wave", wavelength_unit="nm", **opts
            )
        ]
    )


def rejected(fn):
    try:
        fn()
    except (TypeError, ValueError, IndexError):
        return
    raise AssertionError("unexpectedly accepted invalid query")


def example(folder):
    fields = build()
    rows = []
    for name, field in fields.items():
        ref = aperture_reference if name == "stars" else line_reference
        source = ref(field)
        for level in (16, 32, 64):
            path = folder / f"{name}-d{level}.fq"
            path.write_bytes(scaled.dumps(field, level))
            buf = path.read_bytes()
            digest = hashlib.sha256(buf).hexdigest()
            decoded = scaled.loads(buf, expected_sha256=digest)
            if name == "line":
                np.testing.assert_array_equal(field.aux["wave"], decoded.aux["wave"])
            reference = ref(decoded)
            answers = []
            routes = []
            for mode, pin in (
                ("full", False),
                ("checked", False),
                ("selected", False),
                ("selected", True),
            ):
                receipt = {}
                ans = query(
                    name,
                    path,
                    validation=mode,
                    expected_sha256=digest if pin else None,
                    report=receipt,
                )
                np.testing.assert_allclose(ans, reference, rtol=1e-12, atol=1e-12)
                if answers:
                    np.testing.assert_array_equal(answers[0], ans)
                answers.append(ans)
                routes.append(receipt)
            rejected(
                lambda name=name, path=path: query(
                    name, path, validation="selected", expected_sha256="0" * 64
                )
            )
            if name == "line":
                rejected(
                    lambda path=path: photometry.line_redshift(
                        path, REST, SEED, WINDOW, ANNULUS, axis="wave", wavelength_unit="angstrom"
                    )
                )
            else:
                rejected(lambda path=path: photometry.aperture(path, [(1, 1)], 4))
            rows.append(
                {
                    "task": name,
                    "d": level,
                    "bytes": path.stat().st_size,
                    "sha256": digest,
                    "source": source.tolist(),
                    "decoded": answers[0].tolist(),
                    "routes": routes,
                    "max_formula_difference": float(np.max(np.abs(answers[0] - reference))),
                    "abs_error": np.abs(answers[0] - source).tolist(),
                    "relative_error": np.abs(answers[0] / source - 1).tolist(),
                }
            )
    f = fields["stars"]
    f.values[CENTRES[0]] = np.nan
    damaged = scaled.dumps(f)
    bad = {}
    y = query("stars", damaged, validation="selected", report=bad)
    if not (math.isnan(y[0]) and np.isfinite(y[1:]).all() and bad["route"] == "full"):
        raise AssertionError("bad pixel")
    flat = Field(np.zeros_like(fields["line"].values), fields["line"].attrs, fields["line"].aux)
    if not math.isnan(query("line", scaled.dumps(flat))[0]):
        raise AssertionError("expected NaN for a blank line")
    return {"rows": rows, "no_signal_nan": True, "bad_pixel": bad, "redshift_injected": SEED}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(example(Path(tmp)), ensure_ascii=True, allow_nan=False, indent=2))
