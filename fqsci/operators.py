"""Representations with declared invariants. No optimization of codebooks or gains."""

from __future__ import annotations

import numpy as np

from ._frame import GROUP, MAX_COUNT, Field, checked_shape
from .codec import _coerce

MODES = (
    "wet",
    "rgb",
    "symmetric",
    "hermitian",
    "dirichlet",
    "orbital",
    "vorticity",
    "periodic_steps",
    "conformers",
)
TAG = "_fqscience_structure_v1"


def _grid(x, mode):
    if np.ma.isMaskedArray(x) or getattr(x, "format", None) is not None:
        raise TypeError(f"{mode} requires a regular, unmasked grid")
    a = np.asarray(x)
    if not np.isfinite(a).all() or a.dtype.kind != "f":
        raise ValueError(f"{mode} requires finite real data")
    return a.astype("f8")


def _common(x, mode):
    if mode not in MODES:
        raise ValueError("unknown science representation")
    orig = x if isinstance(x, Field) else Field(x)
    if not (
        isinstance(orig.values, np.ndarray)
        or getattr(orig.values, "format", None) == "csr"
    ):
        raise TypeError(
            "structured profiles require an ndarray or a canonical CSR input"
        )
    _coerce(orig)
    if TAG in (orig.attrs or {}):
        raise ValueError("reserved structure attribute")
    return orig


def _symmetry(x):
    from scipy.sparse import tril

    if (
        getattr(x, "format", None) != "csr"
        or x.shape[0] != x.shape[1]
        or x.dtype.kind != "f"
        or not np.isfinite(x.data).all()
    ):
        raise ValueError("finite real square CSR required")
    xt = x.T.tocsr()
    xt.sort_indices()
    if not all(
        np.array_equal(getattr(x, k), getattr(xt, k))
        for k in ("indptr", "indices", "data")
    ):
        raise ValueError("symmetric values and a mirror-symmetric pattern are required")
    diag = x.diagonal()
    if not (diag > 0).all():
        raise ValueError("diagonal must be positive")
    L = tril(x, k=-1, format="csr")
    if L.nnz == 0:
        raise ValueError("no off-diagonal values")
    L.sort_indices()
    d = np.sqrt(diag.astype("f8"))
    i = np.repeat(np.arange(x.shape[0]), np.diff(L.indptr))
    L.data = (L.data / d[i]) / d[L.indices]
    return L, {"diag": diag}


def _mirror(L, diag, dtype):
    from scipy.sparse import coo_matrix

    if (
        getattr(L, "format", None) != "csr"
        or L.shape != (len(diag), len(diag))
        or not (diag > 0).all()
    ):
        raise ValueError("invalid triangular representation")
    v = np.arange(len(diag))
    rows = np.repeat(v, np.diff(L.indptr))
    cols = L.indices
    if not (rows > cols).all():
        raise ValueError("expected a strictly lower triangle")
    d = np.sqrt(diag.astype("f8"))
    a = L.data * d[rows] * d[cols]
    y = coo_matrix(
        (
            np.concatenate([a, a, diag]).astype(dtype),
            (np.concatenate([rows, cols, v]), np.concatenate([cols, rows, v])),
        ),
        shape=L.shape,
    ).tocsr()
    y.sort_indices()
    return y


def _frequency_order(shape):
    if len(shape) != 2:
        raise ValueError("Hermitian profile expects two axes")
    h, w = shape
    i, j = np.indices(shape)
    k = np.arange(h * w)
    p = ((-i) % h * w + (-j) % w).ravel()
    own = np.flatnonzero(k <= p)
    dist = (np.minimum(i, h - i) ** 2 + np.minimum(j, w - j) ** 2).ravel()
    own = own[np.argsort(dist[own], kind="stable")]
    paired = own[p[own] != own]
    return own, paired, p[paired]


def _hermitian(x):
    z = np.asarray(x)
    if z.dtype.kind != "c" or np.ma.isMaskedArray(x) or not np.isfinite(z).all():
        raise TypeError("requires an unmasked finite complex spectrum")
    own, pair, partner = _frequency_order(z.shape)
    v = z.astype("c16").ravel()
    defect = max(
        float(np.max(abs(v[pair] - v[partner].conj()), initial=0.0)),
        float(np.max(abs(v[np.setdiff1d(own, pair)].imag), initial=0.0)),
    )
    tol = (
        16
        * np.finfo(v.real.dtype if z.itemsize == 16 else np.float32).eps
        * float(np.max(abs(v)))
    )
    if defect > tol:
        raise ValueError("input lacks Hermitian symmetry within roundoff")
    x = np.concatenate([v[own].real, v[pair].imag])
    scale = float(np.median(np.abs(x))) or float(np.max(np.abs(x))) or 1.0
    return np.arcsinh(x / scale), scale


def _expand_spectrum(v, shape, scale, dtype):
    own, pair, partner = _frequency_order(shape)
    if v.shape != (np.prod(shape),) or not 0 < scale < np.inf or dtype.kind != "c":
        raise ValueError("invalid spectrum")
    x = np.sinh(v) * scale
    z = np.zeros(v.size, dtype=dtype)
    z[own] = x[: len(own)]
    z[pair] += 1j * x[len(own) :]
    z[partner] = np.conj(z[pair])
    return z.reshape(shape)


def _lap(u, h):
    result = np.zeros_like(u)
    for axis, dx in enumerate(h):
        spec = [(0, 0)] * u.ndim
        spec[axis] = (1, 1)
        pad = np.pad(u, spec)
        l = [slice(None)] * u.ndim
        r = l.copy()
        l[axis] = slice(None, -2)
        r[axis] = slice(2, None)
        result += (2 * u - pad[tuple(l)] - pad[tuple(r)]) / (dx * dx)
    return result


def _inverse(rhs, h, shift):
    from scipy.fft import dstn, idstn

    eigenvalues = np.full(rhs.shape, shift, dtype="f8")
    for j, (n, dx) in enumerate(zip(rhs.shape, h)):
        view = [1] * rhs.ndim
        view[j] = n
        t = np.pi * np.arange(1, n + 1) / (2 * n + 2)
        eigenvalues += ((2 * np.sin(t) / dx) ** 2).reshape(view)
    return idstn(
        dstn(rhs, type=1, norm="ortho", workers=1) / eigenvalues,
        type=1,
        norm="ortho",
        workers=1,
    )


def _spacings(shape, spacing):
    if spacing is None or not 1 <= len(shape) <= 3 or len(shape) != len(spacing):
        raise ValueError("require one explicit positive spacing for each of 1–3 axes")
    h = list(map(float, spacing))
    if not all(0 < v < np.inf for v in h):
        raise ValueError("bad grid spacing")
    return h


def _derivatives(shape):
    sy, sx = (np.sin(2 * np.pi * np.fft.fftfreq(n)) * n / (2 * np.pi) for n in shape)
    for v in (sy, sx):
        v[0] = 0.0
        if v.size % 2 == 0:
            v[v.size // 2] = 0.0
    return sy[:, None], sx[None, :]


def _vorticity(x):
    if x.ndim != 3 or x.shape[0] != 2 or min(x.shape[1:]) < 3:
        raise ValueError("requires [2, ny, nx] on the 2π-periodic square")
    sy, sx = _derivatives(x.shape[1:])
    kernel = (sy**2 + sx**2) == 0.0
    u, v = np.fft.fft2(x)
    scale = max(np.linalg.norm(u), np.linalg.norm(v), 1.0) * max(x.shape)
    if np.linalg.norm(sx * u + sy * v) > 1.0e-12 * scale:
        raise ValueError("centered discrete divergence is not zero")
    z = np.fft.ifft2(1j * (sx * v - sy * u)).real
    return z, np.stack([u[kernel].real, v[kernel].real])


def _stream(omega, nulls):
    sy, sx = _derivatives(omega.shape)
    k2 = sy**2 + sx**2
    kernel = k2 == 0.0
    if nulls.shape != (2, int(kernel.sum())):
        raise ValueError("invalid kernel coordinates")
    k2[kernel] = 1.0
    psi = np.fft.fft2(omega) / k2
    uv = np.stack([1j * sy * psi, -1j * sx * psi])
    uv[:, kernel] = nulls
    return np.fft.ifft2(uv).real


def _wet(z):
    if not np.ma.isMaskedArray(z):
        raise ValueError("expected the zero support mask")
    ok = ~np.ma.getmaskarray(z)
    v = np.asarray(z)[ok].astype("f8")
    starts = np.arange(0, len(v), GROUP)
    count = np.minimum(GROUP, len(v) - starts)
    sums = np.add.reduceat(v, starts)
    if not (sums > 0).all():
        raise ValueError("invalid decoded block mass")
    # Restoring the zero support is exact. A tiny positive floor keeps
    # active observations positive without charging an unrecorded amplitude.
    w = np.maximum(v, np.repeat(sums / count, count) * 1.0e-12)
    w *= np.repeat(sums / np.add.reduceat(w, starts), count)
    r = np.zeros(z.shape, dtype="f8")
    r[ok] = w
    return r


def _steps(x, length, dt):
    if x.ndim != 3 or x.shape[0] < 2 or x.shape[2] != 6:
        raise ValueError("expected a frame x point x (x,y,z,vx,vy,vz) trajectory")
    r = x[:, :, :3]
    v = x[:, :, 3:]
    if (r < 0.0).any() or (r >= length).any():
        raise ValueError("coordinates outside periodic box")
    dv = np.diff(v, axis=0)
    correction = np.diff(r, axis=0) - 0.5 * dt * (v[1:] + v[:-1])
    correction -= length * np.rint(correction / length)
    # Keep quantities with different units in separate contiguous runs.
    return np.stack([dv, correction])


def _integrate(z, initial, length, dt):
    if (
        z.ndim != 4
        or z.shape[0] != 2
        or z.shape[-1] != 3
        or initial.shape != (z.shape[2], 6)
        or not 0 < length < np.inf
        or not 0 < dt < np.inf
    ):
        raise ValueError("invalid trajectory representation")
    dv, corr = z
    v = np.concatenate(
        [initial[None, :, 3:], initial[None, :, 3:] + np.cumsum(dv, axis=0)]
    )
    delta = 0.5 * dt * (v[1:] + v[:-1]) + corr
    r = np.concatenate(
        [initial[None, :, :3], initial[None, :, :3] + np.cumsum(delta, axis=0)]
    )
    return np.concatenate([r % length, v], axis=-1)


def transform(field, mode, *, spacing=None):
    """Apply one explicit representation. No inferred scientific assumptions."""
    orig = _common(field, mode)
    a = orig.values
    attrs = dict(orig.attrs or {})
    recipe = {
        "mode": mode,
        "shape": list(a.shape),
        "dtype": a.dtype.newbyteorder("<").str,
    }
    aux = {}
    if mode == "symmetric":
        v, aux = _symmetry(a)
    elif mode == "hermitian":
        v, recipe["scale"] = _hermitian(a)
    elif mode == "rgb":
        if (
            a.ndim != 3
            or a.shape[-1] != 3
            or a.dtype.kind != "f"
            or not np.ma.isMaskedArray(a)
        ):
            raise ValueError("expected masked RGB DN values")
        mask = np.ma.getmaskarray(a)
        valid = np.asarray(a)[~mask]
        if not (np.isfinite(valid) & (valid >= 1.0) & (valid <= 255.0)).all() or np.any(
            np.asarray(a)[mask] != 0
        ):
            raise ValueError(
                "positive valid digital numbers in [1,255], missing code zero"
            )
        buf = np.zeros(a.shape, dtype="f8")
        buf[~mask] = np.log(valid.astype("f8"))
        v = np.ma.array(buf.transpose(2, 0, 1), mask=mask.transpose(2, 0, 1))
    else:
        x = _grid(a, mode)
        if mode == "wet":
            if np.any(x < 0) or not np.any(x > 0):
                raise ValueError("nonnegative mass with a positive support is required")
            v = np.ma.array(x, mask=x == 0)
        elif mode in ("dirichlet", "orbital"):
            h = recipe["spacing"] = _spacings(x.shape, spacing)
            if mode == "orbital" and abs(np.linalg.norm(x) - 1) > 1.0e-10:
                raise ValueError("orbital must be a unit vector")
            rhs = _lap(x, h)
            v = rhs + x if mode == "orbital" else rhs
        elif mode == "vorticity":
            v, aux["nulls"] = _vorticity(x)
        elif mode == "periodic_steps":
            length, dt = map(float, (attrs["period"], attrs["step"]))
            if not 0 < length < np.inf or not 0 < dt < np.inf:
                raise ValueError("positive finite period and time step required")
            v = _steps(x, length, dt)
            aux["initial"] = a[0].copy()
        elif mode == "conformers":
            if x.ndim != 3 or x.shape[-1] != 3 or x.shape[0] < 2:
                raise ValueError("expected two or more sets of coordinates")
            aux["initial"] = a[0].copy()
            v = x[1:] - x[0]
        else:
            raise ValueError(mode)
    if not np.isfinite(v.data if hasattr(v, "nnz") else np.asarray(v)).all():
        raise ValueError("nonfinite transformed values, check units and scaling")
    attrs[TAG] = recipe
    aux.update({"source/" + k: t for k, t in (orig.aux or {}).items()})
    return Field(v, attrs, aux)


def inverse(field):
    """Restore an explicit profile. All transform parameters are in the file."""
    attrs = dict(field.attrs or {})
    p = attrs.pop(TAG)
    mode = p["mode"]
    if mode not in MODES or p["dtype"] not in ("<f4", "<f8", "<c8", "<c16"):
        raise ValueError("unknown transform recipe")
    dtype = np.dtype(p["dtype"])
    shape = checked_shape(
        p["shape"], MAX_COUNT**2 if mode == "symmetric" else MAX_COUNT
    )
    v = field.values
    if (dtype.kind == "c") != (mode == "hermitian") or v.dtype.kind != "f":
        raise ValueError("unsupported representation dtype")
    if (mode == "symmetric") != (
        getattr(v, "format", None) == "csr"
    ) or np.ma.isMaskedArray(v) != (mode in {"wet", "rgb"}):
        raise ValueError("unsupported representation array")
    if mode == "conformers" and (
        len(shape) != 3 or shape[-1] != 3 or v.shape != (shape[0] - 1, *shape[1:])
    ):
        raise ValueError("invalid conformer dimensions")
    if mode == "vorticity" and (
        len(shape) != 3 or shape[0] != 2 or v.shape != shape[1:]
    ):
        raise ValueError("invalid flow dimensions")
    aux = dict(field.aux or {})
    original = {k[7:]: aux.pop(k) for k in list(aux) if k.startswith("source/")}
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if mode == "symmetric":
            y = _mirror(v, aux.pop("diag"), dtype)
        elif mode == "hermitian":
            y = _expand_spectrum(v, shape, float(p["scale"]), dtype)
        elif mode == "wet":
            y = _wet(v)
        elif mode == "rgb":
            if not np.ma.isMaskedArray(v):
                raise ValueError("invalid RGB mask")
            mask = np.ma.getmaskarray(v).transpose(1, 2, 0)
            y = np.exp(np.clip(np.asarray(v).transpose(1, 2, 0), 0.0, np.log(255.0)))
            y[mask] = 0.0
            y = np.ma.array(y, mask=mask)
        elif mode in ("dirichlet", "orbital"):
            if v.shape != shape:
                raise ValueError("invalid grid shape")
            y = _inverse(
                v, _spacings(shape, p["spacing"]), 1.0 if mode == "orbital" else 0.0
            )
            if mode == "orbital":
                y /= np.linalg.norm(y)
        elif mode == "vorticity":
            y = _stream(v, aux.pop("nulls"))
        elif mode == "periodic_steps":
            y = _integrate(
                v, aux.pop("initial"), float(attrs["period"]), float(attrs["step"])
            )
        elif mode == "conformers":
            first = aux.pop("initial")[None]
            if first.shape != (1, *shape[1:]):
                raise ValueError("invalid initial coordinate set")
            y = np.concatenate([first, first + v])
        else:
            raise ValueError(mode)
        y = y.astype(dtype, copy=False)
    if aux or shape != y.shape:
        raise ValueError("unconsumed metadata or incorrect physical shape")
    if not np.isfinite(y.data if hasattr(y, "nnz") else np.asarray(y)).all():
        raise ValueError("nonfinite physical result")
    if mode == "wet" and not (y[~np.ma.getmaskarray(v)] > 0).all():
        raise ValueError("strict support was lost on cast")
    if (
        mode == "periodic_steps"
        and not ((y[:, :, :3] >= 0.0) & (y[:, :, :3] < float(attrs["period"]))).all()
    ):
        raise ValueError("periodic boundary rounded outside the box on cast")
    return Field(y, attrs, original)
