"""Shared numerical scoring on the observed one-dimensional field."""
from functools import lru_cache
import math
from pathlib import Path

import h5py
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.interpolate import make_interp_spline

from math_tokenizer.eqgpt.corpus_conversion import T, U, X, gre_expression


FRAMES, POINTS = 20, 128


def terms(gre):
    body = list(gre[1:-1])
    boundaries = [-1, *(i for i, token in enumerate(body) if token == 2), len(body)]
    return tuple(tuple(body[a + 1:b]) for a, b in zip(boundaries, boundaries[1:]))


@lru_cache(maxsize=8192)
def expression(term):
    return sp.expand(gre_expression([5, *term, 1]).doit())


@lru_cache(maxsize=8192)
def structure(gre):
    # Expand product rules and discard the numerical multiplier of each monomial.
    return tuple(sorted({sp.srepr(body.as_coeff_Mul()[1])
                         for term in terms(gre) for body in sp.Add.make_args(expression(term))}))


@lru_cache(maxsize=8192)
def term_function(term):
    expr = expression(term)
    derivatives = sorted(expr.atoms(sp.Derivative), key=sp.default_sort_key)
    orders = tuple((d.variables.count(T), d.variables.count(X)) for d in derivatives)
    if any(d.expr != U or set(d.variables) - {T, X} for d in derivatives):
        raise ValueError('Unsupported differential operator')
    arguments = sp.symbols(f'd0:{len(orders)}')
    fn = sp.lambdify((T, X, U, *arguments), expr.xreplace(dict(zip(derivatives, arguments))), 'numpy')
    return orders, fn


def read_observation(cache, row, sim_id):
    path = Path(cache) / row['path'] / 'numerical' / f'{sim_id:04d}.h5'
    with h5py.File(path) as f:
        u = np.asarray(f[f"measured_data/{row['field']}"][:FRAMES], dtype=float)
        t = np.asarray(f['t'][:FRAMES]).reshape(-1)
        x = np.asarray(f['x']).reshape(-1)
    if (u.shape != (FRAMES, len(x)) or len(t) != FRAMES or len(x) < 8
            or not all(np.isfinite(a).all() for a in (t, x, u))
            or not all(np.all(np.diff(a) > 0) for a in (t, x))):
        raise ValueError(f'Invalid trajectory {path}')
    if len(x) != POINTS:
        grid = np.linspace(x[0], x[-1], POINTS)
        u = make_interp_spline(x, u, k=5, axis=1)(grid)
        x = grid
    return Observation(t, x, u, row['boundary'])


class Observation:
    def __init__(self, t, x, u, boundary):
        self.t, self.x, self.u, self.boundary = t, x, u, boundary
        self.derivatives = {(0, 0): u}
        self.columns = {}
        self.time_spline = None
        self.space_splines = {}

    def features(self):
        t, x, u = self.t, self.x, self.u
        scale = max(float(u.std()), 1e-8)
        center = float(u.mean())
        z = (u - center) / scale
        gradient = np.gradient(z, x, axis=1) * (x[-1] - x[0])
        spectrum = np.fft.rfft(z, axis=1, norm='ortho')
        spectrum = np.pad(spectrum, ((0, 0), (0, len(x) - spectrum.shape[1])))
        metadata = [np.log(np.diff(t).mean()), np.log(x[-1] - x[0]),
                    float(self.boundary == 'periodic'), float('dirichlet' in self.boundary.lower()),
                    np.arcsinh(center), np.log(scale)]
        return np.concatenate((z, np.arcsinh(gradient), np.arcsinh(spectrum.real),
                               np.arcsinh(spectrum.imag), np.arcsinh(x)[None],
                               np.broadcast_to(np.array(metadata)[:, None], (len(metadata), len(x))))).astype('float32')

    def derivative(self, order):
        if order not in self.derivatives:
            nt, nx = order
            if nt > 5 or nx > 5:
                raise ValueError('Derivative beyond spline degree')
            values = self.u
            if nt:
                if self.time_spline is None:
                    self.time_spline = make_interp_spline(self.t, values, k=5, axis=0)
                values = self.time_spline(self.t, nu=nt)
            if nx:
                if nt not in self.space_splines:
                    self.space_splines[nt] = make_interp_spline(self.x, values, k=5, axis=1)
                values = self.space_splines[nt](self.x, nu=nx)
            self.derivatives[order] = values
        return self.derivatives[order]

    def column(self, term):
        if term not in self.columns:
            orders, fn = term_function(term)
            with np.errstate(all='ignore'):
                values = fn(self.t[:, None], self.x[None], self.u,
                            *(self.derivative(order) for order in orders))
            values = np.broadcast_to(values, self.u.shape)[3:-3, 4:-4].ravel()
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite PDE term')
            self.columns[term] = values
        return self.columns[term]

    def fit(self, gre):
        parts = terms(gre)
        left = next((i for i, term in enumerate(parts) if term == (6,)),
                    next((i for i, term in enumerate(parts) if term == (13,)), None))
        if left is None or not 2 <= len(parts) <= 24:
            raise ValueError('Expected a pure temporal term and at least one other term')
        columns = [self.column(term) for term in parts]
        target = columns[left]
        matrix = np.column_stack(columns[:left] + columns[left + 1:])
        # Fit and rank on disjoint interleaved interior points of the observation.
        fitted = np.arange(len(target)) % 3 != 0
        norms = np.sqrt(np.mean(matrix[fitted] ** 2, axis=0))
        scale = np.sqrt(np.mean(target[fitted] ** 2))
        if np.any(norms <= 1e-12) or scale <= 1e-12:
            raise ValueError('Degenerate PDE term')
        weights, _, rank, _ = np.linalg.lstsq(matrix[fitted] / norms, -target[fitted] / scale, rcond=1e-8)
        if rank != len(weights):
            raise ValueError('Rank-deficient candidate')
        values = weights * scale / norms
        residual = target[~fitted] + matrix[~fitted] @ values
        error = np.linalg.norm(residual) / max(np.linalg.norm(target[~fitted]), 1e-12)
        if not np.isfinite(error):
            raise ValueError('Nonfinite residual')
        return float(error), np.insert(values, left, 1.0).tolist()


    def rollout_error(self, gre, weights):
        """Integrate supported periodic first-order-in-time candidates on the observed grid."""
        parts = terms(gre)
        if self.boundary != 'periodic' or (6,) not in parts:
            return None
        left = parts.index((6,))
        components = [(weight, term_function(term)) for i, (term, weight) in enumerate(zip(parts, weights))
                      if i != left]
        if any(nt or nx > 2 for _, (orders, _) in components for nt, nx in orders):
            return None
        x, t, u = self.x, self.t, self.u
        closed = np.allclose(u[:, 0], u[:, -1], rtol=1e-5, atol=1e-7)
        if closed:
            x, u = x[:-1], u[:, :-1]
        dx = np.diff(x)
        if not np.allclose(dx, dx.mean(), rtol=1e-4, atol=1e-10):
            return None
        frequencies = 2j * np.pi * np.fft.rfftfreq(len(x), dx.mean())
        required = {nx for _, (orders, _) in components for _, nx in orders if nx}
        evaluations = 0
        threshold = 100 * max(float(np.max(np.abs(u))), 1e-4)

        def rhs(time, state):
            nonlocal evaluations
            evaluations += 1
            if evaluations > 1500 or np.max(np.abs(state)) > threshold:
                raise ValueError('Unstable rollout or RHS evaluation budget exceeded')
            columns = {0: state}
            spectrum = np.fft.rfft(state)
            for order in required:
                columns[order] = np.fft.irfft(frequencies ** order * spectrum, n=len(x))
            with np.errstate(all='ignore'):
                change = sum(weight * fn(time, x, state, *(columns[nx] for _, nx in orders))
                             for weight, (orders, fn) in components)
            change = np.broadcast_to(-change / weights[left], state.shape)
            if not np.isfinite(change).all():
                raise ValueError('Nonfinite rollout')
            return change

        try:
            solved = solve_ivp(rhs, (t[0], t[-1]), u[0], t_eval=t, rtol=1e-5, atol=1e-7)
        except (ValueError, FloatingPointError):
            return None
        if not solved.success:
            return None
        return float(np.linalg.norm(solved.y.T[1:] - u[1:]) / max(np.linalg.norm(u[1:]), 1e-12))


def coefficient_error(predicted, values, truth, expected):
    def normalized(gre, weights):
        expanded = sp.Add(*(weight * expression(term) for term, weight in zip(terms(gre), weights, strict=True)))
        result = {body: float(value) for body, value in expanded.as_coefficients_dict().items()}
        pivot = result.get(U.diff(T), result.get(U.diff(T, 2), 0.0))
        if not pivot or not math.isfinite(pivot):
            return {}
        result = {key: value / pivot for key, value in result.items()}
        return result if all(map(math.isfinite, result.values())) else {}
    a, b = normalized(predicted, values), normalized(truth, expected)
    if not a or not b:
        return None, False
    keys = a.keys() | b.keys()
    expected = [b.get(k, 0) for k in keys]
    errors = [abs(a.get(k, 0) - value) for k, value in zip(keys, expected, strict=True)]
    relative = math.hypot(*errors) / math.hypot(*expected)
    if not math.isfinite(relative):
        return None, False
    return relative, all(error <= max(0.01, 0.1 * abs(value))
                         for error, value in zip(errors, expected, strict=True))
