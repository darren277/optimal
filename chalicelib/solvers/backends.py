"""
Evaluation backends for the expression DSL.

* ``NumpyBackend`` -- float arrays; used by SciPy and to check residuals of any solution.
* ``PulpBackend``  -- ``x`` is an object array of ``pulp.LpVariable``; only linear forms are allowed.
"""
import numpy as np

from chalicelib.expr import NonLinearError


class NumpyBackend:
    _FUNCS = {
        "sum": np.sum,
        "dot": np.dot,
        "quad": lambda Q, v: np.dot(np.asarray(v), np.dot(np.asarray(Q), np.asarray(v))),
        "exp": np.exp,
        "log": np.log,
        "log10": np.log10,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "sin": np.sin,
        "cos": np.cos,
        "square": np.square,
    }

    def function(self, name):
        return self._FUNCS[name]

    @staticmethod
    def binop(fn, left, right):
        return fn(left, right)

    @staticmethod
    def matmul(left, right):
        return np.matmul(left, right)


class PulpBackend:
    """Linear-only backend. Anything nonlinear in x raises ``NonLinearError``."""

    def __init__(self):
        import pulp

        self.pulp = pulp

    def _is_expr(self, v):
        return isinstance(v, (self.pulp.LpAffineExpression, self.pulp.LpVariable))

    def _has_vars(self, v):
        if self._is_expr(v):
            return True
        if isinstance(v, np.ndarray) and v.dtype == object:
            return any(self._is_expr(item) for item in v.flat)
        return False

    def _sum(self, v):
        if isinstance(v, np.ndarray):
            return self.pulp.lpSum(v.ravel().tolist())
        if isinstance(v, (list, tuple)):
            return self.pulp.lpSum(v)
        return v

    def _dot(self, a, b):
        a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
        if self._has_vars(a) and self._has_vars(b):
            raise NonLinearError("dot() of two variable vectors is quadratic; use scipy_slsqp")
        if a.ndim == 2 or b.ndim == 2:
            return self.matmul(a, b)
        if a.shape != b.shape:
            raise ValueError(f"dot(): shape mismatch {a.shape} vs {b.shape}")
        return self.pulp.lpSum(ai * bi for ai, bi in zip(a.tolist(), b.tolist()))

    def function(self, name):
        if name == "sum":
            return self._sum
        if name == "dot":
            return self._dot
        if name == "abs":
            def _abs(v):
                if self._has_vars(v):
                    raise NonLinearError("abs() of a variable is not linear; add an auxiliary variable instead")
                return np.abs(v)
            return _abs

        def _nonlinear(*args):
            if any(self._has_vars(a) for a in args):
                raise NonLinearError(f"{name}() of a decision variable is nonlinear; use scipy_slsqp")
            return NumpyBackend._FUNCS[name](*args)

        return _nonlinear

    def binop(self, fn, left, right):
        lv, rv = self._has_vars(left), self._has_vars(right)
        if lv and rv and fn.__name__ in ("mul", "truediv", "pow"):
            raise NonLinearError("product/quotient/power of two variable expressions is nonlinear; use scipy_slsqp")
        if rv and fn.__name__ in ("truediv", "pow"):
            raise NonLinearError("dividing by or raising to a decision variable is nonlinear; use scipy_slsqp")
        if lv and fn.__name__ == "pow":
            if np.ndim(right) == 0 and float(right) == 1:
                return left
            raise NonLinearError("powers of decision variables are nonlinear; use scipy_slsqp")
        if fn.__name__ == "truediv" and not lv:
            return fn(left, right)
        if fn.__name__ == "truediv":  # variables / constant -> multiply by reciprocal
            return np.multiply(left, 1.0 / np.asarray(right, dtype=float)) if isinstance(left, np.ndarray) else left * (1.0 / float(right))
        return fn(left, right)

    def matmul(self, left, right):
        left, right = np.asarray(left, dtype=object), np.asarray(right, dtype=object)
        if self._has_vars(left) and self._has_vars(right):
            raise NonLinearError("matrix product of two variable expressions is nonlinear; use scipy_slsqp")
        if left.ndim == 1 and right.ndim == 1:
            return self._dot(left, right)
        if left.ndim == 2 and right.ndim == 1:
            return np.array([self.pulp.lpSum(a * b for a, b in zip(row, right.tolist())) for row in left.tolist()], dtype=object)
        if left.ndim == 1 and right.ndim == 2:
            return np.array([self.pulp.lpSum(a * b for a, b in zip(left.tolist(), col)) for col in right.T.tolist()], dtype=object)
        raise ValueError("@ only supports vector/matrix operands")


class ScipBackend:
    """
    SCIP backend: linear and nonlinear expressions over ``pyscipopt`` variables. Nonlinear terms
    become SCIP expression trees, which SCIP solves to global optimality by spatial branch-and-bound.
    """

    def __init__(self):
        import pyscipopt

        self.scip = pyscipopt
        self._expr_types = (pyscipopt.Expr, pyscipopt.scip.GenExpr)

    def _is_expr(self, v):
        return isinstance(v, self._expr_types)

    def _has_vars(self, v):
        if self._is_expr(v):
            return True
        if isinstance(v, np.ndarray) and v.dtype == object:
            return any(self._is_expr(item) for item in v.flat)
        if isinstance(v, (list, tuple)):
            return any(self._has_vars(item) for item in v)
        return False

    @staticmethod
    def _plain(v):
        return v.item() if isinstance(v, np.generic) else v

    def _elementwise(self, fn, v):
        if isinstance(v, np.ndarray):
            out = np.empty(v.shape, dtype=object)
            for idx, item in np.ndenumerate(v):
                out[idx] = fn(item)
            return out
        if isinstance(v, (list, tuple)):
            return self._elementwise(fn, self._as_object_array(v))
        return fn(v)

    @staticmethod
    def _as_object_array(items):
        out = np.empty(len(items), dtype=object)
        for i, item in enumerate(items):
            out[i] = item
        return out

    def _sum(self, v):
        if isinstance(v, np.ndarray):
            return self.scip.quicksum(v.ravel().tolist())
        if isinstance(v, (list, tuple)):
            return self.scip.quicksum(v)
        return v

    def _dot(self, a, b):
        a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
        if a.ndim == 2 or b.ndim == 2:
            return self.matmul(a, b)
        if a.shape != b.shape:
            raise ValueError(f"dot(): shape mismatch {a.shape} vs {b.shape}")
        return self.scip.quicksum(self._plain(ai) * self._plain(bi) for ai, bi in zip(a.tolist(), b.tolist()))

    def function(self, name):
        s = self.scip
        if name == "sum":
            return self._sum
        if name == "dot":
            return self._dot
        if name == "quad":
            return lambda Q, v: self._dot(v, self.matmul(Q, v))
        if name == "square":
            return lambda v: self._elementwise(lambda t: t * t, v)
        if name == "abs":
            return lambda v: self._elementwise(abs, v)
        scip_fns = {
            "exp": s.exp, "log": s.log, "sqrt": s.sqrt, "sin": s.sin, "cos": s.cos,
            "log10": lambda t: s.log(t) * (1.0 / np.log(10.0)),
        }

        def apply(v):
            if not self._has_vars(v):
                return NumpyBackend._FUNCS[name](v)
            return self._elementwise(lambda t: scip_fns[name](t) if self._is_expr(t) else NumpyBackend._FUNCS[name](t), v)

        return apply

    def binop(self, fn, left, right):
        left, right = self._plain(left), self._plain(right)
        if fn.__name__ == "pow" and self._has_vars(right):
            # c ** f(x) == exp(f(x) * log(c)); f(x) ** g(x) == exp(g(x) * log(f(x)))
            def power(base, exponent):
                if not self._is_expr(exponent):
                    return base ** float(exponent)
                log_base = self.scip.log(base) if self._is_expr(base) else float(np.log(base))
                return self.scip.exp(exponent * log_base)
            if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
                return np.frompyfunc(power, 2, 1)(left, right)
            return power(left, right)
        if fn.__name__ == "pow" and not isinstance(right, np.ndarray):
            right = float(right)
            if right == int(right) and right >= 0 and self._has_vars(left):
                return self._elementwise(lambda t: self._int_power(t, int(right)), left)
        return fn(left, right)

    @staticmethod
    def _int_power(t, k):
        if k == 0:
            return 1.0
        if k == 1:
            return t
        return t ** k

    def matmul(self, left, right):
        left, right = np.asarray(left, dtype=object), np.asarray(right, dtype=object)
        q = self.scip.quicksum
        plain = self._plain
        if left.ndim == 1 and right.ndim == 1:
            return self._dot(left, right)
        if left.ndim == 2 and right.ndim == 1:
            return self._as_object_array([q(plain(a) * plain(b) for a, b in zip(row, right.tolist())) for row in left.tolist()])
        if left.ndim == 1 and right.ndim == 2:
            return self._as_object_array([q(plain(a) * plain(b) for a, b in zip(left.tolist(), col)) for col in right.T.tolist()])
        raise ValueError("@ only supports vector/matrix operands")
