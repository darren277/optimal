"""
Safe expression DSL shared by every solver.

Expressions are parsed with ``ast`` and evaluated by walking the tree; nothing is
ever passed to ``eval``. The same expression can be evaluated against different
backends: NumPy (for SciPy and for checking residuals of a solution) or PuLP
(for LP/MILP, where ``x`` is a vector of decision variables).

Supported syntax
----------------
* numbers, parameter names, ``x`` (the decision vector) and individual
  variable names (e.g. ``x0``) when they don't clash with anything else
* ``+  -  *  /  **  @`` and unary ``-``/``+``
* indexing and slicing with constant bounds: ``x[0]``, ``cost[2]``, ``x[1:4]``
* function calls from the backend's whitelist (see ``NUMPY_FUNCS`` /
  ``PULP_FUNCS``); constants ``pi`` and ``e``

This module must stay importable without NumPy/PuLP, because the API-facing
Lambda validates payloads before handing them to the solver Lambda.
"""
import ast
import math
import operator as op
from functools import lru_cache

MAX_EXPR_LENGTH = 20_000

CONSTANTS = {"pi": math.pi, "e": math.e}

# Names every backend understands. Backends may refuse some at evaluation time
# (e.g. PuLP refuses ``exp`` because it is nonlinear).
FUNCTION_NAMES = frozenset(
    {"sum", "dot", "quad", "exp", "log", "log10", "sqrt", "abs", "sin", "cos", "square"}
)

RESERVED_NAMES = frozenset({"x"}) | FUNCTION_NAMES | frozenset(CONSTANTS)

_BIN_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
}
_UNARY_OPS = {ast.USub: op.neg, ast.UAdd: op.pos}


class ExpressionError(ValueError):
    """Raised for syntax the DSL doesn't allow or names it can't resolve."""


class NonLinearError(ExpressionError):
    """Raised by linear backends when an expression isn't linear in x."""


@lru_cache(maxsize=512)
def parse(expr):
    """Parse and structurally check an expression; cached because SciPy re-evaluates constantly."""
    if not isinstance(expr, str) or not expr.strip():
        raise ExpressionError("expression must be a non-empty string")
    if len(expr) > MAX_EXPR_LENGTH:
        raise ExpressionError(f"expression longer than {MAX_EXPR_LENGTH} characters")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise ExpressionError(f"syntax error in {expr!r}: {e.msg}") from None
    _check_structure(tree.body, expr)
    return tree.body


def _check_structure(node, expr):
    for child in ast.walk(node):
        if isinstance(child, (ast.Expression, ast.Load, ast.operator, ast.unaryop, ast.Slice)):
            continue
        if isinstance(child, ast.Constant):
            if isinstance(child.value, bool) or not isinstance(child.value, (int, float)):
                raise ExpressionError(f"only numeric literals are allowed (in {expr!r})")
        elif isinstance(child, ast.BinOp):
            if type(child.op) not in _BIN_OPS and not isinstance(child.op, ast.MatMult):
                raise ExpressionError(f"operator {type(child.op).__name__} not allowed (in {expr!r})")
        elif isinstance(child, ast.UnaryOp):
            if type(child.op) not in _UNARY_OPS:
                raise ExpressionError(f"operator {type(child.op).__name__} not allowed (in {expr!r})")
        elif isinstance(child, ast.Call):
            if not isinstance(child.func, ast.Name) or child.func.id not in FUNCTION_NAMES:
                name = getattr(child.func, "id", "?")
                raise ExpressionError(
                    f"unknown function {name!r} (allowed: {', '.join(sorted(FUNCTION_NAMES))})"
                )
            if child.keywords:
                raise ExpressionError("keyword arguments are not allowed")
        elif isinstance(child, (ast.Name, ast.Subscript, ast.Tuple)):
            continue
        else:
            raise ExpressionError(f"{type(child).__name__} is not allowed in expressions (in {expr!r})")


def names_used(expr):
    """Return the set of free names (excluding function names) referenced by ``expr``."""
    out = set()
    for node in ast.walk(parse(expr)):
        if isinstance(node, ast.Call):
            continue
        if isinstance(node, ast.Name):
            out.add(node.id)
    # Function names appear as Name nodes under Call.func; drop them.
    return out - FUNCTION_NAMES


def evaluate(expr, env, backend):
    """Evaluate ``expr`` with variables from ``env`` using a backend's functions/operators."""
    return _Evaluator(env, backend).visit(parse(expr))


class _Evaluator:
    def __init__(self, env, backend):
        self.env = env
        self.backend = backend

    def visit(self, node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            if node.id in CONSTANTS:
                return CONSTANTS[node.id]
            raise ExpressionError(f"unknown name {node.id!r}")
        if isinstance(node, ast.BinOp):
            left, right = self.visit(node.left), self.visit(node.right)
            if isinstance(node.op, ast.MatMult):
                return self.backend.matmul(left, right)
            return self.backend.binop(_BIN_OPS[type(node.op)], left, right)
        if isinstance(node, ast.UnaryOp):
            return _UNARY_OPS[type(node.op)](self.visit(node.operand))
        if isinstance(node, ast.Call):
            fn = self.backend.function(node.func.id)
            return fn(*[self.visit(a) for a in node.args])
        if isinstance(node, ast.Subscript):
            return self.visit(node.value)[self._index(node.slice)]
        raise ExpressionError(f"cannot evaluate {type(node).__name__}")

    def _index(self, node):
        if isinstance(node, ast.Slice):
            parts = [self._int(p) if p is not None else None for p in (node.lower, node.upper, node.step)]
            return slice(*parts)
        if isinstance(node, ast.Tuple):  # 2-D parameter indexing: A[i, j]
            return tuple(self._index(e) for e in node.elts)
        return self._int(node)

    def _int(self, node):
        value = self.visit(node)
        try:
            as_int = int(value)
        except (TypeError, ValueError):
            raise ExpressionError("indices must be constant integers") from None
        if as_int != value:
            raise ExpressionError("indices must be integers")
        return as_int
