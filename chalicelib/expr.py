"""
Safe expression DSL shared by every solver.

Expressions are parsed with ``ast`` and evaluated by walking the tree; nothing is
ever passed to ``eval``. The same expression can be evaluated against different
backends: NumPy (for SciPy and for checking residuals of a solution) or PuLP
(for LP/MILP, where variables are ``pulp.LpVariable`` objects).

Supported syntax
----------------
* numbers, parameter names, set names, ``x`` (every decision variable, flattened) and
  each variable or variable block by name (``x0``, ``assign``)
* ``+  -  *  /  **  @`` and unary ``-``/``+``
* indexing and slicing: ``x[0]``, ``cost[n]``, ``assign[n, s]``, ``assign[n, :]``, ``x[1:4]``
* generator sums over sets, with optional filters::

      sum(cost[n] * assign[n, s] for n in nurses for s in shifts if avail[n, s] > 0)

  Loop variables are integer positions into the set, so they index arrays directly.
* comparisons (``< <= > >= == !=``), ``and``/``or``/``not`` between numbers or loop
  indices -- meant for ``if`` filters and ``where`` clauses, not decision variables
* function calls from the backend's whitelist (see ``FUNCTION_NAMES``); constants ``pi`` and ``e``

This module must stay importable without NumPy/PuLP, because the API-facing
Lambda validates payloads before handing them to the solver Lambda.
"""
import ast
import math
import operator as op
from collections import ChainMap
from functools import lru_cache

MAX_EXPR_LENGTH = 20_000
MAX_COMPREHENSION_ITEMS = 1_000_000

CONSTANTS = {"pi": math.pi, "e": math.e}

# Names every backend understands. Backends may refuse some at evaluation time
# (e.g. PuLP refuses ``exp`` because it is nonlinear).
FUNCTION_NAMES = frozenset(
    {"sum", "dot", "quad", "exp", "log", "log10", "sqrt", "abs", "sin", "cos", "square", "len"}
)

RESERVED_NAMES = frozenset({"x"}) | FUNCTION_NAMES | frozenset(CONSTANTS)

_BIN_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
}
_UNARY_OPS = {ast.USub: op.neg, ast.UAdd: op.pos, ast.Not: op.not_}
_CMP_OPS = {
    ast.Lt: op.lt, ast.LtE: op.le, ast.Gt: op.gt, ast.GtE: op.ge, ast.Eq: op.eq, ast.NotEq: op.ne,
}
_ALLOWED_NODES = (
    ast.Expression, ast.Load, ast.Store, ast.Slice, ast.Name, ast.Subscript, ast.Tuple,
    ast.GeneratorExp, ast.ListComp, ast.comprehension, ast.Compare, ast.BoolOp, ast.And, ast.Or,
    ast.operator, ast.unaryop, ast.cmpop,
)


class ExpressionError(ValueError):
    """Raised for syntax the DSL doesn't allow or names it can't resolve."""


class NonLinearError(ExpressionError):
    """Raised by linear backends when an expression isn't linear in the variables."""


class IndexSet:
    """A named index set. Iterating yields integer positions; ``labels`` keeps the user's labels."""

    __slots__ = ("name", "labels")

    def __init__(self, name, labels):
        self.name = name
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __iter__(self):
        return iter(range(len(self.labels)))

    def __repr__(self):
        return f"IndexSet({self.name!r}, {len(self.labels)} items)"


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
        if isinstance(child, ast.Constant):
            if isinstance(child.value, bool) or not isinstance(child.value, (int, float)):
                raise ExpressionError(f"only numeric literals are allowed (in {expr!r})")
        elif isinstance(child, ast.BinOp):
            if type(child.op) not in _BIN_OPS and not isinstance(child.op, ast.MatMult):
                raise ExpressionError(f"operator {type(child.op).__name__} not allowed (in {expr!r})")
        elif isinstance(child, ast.UnaryOp):
            if type(child.op) not in _UNARY_OPS:
                raise ExpressionError(f"operator {type(child.op).__name__} not allowed (in {expr!r})")
        elif isinstance(child, ast.Compare):
            if any(type(o) not in _CMP_OPS for o in child.ops):
                raise ExpressionError(f"only < <= > >= == != comparisons are allowed (in {expr!r})")
        elif isinstance(child, ast.Call):
            if not isinstance(child.func, ast.Name) or child.func.id not in FUNCTION_NAMES:
                name = getattr(child.func, "id", "?")
                raise ExpressionError(
                    f"unknown function {name!r} (allowed: {', '.join(sorted(FUNCTION_NAMES))})"
                )
            if child.keywords:
                raise ExpressionError("keyword arguments are not allowed")
        elif isinstance(child, ast.comprehension):
            if child.is_async or not isinstance(child.target, ast.Name):
                raise ExpressionError(f"comprehensions must look like 'for i in some_set' (in {expr!r})")
            if not isinstance(child.iter, ast.Name):
                raise ExpressionError(f"comprehensions can only iterate over a set name (in {expr!r})")
        elif not isinstance(child, _ALLOWED_NODES):
            raise ExpressionError(f"{type(child).__name__} is not allowed in expressions (in {expr!r})")


def names_used(expr):
    """Free names referenced by ``expr`` (excluding function names and comprehension loop variables)."""
    tree = parse(expr)
    bound = {g.target.id for g in ast.walk(tree) if isinstance(g, ast.comprehension)}
    loaded = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return loaded - FUNCTION_NAMES - bound


def comprehension_sets(expr):
    """Names that comprehensions in ``expr`` iterate over (must be sets)."""
    return {g.iter.id for g in ast.walk(parse(expr)) if isinstance(g, ast.comprehension)}


def evaluate(expr, env, backend):
    """Evaluate ``expr`` with variables from ``env`` using a backend's functions/operators."""
    return _Evaluator(env, backend).visit(parse(expr))


def _is_scalar_number(v):
    if isinstance(v, (bool, int, float)):
        return True
    return getattr(v, "shape", None) == () and hasattr(v, "item")  # NumPy scalar / 0-d array


class _Evaluator:
    def __init__(self, env, backend):
        self.env = env
        self.backend = backend
        self.items = 0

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
            if isinstance(left, IndexSet) or isinstance(right, IndexSet):
                raise ExpressionError("a set can't be used in arithmetic; iterate over it or use len(set)")
            if isinstance(node.op, ast.MatMult):
                return self.backend.matmul(left, right)
            return self.backend.binop(_BIN_OPS[type(node.op)], left, right)
        if isinstance(node, ast.UnaryOp):
            value = self.visit(node.operand)
            if isinstance(node.op, ast.Not):
                return not self._condition(value)
            return _UNARY_OPS[type(node.op)](value)
        if isinstance(node, ast.Compare):
            left = self._comparable(self.visit(node.left))
            for cmp_op, right_node in zip(node.ops, node.comparators):
                right = self._comparable(self.visit(right_node))
                if not _CMP_OPS[type(cmp_op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(self._condition(self.visit(v)) for v in node.values)
            return any(self._condition(self.visit(v)) for v in node.values)
        if isinstance(node, (ast.GeneratorExp, ast.ListComp)):
            out = []
            self._comprehend(node.elt, node.generators, out)
            return out
        if isinstance(node, ast.Call):
            if node.func.id == "len":
                if len(node.args) != 1:
                    raise ExpressionError("len() takes exactly one argument")
                return len(self.visit(node.args[0]))
            fn = self.backend.function(node.func.id)
            return fn(*[self.visit(a) for a in node.args])
        if isinstance(node, ast.Subscript):
            target = self.visit(node.value)
            if isinstance(target, IndexSet):
                raise ExpressionError(f"set {target.name!r} can't be indexed; iterate over it instead")
            return target[self._index(node.slice)]
        raise ExpressionError(f"cannot evaluate {type(node).__name__}")

    def _comprehend(self, elt, generators, out):
        gen, rest = generators[0], generators[1:]
        iterable = self.visit(gen.iter)
        if not isinstance(iterable, IndexSet):
            raise ExpressionError(f"comprehensions can only iterate over sets; {gen.iter.id!r} is not a set")
        outer = self.env
        try:
            for i in iterable:
                self.env = ChainMap({gen.target.id: i}, outer)
                if not all(self._condition(self.visit(cond)) for cond in gen.ifs):
                    continue
                if rest:
                    self._comprehend(elt, rest, out)
                else:
                    self.items += 1
                    if self.items > MAX_COMPREHENSION_ITEMS:
                        raise ExpressionError(f"comprehension produced more than {MAX_COMPREHENSION_ITEMS} items")
                    out.append(self.visit(elt))
        finally:
            self.env = outer

    @staticmethod
    def _comparable(value):
        if not _is_scalar_number(value):
            raise ExpressionError(
                "comparisons only work between numbers or loop indices (use them in 'if'/'where' filters, "
                "not on decision variables or whole arrays)"
            )
        return value

    def _condition(self, value):
        return bool(self._comparable(value))

    def _index(self, node):
        if isinstance(node, ast.Slice):
            parts = [self._int(p) if p is not None else None for p in (node.lower, node.upper, node.step)]
            return slice(*parts)
        if isinstance(node, ast.Tuple):  # multi-dimensional indexing: A[i, j]
            return tuple(self._index(e) for e in node.elts)
        return self._int(node)

    def _int(self, node):
        value = self.visit(node)
        if not _is_scalar_number(value):
            raise ExpressionError("indices must be integers or loop variables, not decision variables or arrays")
        as_int = int(value)
        if as_int != value:
            raise ExpressionError("indices must be integers")
        return as_int
