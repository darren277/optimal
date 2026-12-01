"""
Minimal reverse-mode automatic differentiation for the SciPy solver.

``Node`` is a scalar that records how it was computed. NumPy happily stores Nodes in
object arrays and routes ``+ * / **``, ``np.exp``, ``np.sum``, ``np.dot``, ``np.matmul``
etc. through their methods, so the ordinary ``NumpyBackend`` evaluates expressions over
Nodes unchanged. One evaluation then yields the value *and* the exact gradient, instead
of the n+1 evaluations finite differences need.

Comparisons are deliberately not defined: the DSL only allows comparing numbers/indices,
so comparing a decision variable raises a clear ExpressionError instead of silently
producing a non-smooth model.
"""
import math

import numpy as np


class Node:
    __slots__ = ("value", "parents", "index")

    def __init__(self, value, parents=(), index=None):
        self.value = float(value)
        self.parents = parents  # tuple of (Node, local derivative)
        self.index = index      # set on leaf nodes: position in the flat variable vector

    # --- arithmetic -------------------------------------------------------------------
    def __add__(self, other):
        if isinstance(other, Node):
            return Node(self.value + other.value, ((self, 1.0), (other, 1.0)))
        return Node(self.value + other, ((self, 1.0),))

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, Node):
            return Node(self.value - other.value, ((self, 1.0), (other, -1.0)))
        return Node(self.value - other, ((self, 1.0),))

    def __rsub__(self, other):
        return Node(other - self.value, ((self, -1.0),))

    def __mul__(self, other):
        if isinstance(other, Node):
            return Node(self.value * other.value, ((self, other.value), (other, self.value)))
        other = float(other)
        return Node(self.value * other, ((self, other),))

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, Node):
            return Node(self.value / other.value,
                        ((self, 1.0 / other.value), (other, -self.value / other.value ** 2)))
        other = float(other)
        return Node(self.value / other, ((self, 1.0 / other),))

    def __rtruediv__(self, other):
        other = float(other)
        return Node(other / self.value, ((self, -other / self.value ** 2),))

    def __pow__(self, other):
        if isinstance(other, Node):
            v = self.value ** other.value
            log_base = math.log(self.value) if self.value > 0 else 0.0
            return Node(v, ((self, other.value * self.value ** (other.value - 1)), (other, v * log_base)))
        other = float(other)
        if other == 0:
            return Node(1.0, ((self, 0.0),))
        return Node(self.value ** other, ((self, other * self.value ** (other - 1)),))

    def __rpow__(self, other):
        other = float(other)
        v = other ** self.value
        return Node(v, ((self, v * (math.log(other) if other > 0 else 0.0)),))

    def __neg__(self):
        return Node(-self.value, ((self, -1.0),))

    def __pos__(self):
        return self

    def __abs__(self):
        return Node(abs(self.value), ((self, math.copysign(1.0, self.value) if self.value else 0.0),))

    # --- functions NumPy calls on object elements ---------------------------------------
    def exp(self):
        v = math.exp(self.value)
        return Node(v, ((self, v),))

    def log(self):
        return Node(math.log(self.value), ((self, 1.0 / self.value),))

    def log10(self):
        return Node(math.log10(self.value), ((self, 1.0 / (self.value * math.log(10))),))

    def sqrt(self):
        v = math.sqrt(self.value)
        return Node(v, ((self, 0.5 / v if v else 0.0),))

    def sin(self):
        return Node(math.sin(self.value), ((self, math.cos(self.value)),))

    def cos(self):
        return Node(math.cos(self.value), ((self, -math.sin(self.value)),))

    def __repr__(self):
        return f"Node({self.value})"


def leaves(x):
    """Object array of leaf Nodes for the flat variable vector ``x``."""
    out = np.empty(len(x), dtype=object)
    for i, v in enumerate(x):
        out[i] = Node(v, index=i)
    return out


def value_of(v):
    if isinstance(v, Node):
        return v.value
    if isinstance(v, np.ndarray):
        if v.size != 1:
            raise ValueError("expected a scalar")
        return value_of(v.reshape(()).item())
    return float(v)


def gradient(output, n):
    """d(output)/dx as a dense vector of length ``n`` (zeros if ``output`` doesn't depend on x)."""
    grad = np.zeros(n)
    if isinstance(output, np.ndarray):
        output = output.reshape(()).item() if output.size == 1 else output
    if not isinstance(output, Node):
        return grad

    # Topological order (iterative DFS; expression graphs can be deep chains from sum()).
    order, seen, stack = [], set(), [(output, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.append((node, True))
        for parent, _ in node.parents:
            if id(parent) not in seen:
                stack.append((parent, False))

    adjoint = {id(output): 1.0}
    for node in reversed(order):
        d = adjoint.get(id(node), 0.0)
        if not d:
            continue
        if node.index is not None:
            grad[node.index] += d
        for parent, local in node.parents:
            adjoint[id(parent)] = adjoint.get(id(parent), 0.0) + d * local
    return grad
