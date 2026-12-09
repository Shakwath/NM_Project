"""Safe expression parser for user supplied functions f(x).

The expression is parsed with the `ast` module and only a whitelist of node types, functions
and constants is accepted. `eval`/`exec` are never used, so names, attributes, subscripts,
comprehensions, lambdas and imports are rejected."""
from __future__ import annotations

import ast

import numpy as np


class ExpressionError(ValueError):
    """Raised for syntactically invalid or disallowed expressions."""


MAX_LENGTH, MAX_DEPTH, MAX_NODES = 200, 40, 200
FUNCTIONS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos,
    "atan": np.arctan, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "exp": np.exp,
    "log": np.log, "log10": np.log10, "sqrt": np.sqrt, "abs": np.abs,
}
CONSTANTS = {"pi": float(np.pi), "e": float(np.e)}
_BINARY = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
           ast.Div: np.divide, ast.Pow: np.power}
_UNARY = {ast.UAdd: np.positive, ast.USub: np.negative}
HELP = ("Allowed: numbers, x, pi, e, + - * / ^ (or **), parentheses and "
        + ", ".join(sorted(FUNCTIONS)) + ". Example: sin(x) + 0.5*x^2")


def _const(value):
    return lambda x: np.full_like(x, value)


def _build(node, var, depth=0):
    if depth > MAX_DEPTH:
        raise ExpressionError("expression is nested too deeply")
    if isinstance(node, ast.Expression):
        return _build(node.body, var, depth + 1)
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ExpressionError("only numeric constants are allowed")
        try:
            return _const(float(v))
        except OverflowError:
            raise ExpressionError("numeric constant is too large") from None
    if isinstance(node, ast.Name):
        if node.id == var:
            return lambda x: x
        if node.id in CONSTANTS:
            return _const(CONSTANTS[node.id])
        raise ExpressionError(f"unknown name '{node.id}'. " + HELP)
    if isinstance(node, ast.BinOp):
        op = _BINARY.get(type(node.op))
        if op is None:
            raise ExpressionError(f"operator {type(node.op).__name__} is not allowed. " + HELP)
        left, right = _build(node.left, var, depth + 1), _build(node.right, var, depth + 1)
        return lambda x: op(left(x), right(x))
    if isinstance(node, ast.UnaryOp):
        op = _UNARY.get(type(node.op))
        if op is None:
            raise ExpressionError("unary operator not allowed")
        operand = _build(node.operand, var, depth + 1)
        return lambda x: op(operand(x))
    if isinstance(node, ast.Call):
        if (not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS
                or node.keywords or len(node.args) != 1):
            raise ExpressionError("only calls of the form fn(argument) with a whitelisted fn are allowed. " + HELP)
        fn, arg = FUNCTIONS[node.func.id], _build(node.args[0], var, depth + 1)
        return lambda x: fn(arg(x))
    raise ExpressionError(f"'{type(node).__name__}' is not allowed in expressions. " + HELP)


def compile_expression(expr, var="x"):
    """Return a vectorised function f(x) (float64 in, float64 out) for the expression."""
    if not isinstance(expr, str) or not expr.strip():
        raise ExpressionError("expression is empty")
    if len(expr) > MAX_LENGTH:
        raise ExpressionError(f"expression longer than {MAX_LENGTH} characters")
    try:
        tree = ast.parse(expr.strip().replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"syntax error: {exc.msg}. " + HELP) from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ExpressionError("expression is too complex")
    inner = _build(tree, var)

    def f(x):
        xa = np.asarray(x, dtype=np.float64)
        with np.errstate(all="ignore"):
            out = inner(xa)
        return np.array(np.broadcast_to(out, xa.shape), dtype=np.float64)

    return f
