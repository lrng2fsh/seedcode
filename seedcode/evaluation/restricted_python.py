"""Bounded interpreter for a small Python subset; never executes candidate bytecode."""
from __future__ import annotations

import ast
import operator


class Rejected(ValueError):
    """Unsupported syntax, value or resource budget."""


BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
       ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
CALLS = {"abs": abs, "len": len, "sum": sum, "min": min, "max": max, "sorted": sorted}
ALLOWED = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
           ast.Assign, ast.If, ast.For, ast.Pass, ast.Name, ast.Load, ast.Store,
           ast.Constant, ast.List, ast.Tuple, ast.BinOp, ast.UnaryOp, ast.Compare,
           ast.BoolOp, ast.IfExp, ast.Call, ast.Subscript, ast.Slice,
           ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or, *BIN, *CMP)


def bounded(value):
    if type(value) is int and abs(value) <= 10**9:
        return value
    if value is None or type(value) is bool:
        return value
    if type(value) in (list, tuple) and len(value) <= 64:
        if all(type(v) in (int, bool) or v is None for v in value):
            for v in value:
                bounded(v)
            return value
    raise Rejected("value outside supported domain")


def parse_function(source: str, name: str, parameters: tuple[str, ...]):
    if len(source) > 2048:
        raise Rejected("source too long")
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    if len(nodes) > 256 or any(type(n) not in ALLOWED for n in nodes):
        raise Rejected("unsupported syntax")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise Rejected("expected exactly one function")
    fn = tree.body[0]
    a = fn.args
    if (fn.name != name or tuple(x.arg for x in a.args) != parameters
            or a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg
            or a.defaults or a.kw_defaults or fn.decorator_list or fn.returns
            or any(x.annotation for x in a.args)):
        raise Rejected("unexpected signature")
    for n in nodes:
        if isinstance(n, ast.Call) and (not isinstance(n.func, ast.Name)
                or n.func.id not in (*CALLS, "range") or n.keywords):
            raise Rejected("unsupported call")
        if isinstance(n, ast.Assign) and (len(n.targets) != 1
                or not isinstance(n.targets[0], ast.Name)):
            raise Rejected("unsupported assignment")
        if isinstance(n, ast.For) and (not isinstance(n.target, ast.Name) or n.orelse):
            raise Rejected("unsupported loop")
        if isinstance(n, ast.Constant):
            bounded(n.value)
    return fn


class Interpreter:
    def __init__(self, budget=2048):
        self.budget = budget

    def tick(self):
        self.budget -= 1
        if self.budget < 0:
            raise Rejected("instruction budget exhausted")

    def expr(self, n, env):
        self.tick()
        e = lambda x: self.expr(x, env)
        if isinstance(n, ast.Constant):
            return bounded(n.value)
        if isinstance(n, ast.Name):
            return env[n.id]
        if isinstance(n, (ast.List, ast.Tuple)):
            values = [e(x) for x in n.elts]
            return bounded(values if isinstance(n, ast.List) else tuple(values))
        if isinstance(n, ast.BinOp):
            a, b = e(n.left), e(n.right)
            if type(a) is not int or type(b) is not int:
                raise Rejected("arithmetic requires integers")
            return bounded(BIN[type(n.op)](a, b))
        if isinstance(n, ast.UnaryOp):
            a = e(n.operand)
            if isinstance(n.op, ast.Not):
                return not a
            if type(a) is not int:
                raise Rejected("arithmetic requires integers")
            return bounded(-a if isinstance(n.op, ast.USub) else a)
        if isinstance(n, ast.Compare):
            a = e(n.left)
            for op, rhs in zip(n.ops, n.comparators):
                b = e(rhs)
                if not CMP[type(op)](a, b):
                    return False
                a = b
            return True
        if isinstance(n, ast.BoolOp):
            for x in n.values:
                v = e(x)
                if (isinstance(n.op, ast.And) and not v) or (isinstance(n.op, ast.Or) and v):
                    return v
            return v
        if isinstance(n, ast.IfExp):
            return e(n.body if e(n.test) else n.orelse)
        if isinstance(n, ast.Subscript):
            seq = e(n.value)
            if type(seq) not in (list, tuple):
                raise Rejected("indexing requires a sequence")
            if isinstance(n.slice, ast.Slice):
                idx = slice(*(e(x) if x is not None else None
                              for x in (n.slice.lower, n.slice.upper, n.slice.step)))
            else:
                idx = e(n.slice)
            return bounded(seq[idx])
        if isinstance(n, ast.Call):
            args = [e(x) for x in n.args]
            name = n.func.id
            if name == "range":
                r = range(*args)
                if len(r) > 64:
                    raise Rejected("range too long")
                return bounded(list(r))
            return bounded(CALLS[name](*args))
        raise Rejected("unsupported expression")

    def block(self, statements, env):
        for n in statements:
            self.tick()
            if isinstance(n, ast.Return):
                return True, self.expr(n.value, env) if n.value is not None else None
            if isinstance(n, ast.Assign):
                env[n.targets[0].id] = self.expr(n.value, env)
            elif isinstance(n, ast.If):
                done, value = self.block(n.body if self.expr(n.test, env) else n.orelse, env)
                if done:
                    return done, value
            elif isinstance(n, ast.For):
                seq = self.expr(n.iter, env)
                if type(seq) not in (list, tuple):
                    raise Rejected("loop requires a bounded sequence")
                for value in seq:
                    self.tick()
                    env[n.target.id] = value
                    done, result = self.block(n.body, env)
                    if done:
                        return done, result
            elif not isinstance(n, ast.Pass):
                raise Rejected("unsupported statement")
        return False, None


def run_function(fn, args):
    env = {p.arg: bounded(v) for p, v in zip(fn.args.args, args)}
    return bounded(Interpreter().block(fn.body, env)[1])
