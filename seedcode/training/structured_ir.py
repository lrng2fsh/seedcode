"""Bounded expression IR and lexical copy slots. Compiler never sees instructions."""
from __future__ import annotations

import ast
import keyword
import re

OPS = {"add": "+", "sub": "-", "mul": "*", "mod": "%", "ge": ">=", "gt": ">",
       "le": "<=", "lt": "<", "eq": "==", "ne": "!="}
AST_OPS = {ast.Add:"add", ast.Sub:"sub", ast.Mult:"mul", ast.Mod:"mod",
           ast.GtE:"ge", ast.Gt:"gt", ast.LtE:"le", ast.Lt:"lt", ast.Eq:"eq", ast.NotEq:"ne"}
BUILTINS = {"sum", "len", "min", "max", "abs"}
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}\Z")
NUM = re.compile(r"(?<![\w])[-+]?\d+(?![\w])")
SIGNATURE = re.compile(r"# ([^\n]*)\ndef solve\(([^\n()]*)\):\n\Z")


class InvalidIR(ValueError):
    pass


def _name(value):
    if not NAME.fullmatch(value) or keyword.iskeyword(value) or value in BUILTINS:
        raise InvalidIR("invalid variable")
    return value


def parse_ir(source):
    if not isinstance(source, str) or not 1 <= len(source) <= 512:
        raise InvalidIR("IR size")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise InvalidIR("IR syntax") from exc
    if len(list(ast.walk(tree))) > 128:
        raise InvalidIR("IR node budget")
    return tree.body


def _int(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_int(node.operand)
    raise InvalidIR("expected integer literal")


def _call(node):
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.keywords:
        raise InvalidIR("expected named operation")
    return node.func.id, node.args


def _emit(node, *, loop=False, depth=0):
    if depth > 12:
        raise InvalidIR("IR depth")
    def emit(x):
        return _emit(x, loop=loop, depth=depth+1)
    if isinstance(node, (ast.Constant, ast.UnaryOp)):
        n = _int(node)
        if abs(n) > 100000:
            raise InvalidIR("literal outside domain")
        return str(n)
    if isinstance(node, ast.Name):
        if node.id == "item":
            if not loop:
                raise InvalidIR("item outside reduction")
            return "_sc_item"
        return _name(node.id)
    op, args = _call(node)
    if op in OPS and len(args) == 2:
        return f"({emit(args[0])} {OPS[op]} {emit(args[1])})"
    if op == "neg" and len(args) == 1:
        return f"(-{emit(args[0])})"
    if op == "choose" and len(args) == 3:
        return f"({emit(args[1])} if {emit(args[0])} else {emit(args[2])})"
    if op in BUILTINS and (len(args) == 1 or op in ("min","max") and len(args) == 2):
        return f"{op}({', '.join(emit(x) for x in args)})"
    raise InvalidIR(f"unsupported operation or arity: {op}")


def compile_ir(source):
    """Only predicted IR goes here. No prompt, task, expected answer or oracle."""
    node = parse_ir(source)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sumwhere":
        _, args = _call(node)
        if len(args) != 3:
            raise InvalidIR("sumwhere arity")
        seq, condition, contribution = _emit(args[0]), _emit(args[1],loop=True), _emit(args[2],loop=True)
        return (f"    _sc_total = 0\n    for _sc_item in {seq}:\n"
                f"        if {condition}:\n            _sc_total = _sc_total + {contribution}\n"
                "    return _sc_total\n")
    return f"    return {_emit(node)}\n"


def source_slots(prompt):
    """Lexical spans only; no operation, instruction semantics or answer extraction."""
    match = SIGNATURE.fullmatch(prompt)
    if not match:
        raise InvalidIR("unsupported prompt format")
    params = tuple(x.strip() for x in match[2].split(",") if x.strip())
    if not params or len(params) > 8 or len(set(params)) != len(params):
        raise InvalidIR("signature arity")
    for p in params:
        _name(p)
        if p == "item":
            raise InvalidIR("reserved binder")
    nums = tuple(int(x) for x in NUM.findall(match[1]))
    if len(nums) > 16 or any(abs(n) > 100000 for n in nums):
        raise InvalidIR("numeric slot budget")
    return params, nums


class _Resolve(ast.NodeTransformer):
    def __init__(self, params, nums):
        self.params, self.nums = params, nums
    def visit_Call(self, node):
        op, args = _call(node)
        if op in ("arg","num"):
            slots = self.params if op == "arg" else self.nums
            if len(args) != 1:
                raise InvalidIR("copy arity")
            i = _int(args[0])
            if not 0 <= i < len(slots):
                raise InvalidIR("copy index out of bounds")
            return ast.Name(id=slots[i],ctx=ast.Load()) if op == "arg" else ast.Constant(value=slots[i])
        return self.generic_visit(node)


def resolve_copy(source, params, nums):
    """Resolve only model-selected indices; compiler gets resolved IR, never slots."""
    return ast.unparse(_Resolve(params, nums).visit(parse_ir(source)))


def _reference_expr(node, binder=None):
    """Training reference conversion, not used on inference prompts."""
    e = lambda x: _reference_expr(x, binder)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return str(node.value)
    if isinstance(node, ast.Name):
        return "item" if node.id == binder else _name(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if isinstance(node.operand, ast.Constant):
            return str(-_int(node.operand))
        return f"neg({e(node.operand)})"
    if isinstance(node, ast.BinOp) and type(node.op) in AST_OPS:
        return f"{AST_OPS[type(node.op)]}({e(node.left)},{e(node.right)})"
    if isinstance(node, ast.Compare) and len(node.ops)==1 and type(node.ops[0]) in AST_OPS:
        return f"{AST_OPS[type(node.ops[0])]}({e(node.left)},{e(node.comparators[0])})"
    if isinstance(node, ast.IfExp):
        return f"choose({e(node.test)},{e(node.body)},{e(node.orelse)})"
    if isinstance(node, ast.Call):
        op,args = _call(node)
        if op in BUILTINS:
            return f"{op}({','.join(e(x) for x in args)})"
    raise InvalidIR("unsupported reference expression")


def reference_ir(prompt, body):
    """Convert only known, verified training/development reference solutions."""
    tree = ast.parse(prompt+body)
    statements = tree.body[0].body
    if len(statements)==1 and isinstance(statements[0],ast.Return):
        return _reference_expr(statements[0].value)
    # The only multi-statement reference shape supported is a filtered sum.
    try:
        init, loop, ret = statements
        acc = init.targets[0].id
        binder = loop.target.id
        cond, = loop.body
        update, = cond.body
        assert isinstance(init,ast.Assign) and len(init.targets)==1 and _int(init.value)==0
        assert isinstance(loop,ast.For) and not loop.orelse and isinstance(cond,ast.If) and not cond.orelse
        assert isinstance(update,ast.Assign) and len(update.targets)==1 and update.targets[0].id==acc
        assert isinstance(update.value,ast.BinOp) and isinstance(update.value.op,ast.Add) and update.value.left.id==acc
        assert isinstance(ret,ast.Return) and ret.value.id==acc and acc!=binder
        return f"sumwhere({_reference_expr(loop.iter)},{_reference_expr(cond.test,binder)},{_reference_expr(update.value.right,binder)})"
    except (AttributeError,ValueError,AssertionError,TypeError,IndexError) as exc:
        raise InvalidIR("unsupported reference body") from exc


class _CopyLabels(ast.NodeTransformer):
    def __init__(self, params, nums):
        self.params,self.nums=params,nums
    def visit_Call(self,node):
        # Never rewrite operation identifiers.
        node.args=[self.visit(x) for x in node.args]
        return node
    def visit_Name(self,node):
        if node.id in self.params:
            return ast.Call(func=ast.Name(id="arg",ctx=ast.Load()),
                            args=[ast.Constant(self.params.index(node.id))],keywords=[])
        return node
    def visit_Constant(self,node):
        if type(node.value) is int and node.value in self.nums:
            return ast.Call(func=ast.Name(id="num",ctx=ast.Load()),
                            args=[ast.Constant(self.nums.index(node.value))],keywords=[])
        return node
    def visit_UnaryOp(self,node):
        n=_int(node)
        if n in self.nums:
            return ast.Call(func=ast.Name(id="num",ctx=ast.Load()),
                            args=[ast.Constant(self.nums.index(n))],keywords=[])
        return node


def copy_label(source, params, nums):
    return ast.unparse(_CopyLabels(params,nums).visit(parse_ir(source)))
