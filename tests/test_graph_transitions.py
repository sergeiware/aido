"""Every router in every aido graph returns only destinations its compiled graph declares.

LangGraph 1.2.24 compiles and runs a graph whose ``Command(goto=...)`` names a node it
never declared: it logs "ignoring it" and the run ends as if it had finished. So the
declared transitions are read off each compiled graph (a node's ``Command[Literal[...]]``
ends, a conditional edge's path map) and checked against the destinations its router
code can actually return, read statically from the router's source.

A conditional edge may return a value computed from state only when its router declares
a ``Literal[...]`` return annotation, because a path-mapped edge raises on an unknown
key at run time. A ``Command`` goto must always resolve statically: nothing checks it at
run time.
"""

from __future__ import annotations

import ast
import functools
import inspect
import re
import types
import typing
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langgraph.checkpoint.memory import MemorySaver

import aido

END_NAME = "__end__"
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _implement_graph():
    from aido.graphs import build_implement_graph

    return build_implement_graph(invoke=lambda *_args, **_kwargs: None)


def _loop_graph():
    from aido.loop_graph import build_loop_graph

    return build_loop_graph(lambda _state: {}, checkpointer=MemorySaver())


def _quick_graph():
    from aido.research.graphs.quick_graph import build_quick_graph

    return build_quick_graph(mcp_caller=MagicMock(return_value="response"))


def _lazy(module: str, name: str, **kwargs: object) -> Callable[[], object]:
    def build() -> object:
        return getattr(__import__(module, fromlist=[name]), name)(**kwargs)

    build.__module__ = module
    return build


_implement_graph.__module__ = "aido.graphs"
_loop_graph.__module__ = "aido.loop_graph"
_quick_graph.__module__ = "aido.research.graphs.quick_graph"

GRAPH_BUILDERS: dict[str, Callable[[], object]] = {
    "review": _lazy("aido.graphs", "build_review_graph"),
    "build": _lazy("aido.graphs", "build_build_graph"),
    "test": _lazy("aido.graphs", "build_test_graph"),
    "implement": _implement_graph,
    "fix": _lazy("aido.graphs", "build_fix_graph"),
    "go_stub_nodes": _lazy("aido.go_graph", "build_go_graph", use_stubs=True),
    "go": _lazy("aido.go_graph", "build_go_graph", use_stubs=False),
    "research": _lazy("aido.graphs_research", "build_research_graph"),
    "citation": _lazy("aido.graphs_citation", "build_citation_validation_graph"),
    "guided_research": _lazy("aido.graphs_guided_research", "build_guided_research_graph"),
    "prompt_draft": _lazy("aido.graphs_prompt_draft", "build_prompt_draft_graph"),
    "loop": _loop_graph,
    "video": _lazy("aido.video.graph", "build_video_graph"),
    "quick": _quick_graph,
}


class Unresolvable(Exception):
    """A router expression whose destinations cannot be read from source."""


@functools.cache
def _module_tree(path: str) -> ast.Module:
    return ast.parse(Path(path).read_text(encoding="utf-8"))


def _function_node(fn: types.FunctionType) -> ast.AST:
    tree = _module_tree(inspect.getsourcefile(fn) or "")
    first = fn.__code__.co_firstlineno
    code_name = fn.__code__.co_name
    if code_name == "<lambda>":
        found = [n for n in ast.walk(tree) if isinstance(n, ast.Lambda) and n.lineno == first]
    else:
        found = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
            and n.name == code_name
            and min([n.lineno, *(d.lineno for d in n.decorator_list)]) == first
        ]
    if len(found) != 1:
        raise Unresolvable(f"{fn.__qualname__}: {len(found)} source matches at line {first}")
    return found[0]


def _own_nodes(root: ast.AST) -> Iterator[ast.AST]:
    """Walk a function body without descending into nested scopes."""
    stack = list(ast.iter_child_nodes(root))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPES):
            stack.extend(ast.iter_child_nodes(node))


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _lookup(fn: types.FunctionType, name: str) -> object:
    closure = inspect.getclosurevars(fn)
    for scope in (closure.nonlocals, closure.globals, fn.__globals__):
        if name in scope:
            return scope[name]
    raise Unresolvable(f"{fn.__qualname__}: name {name!r} not found")


def _resolve(expr: ast.expr, fn: types.FunctionType, root: ast.AST, seen: frozenset) -> set:
    """Return the ``(destination, via_send)`` pairs an expression can evaluate to."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return {(expr.value, False)}
    if isinstance(expr, ast.IfExp):
        return _resolve(expr.body, fn, root, seen) | _resolve(expr.orelse, fn, root, seen)
    if isinstance(expr, ast.List | ast.Tuple | ast.Set):
        return set().union(*(_resolve(e, fn, root, seen) for e in expr.elts))
    if isinstance(expr, ast.ListComp | ast.SetComp | ast.GeneratorExp):
        return _resolve(expr.elt, fn, root, seen)
    if isinstance(expr, ast.Name):
        return _resolve_name(expr.id, fn, root, seen)
    if isinstance(expr, ast.Call):
        name = _call_name(expr)
        if name == "Send" and expr.args:
            return {(dest, True) for dest, _ in _resolve(expr.args[0], fn, root, seen)}
        callee = _lookup(fn, name) if isinstance(expr.func, ast.Name) else None
        if isinstance(callee, types.FunctionType):
            return _returns(callee, seen)
    raise Unresolvable(f"{fn.__qualname__}: cannot resolve {ast.unparse(expr)!r}")


def _assigned_value(node: ast.AST, name: str) -> ast.expr | None:
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign):
        targets = [node.target]
    else:
        return None
    if any(isinstance(t, ast.Name) and t.id == name for t in targets):
        return node.value
    return None


def _resolve_name(name: str, fn: types.FunctionType, root: ast.AST, seen: frozenset) -> set:
    values: list[ast.expr] = []
    for node in _own_nodes(root):
        if (value := _assigned_value(node, name)) is not None:
            values.append(value)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "append"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == name
        ):
            values.extend(node.args)
    if values:
        found: set = set()
        for value in values:
            if isinstance(value, ast.List) and not value.elts:
                continue
            found |= _resolve(value, fn, root, seen)
        return found
    value = _lookup(fn, name)
    if isinstance(value, str):
        return {(value, False)}
    raise Unresolvable(f"{fn.__qualname__}: {name!r} is not a string destination")


def _literal_return(fn: types.FunctionType) -> set | None:
    hint = typing.get_type_hints(fn).get("return")
    if typing.get_origin(hint) is typing.Literal:
        return {(value, False) for value in typing.get_args(hint)}
    return None


def _returns(fn: types.FunctionType, seen: frozenset = frozenset()) -> set:
    """Every destination a path function can return."""
    if fn in seen:
        return set()
    seen = seen | {fn}
    root = _function_node(fn)
    exprs = (
        [root.body]
        if isinstance(root, ast.Lambda)
        else [n.value for n in _own_nodes(root) if isinstance(n, ast.Return) and n.value]
    )
    found: set = set()
    for expr in exprs:
        try:
            found |= _resolve(expr, fn, root, seen)
        except Unresolvable:
            declared = _literal_return(fn)
            if declared is None:
                raise
            found |= declared
    return found


def _implementations(fn: object, seen: set | None = None) -> Iterator[types.FunctionType]:
    """The node function plus every aido function it wraps, via __wrapped__ or closure."""
    seen = set() if seen is None else seen
    if isinstance(fn, functools.partial):
        fn = fn.func
    if not isinstance(fn, types.FunctionType) or fn in seen:
        return
    if not fn.__module__.startswith("aido"):
        return
    seen.add(fn)
    yield fn
    inner = [getattr(fn, "__wrapped__", None)]
    for cell in fn.__closure__ or ():
        try:
            inner.append(cell.cell_contents)
        except ValueError:
            continue
    for candidate in inner:
        yield from _implementations(candidate, seen)


def _command_gotos(node_fn: object) -> set:
    gotos: set = set()
    for fn in _implementations(node_fn):
        root = _function_node(fn)
        for node in _own_nodes(root):
            if isinstance(node, ast.Call) and _call_name(node) == "Command":
                for keyword in node.keywords:
                    if keyword.arg == "goto":
                        gotos |= {d for d, _ in _resolve(keyword.value, fn, root, frozenset())}
    return gotos


def _transition_problems(app: object) -> list[str]:
    builder = app.builder  # type: ignore[attr-defined]
    problems: list[str] = []
    for source, branches in builder.branches.items():
        for key, branch in branches.items():
            if branch.ends is None:
                problems.append(f"conditional edge {source} -> {key} has no path map")
                continue
            returned = _returns(branch.path.func)
            routes = {d for d, via_send in returned if not via_send}
            sends = {d for d, via_send in returned if via_send}
            undeclared = (routes - set(branch.ends)) | (sends - set(branch.ends.values()))
            unused = set(branch.ends) - routes - sends
            if undeclared:
                problems.append(f"{source} -> {key} returns undeclared {sorted(undeclared)}")
            if unused:
                problems.append(f"{source} -> {key} declares unreachable {sorted(unused)}")
    for name, spec in builder.nodes.items():
        gotos = _command_gotos(spec.runnable.func)
        declared = set(spec.ends or ())
        if gotos - declared:
            problems.append(f"node {name} routes to undeclared {sorted(gotos - declared)}")
        if declared - gotos:
            problems.append(f"node {name} declares unreachable {sorted(declared - gotos)}")
    return problems


@pytest.mark.parametrize("graph", sorted(GRAPH_BUILDERS))
def test_given_a_compiled_graph_when_its_routers_are_walked_then_every_return_is_declared(graph):
    app = GRAPH_BUILDERS[graph]()

    assert _transition_problems(app) == []


def test_given_the_aido_sources_when_scanned_then_every_stategraph_module_is_walked():
    src = Path(aido.__file__).parent
    building = {
        ".".join(("aido", *path.relative_to(src).with_suffix("").parts))
        for path in src.rglob("*.py")
        if re.search(r"\bStateGraph\(", path.read_text(encoding="utf-8"))
    }

    assert building <= {builder.__module__ for builder in GRAPH_BUILDERS.values()}
