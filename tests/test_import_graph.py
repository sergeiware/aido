"""Structural enforcement for the dispatcher-owned transport boundary."""

import ast
from pathlib import Path

_SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "aido"
_DISPATCH_INTERNALS = frozenset({"_TurnAdapter", "_TURN_MINT"})
_AUTH_INTERNALS = frozenset({"_GRANT_MINT"})
_METERED_TRANSPORTS = frozenset({"_APIBackend", "_VertexBackend"})
_METERED_TRANSPORT_IMPORTERS = frozenset(
    {"build_dispatcher", "make_foundry_backend", "make_vertex_backend"}
)


def _unauthorized_internal_imports(source_root: Path) -> list[str]:
    violations: list[str] = []

    class InternalImportVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.function_names: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.function_names.append(node.name)
            self.generic_visit(node)
            self.function_names.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_ImportFrom(self, statement: ast.ImportFrom) -> None:
            names = {alias.name for alias in statement.names}
            if statement.module == "aido.dispatch" and names & _DISPATCH_INTERNALS:
                violations.append(
                    f"{source}:{statement.lineno}:{sorted(names & _DISPATCH_INTERNALS)}"
                )
            if statement.module == "aido.auth" and names & _AUTH_INTERNALS:
                violations.append(f"{source}:{statement.lineno}:{sorted(names & _AUTH_INTERNALS)}")
            if (
                statement.module == "aido.research.backends"
                and names & _METERED_TRANSPORTS
                and self.function_names != ["build_dispatcher"]
                and (
                    not self.function_names
                    or self.function_names[-1] not in _METERED_TRANSPORT_IMPORTERS
                )
            ):
                violations.append(
                    f"{source}:{statement.lineno}:{sorted(names & _METERED_TRANSPORTS)}"
                )

    for source in source_root.rglob("*.py"):
        module = source.relative_to(source_root).with_suffix("")
        if module == Path("dispatch"):
            continue
        tree = ast.parse(source.read_text(), filename=str(source))
        InternalImportVisitor().visit(tree)
    return violations


def test_production_modules_do_not_import_dispatch_mint_or_adapter_internals() -> None:
    violations = _unauthorized_internal_imports(_SOURCE_ROOT)
    assert not violations, "Unauthorized dispatcher-internal imports:\n" + "\n".join(violations)


def test_import_graph_rejects_metered_transport_import_outside_composition_root(
    tmp_path: Path,
) -> None:
    rogue = tmp_path / "rogue.py"
    rogue.write_text("from aido.research.backends import _APIBackend\n")

    violations = _unauthorized_internal_imports(tmp_path)

    assert violations == [f"{rogue}:1:['_APIBackend']"]
