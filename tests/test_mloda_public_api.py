"""open-kgo imports mloda only through its public modules, never ``mloda.core``, whose names can change in any release."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _core_imports(path: Path) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        found += [name for name in names if name == "mloda.core" or name.startswith("mloda.core.")]
    return found


def test_no_module_imports_mloda_core() -> None:
    modules = sorted(
        [*(REPO_ROOT / "open_kgo").rglob("*.py"), *(REPO_ROOT / "tests").rglob("*.py"), REPO_ROOT / "conftest.py"]
    )
    assert REPO_ROOT / "open_kgo" / "feature_groups" / "kg" / "reader_base.py" in modules, "the scan found no modules"
    offenders = {
        path.relative_to(REPO_ROOT).as_posix(): imports for path in modules if (imports := _core_imports(path))
    }
    assert offenders == {}
