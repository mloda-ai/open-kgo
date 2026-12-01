"""A base install (``pip install open-kgo``, mloda only) imports every module that needs no extra.

``assert_imports_with_base_deps`` imports each ``open_kgo`` module in a fresh interpreter that refuses any
non-stdlib name outside the base dependency closure, so an optional dependency imported at module level in a
base module fails here even though the test env installs every extra. Modules that need an extra are listed in
``EXTRA_GATED`` by exact name (not by family package), so the base modules of those families stay checked.
"""

from __future__ import annotations

import re
from importlib.util import find_spec

import pytest

from mloda.testing.import_isolation import assert_imports_with_base_deps, base_import_names

_KG = "open_kgo.feature_groups.kg"

# Each entry imports its extra's backend at module level; the extra is named per group.
EXTRA_GATED: frozenset[str] = frozenset(
    {
        # kg-memory: networkx
        f"{_KG}.agent_memory.graph_walk_memory",
        f"{_KG}.agent_memory.manifest",
        f"{_KG}.agent_memory.networkx_memory",
        f"{_KG}.agent_memory.shared",
        # kg-embedded: networkx, igraph
        f"{_KG}.embedded.igraph_embedded",
        f"{_KG}.embedded.manifest",
        f"{_KG}.embedded.networkx_embedded",
        # kg-network-pg: kuzu, networkx, grand-cypher
        f"{_KG}.network_pg.grand_cypher",
        f"{_KG}.network_pg.kuzu_cypher",
        f"{_KG}.network_pg.manifest",
        # kg-rdf: rdflib, pyoxigraph
        f"{_KG}.rdf.manifest",
        f"{_KG}.rdf.oxigraph_sparql",
        f"{_KG}.rdf.rdflib_sparql",
    }
)

_FAILED_MODULE = re.compile(r"^(open_kgo(?:\.\w+)*):$", re.MULTILINE)


def test_base_install_imports_every_module_outside_the_extras() -> None:
    assert_imports_with_base_deps("open_kgo", base_import_names("open-kgo"), exclude=EXTRA_GATED)


def test_every_extra_gated_module_exists() -> None:
    missing = sorted(name for name in EXTRA_GATED if find_spec(name) is None)
    assert not missing, f"EXTRA_GATED names modules that no longer exist: {missing}"


def test_extra_gated_lists_exactly_the_modules_a_base_install_cannot_import() -> None:
    """Without ``exclude`` the check fails on precisely ``EXTRA_GATED``: none missing, none stale."""
    with pytest.raises(AssertionError) as raised:
        assert_imports_with_base_deps("open_kgo", base_import_names("open-kgo"))
    failed = set(_FAILED_MODULE.findall(str(raised.value)))
    assert failed == EXTRA_GATED, (
        f"base install also fails on {sorted(failed - EXTRA_GATED)}; "
        f"EXTRA_GATED lists modules that import fine: {sorted(EXTRA_GATED - failed)}"
    )
