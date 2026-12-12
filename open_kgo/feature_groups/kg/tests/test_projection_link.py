"""A ``Link`` keyed on a KG row-key projection: served as a core output part, or refused before any query runs.

mloda 0.22 does not resolve ``<base>~<part>`` on link key columns (mloda-ai/mloda#3382), so the KG reader is handed
a feature still named ``<base>~<part>``. KG readers never split names, so the run fails loudly. The test is a strict
expected failure that turns into a pass once core resolves the part.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mloda.provider import DataCreatorFeatureGroup, FeatureGroup, FeatureSet
from mloda.user import Credential, DataAccessCollection, Feature, Index, JoinSpec, Link, Options, mloda

from open_kgo.feature_groups.kg.base import PythonDictFramework
from open_kgo.feature_groups.kg.rdf.rdflib_sparql import RdfLibSparqlFeatureGroup

_TTL = Path(__file__).resolve().parent.parent / "rdf" / "tests" / "fixtures" / "sample.ttl"
_QUERY = "PREFIX foaf: <http://xmlns.com/foaf/0.1/> SELECT ?s ?o WHERE { ?s foaf:knows ?o }"
_KG = "rdflib_sparql__kg_link_test"


class _LinkTestPeople(DataCreatorFeatureGroup):
    """A tiny tabular side keyed on the same IRIs the KG returns as ``?s``."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"kg_link_test_person", "kg_link_test_age"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {
            "kg_link_test_person": ["http://example.org/alice", "http://example.org/bob"],
            "kg_link_test_age": [30, 40],
        }


class _LinkTestJoined(FeatureGroup):
    """Consumes a KG projection and a tabular column, joined by the link under test."""

    @classmethod
    def match_feature_group_criteria(
        cls, feature_name: Any, options: Options, data_access_collection: Any = None
    ) -> bool:
        return str(feature_name) == "kg_link_test_joined"

    def input_features(self, options: Options, feature_name: Any) -> set[Feature] | None:
        return {Feature(f"{_KG}~o", options=Options(context={"query_text": _QUERY})), Feature("kg_link_test_age")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"kg_link_test_joined": [f"{o}:{age}" for o, age in zip(data[f"{_KG}~o"], data["kg_link_test_age"])]}


@pytest.mark.xfail(
    strict=True, raises=ValueError, reason="mloda-ai/mloda#3382: link key columns are not resolved as output parts"
)
def test_a_link_keyed_on_a_projection_joins_on_that_part() -> None:
    link = Link.inner(
        JoinSpec(RdfLibSparqlFeatureGroup, Index((f"{_KG}~s",))),
        JoinSpec(_LinkTestPeople, Index(("kg_link_test_person",))),
    )
    dac = DataAccessCollection(credentials={"kg": Credential(rdflib_sparql={"locator": str(_TTL)})})
    partitions = mloda.run_all(
        ["kg_link_test_joined"], links={link}, compute_frameworks=[PythonDictFramework], data_access_collection=dac
    )
    joined = sorted(value for partition in partitions for value in partition["kg_link_test_joined"])
    assert joined == ["http://example.org/bob:30", "http://example.org/carol:40"]
