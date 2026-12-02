"""Direct unit tests for the feature-name wrap in ``KgConnectorReaderBase.load``.

``load`` wraps native KG rows into the columnar single-column frame
``{feature_name: [row, ...]}`` that the stock ``PythonDictFramework``
(mloda >= 0.9.0) accepts as-is. These tests pin down that wrap independently
of any concrete connector; they were migrated from the retired
``KgPythonDictFramework`` adapter, which used to perform the wrap in
``transform``.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest

from mloda.provider import FeatureSet
from mloda.user import Feature, Options

from open_kgo.feature_groups.kg.base import KgConnectorReaderBase


class _WrapFakeReader(KgConnectorReaderBase):
    """Minimal concrete reader whose ``load_data`` serves the rows passed as ``data_access``."""

    CONNECTOR_ID: ClassVar[str] = "fake_connector_for_load_wrap_tests"
    REQUIRED_KEYS: ClassVar[tuple[tuple[str, ...], ...]] = ()

    @classmethod
    def load_data(cls, data_access: Any, features: FeatureSet) -> Any:
        return data_access


def _feature_set(*features: Feature) -> FeatureSet:
    fs = FeatureSet()
    for feature in features:
        fs.add(feature)
    return fs


def _single_feature_set(name: str) -> FeatureSet:
    return _feature_set(Feature(name))


def test_load_wraps_native_rows_under_feature_name() -> None:
    """Native rows become one column keyed by the feature, each cell a full row."""
    native_rows = [{"s": "x", "p": "y", "o": "z"}, {"s": "a", "p": "b", "o": "c"}]
    result = _WrapFakeReader.load(native_rows, _single_feature_set("my_feature"))
    assert result == {"my_feature": [{"s": "x", "p": "y", "o": "z"}, {"s": "a", "p": "b", "o": "c"}]}


def test_load_wrap_is_unconditional_even_when_feature_name_collides() -> None:
    """Wrap always applies, even when the feature name already appears as a row key."""
    rows = [{"my_feature": "shadowed", "other": 1}]
    result = _WrapFakeReader.load(rows, _single_feature_set("my_feature"))
    assert result == {"my_feature": [{"my_feature": "shadowed", "other": 1}]}


def test_load_empty_result_yields_schema_bearing_zero_row_column() -> None:
    """Empty results return ``{feature_name: []}``, not the schema-less ``{}`` mloda rejects."""
    result = _WrapFakeReader.load([], _single_feature_set("my_feature"))
    assert result == {"my_feature": []}


def test_load_rejects_non_list_load_data_result() -> None:
    """A concrete drifting to a single dict return is a typed error at the base."""
    with pytest.raises(TypeError):
        _WrapFakeReader.load({"s": "x"}, _single_feature_set("my_feature"))


def test_load_rejects_non_dict_rows() -> None:
    """A concrete drifting to non-dict rows is a typed error at the base."""
    with pytest.raises(TypeError):
        _WrapFakeReader.load([("s", "x")], _single_feature_set("my_feature"))


def _with_parts(name: str, *parts: str, whole: bool = False, options: Options | None = None) -> Feature:
    """``name`` stamped the way core serves ``name~<part>`` requests: each part in ``requested_parts``."""
    feature = Feature(name, options=options)
    feature.requested_parts = frozenset(parts)
    feature.parts_only = not whole
    return feature


def test_load_projects_requested_parts_next_to_the_whole_rows() -> None:
    """Each requested part yields ``name~key`` (None where a row lacks the key) next to the whole-row column."""
    rows = [{"s": "a", "n": 1}, {"s": "b"}]
    fs = _feature_set(_with_parts("my_feature", "s", "n", whole=True))
    assert _WrapFakeReader.load(rows, fs) == {"my_feature": rows, "my_feature~n": [1, None], "my_feature~s": ["a", "b"]}


def test_load_of_parts_only_leaves_out_the_whole_rows() -> None:
    rows = [{"s": "a", "n": 1}, {"s": "b"}]
    fs = _feature_set(_with_parts("my_feature", "s", "n"))
    assert _WrapFakeReader.load(rows, fs) == {"my_feature~n": [1, None], "my_feature~s": ["a", "b"]}
    assert _WrapFakeReader.load([], _feature_set(_with_parts("my_feature", "s"))) == {"my_feature~s": []}


def test_load_unions_the_parts_of_child_options_twins() -> None:
    """A part a chained consumer reads can arrive as a ``child_options`` twin of the base feature."""
    options = Options(context={"query_text": "q"})
    direct = _with_parts("my_feature", "s", options=options)
    chained = _with_parts("my_feature", "n", options=options)
    chained.child_options = Options(group={"consumer": "sum_aggr"})
    fs = _feature_set(direct, chained)
    assert len(fs.features) == 2
    rows = [{"s": "a", "n": 1}]
    assert _WrapFakeReader.load(rows, fs) == {"my_feature~n": [1], "my_feature~s": ["a"]}


def test_load_rejects_a_row_key_no_row_carries() -> None:
    with pytest.raises(ValueError, match="no row carries key 'typo' requested by 'my_feature~typo'"):
        _WrapFakeReader.load([{"s": "a"}], _feature_set(_with_parts("my_feature", "typo")))


@pytest.mark.parametrize(
    "other",
    [
        _with_parts("other_feature", "s"),
        _with_parts("my_feature", "n", options=Options(context={"query_text": "different"})),
        _with_parts("my_feature", "n", options=Options(group={"variant": "b"}, context={"query_text": "q"})),
    ],
    ids=["other_base", "other_context", "other_group"],
)
def test_load_rejects_features_that_would_share_one_query_wrongly(other: Feature) -> None:
    """Only twins of one feature with equal options share a load."""
    first = _with_parts("my_feature", "s", options=Options(context={"query_text": "q"}))
    with pytest.raises(ValueError, match="exactly one feature per call") as raised:
        _WrapFakeReader.load([{"s": "a", "n": 1}], _feature_set(first, other))
    # The message names the requested columns, so two parts of one name tell apart.
    columns = sorted(["my_feature~s", f"{other.name}~{next(iter(other.requested_parts))}"])
    assert f"got 2 features asking for {columns}" in str(raised.value)


@pytest.mark.parametrize("name", ["my_feature~s", "my_feature~", "my_feature~ s"])
def test_load_refuses_a_name_holding_the_part_separator(name: str) -> None:
    """The reader never splits names: a ``~`` name without core's parts fails before ``load_data`` runs."""
    with pytest.raises(ValueError, match="KG readers never split feature names"):
        _WrapFakeReader.load([{"s": "a"}], _single_feature_set(name))
