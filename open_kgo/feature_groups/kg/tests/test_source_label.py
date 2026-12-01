"""``_source_label``: core's public ``source_identity`` recipe, run on scheme-less sources as written.

``source_identity`` scrubs only ``scheme://`` text and makes anything else an absolute path, so a plain locator
would keep its query or ``;key=value`` segment. The KG label runs the same recipe on it and keeps it relative.
"""

from __future__ import annotations

import pytest

from mloda.provider import source_identity

from open_kgo.feature_groups.kg.reader_base import _source_label

_SECRET = "s3cr3t-must-not-leak"


@pytest.mark.parametrize(
    ("source", "label"),
    [
        ("graph.ttl", "graph.ttl"),
        ("data/graph.ttl", "data/graph.ttl"),
        ("/srv/kg/graph.ttl", "/srv/kg/graph.ttl"),
        ("host:7687", "host:7687"),
        ("graph.ttl#section", "graph.ttl"),
        (f"graph.ttl?token={_SECRET}", "graph.ttl"),
        (f"host:7687/db;password={_SECRET}", "host:7687/db;***"),
        (f"/data/token={_SECRET}/graph.ttl", "/data/token=***/graph.ttl"),
        (f"/data/part;key={_SECRET}/graph.ttl", "/data/part;***/graph.ttl"),
    ],
)
def test_a_plain_source_keeps_its_text_and_loses_its_secrets(source: str, label: str) -> None:
    assert _source_label(source) == label


def test_an_at_sign_in_the_first_segment_is_not_read_as_userinfo() -> None:
    source = "graph" + "@" + "v2.ttl"
    assert _source_label(source) == source


@pytest.mark.parametrize(
    "source",
    [
        f"file://user:{_SECRET}@host/graph.ttl?token={_SECRET}#{_SECRET}",
        f"https://host/graph;token={_SECRET}/data.ttl",
        "bolt://neo4j:7687",
    ],
)
def test_a_uri_source_is_core_source_identity(source: str) -> None:
    assert _source_label(source) == source_identity(source)
    assert _SECRET not in _source_label(source)
