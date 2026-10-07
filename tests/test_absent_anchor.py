"""A fit's anchor is a seed: the evidence rebuilds without its bytes (tcat-store-dataerai#16).

A campaign pull used to arrive without a cross-study seed, and `rebuild_runs` fetched
the anchor only to discard it, so the reduction died on a KeyError for a file it never
reads. An absent DATA input must still fail: the residual cannot be rebuilt without it.
"""

from __future__ import annotations

import json

import pytest

from tcat_tool.sdk.store.local import LocalStore

from tcat_reduce import score

SPEC = "spec-co-ox-5step-tst-consistent-2026-10-04-71b5ab"
CONC = "conc-coox-pd025-2026-09-20-200c-2026-10-04-aaaaaa"
ANCHOR = "fit-campaign-2026-09-28-d7761b"
FIT = "fit-campaign-2026-10-04-c28ceb"


def _plant(store: LocalStore, artifact_id: str, name: str) -> None:
    with store.staging() as workdir:
        (workdir / "provenance.json").write_text(json.dumps({"artifact_id": artifact_id, "inputs": []}))
        (workdir / name).write_text("{}")
        store.put(workdir, artifact_id, durability="ephemeral")


@pytest.fixture
def stub_data(monkeypatch):
    """Data readers that record which directories were opened, so no real trace is needed."""
    opened = []
    monkeypatch.setattr(score._data, "read_dataset_document", lambda d: opened.append(d.name) or {})
    monkeypatch.setattr(score._data, "read_table", lambda d: {})
    monkeypatch.setattr(score._data, "run_from", lambda mech, doc, table, dt, sp: "run")
    return opened


def _record(*inputs):
    return {"artifact_id": FIT, "inputs": [SPEC, *inputs], "parameters": {}}


def test_an_anchor_absent_from_the_store_is_skipped_as_a_seed(tmp_path, stub_data):
    store = LocalStore(tmp_path)
    _plant(store, CONC, "dataset.json")
    runs, _ = score.rebuild_runs(store, _record(CONC, ANCHOR), mech=None)
    assert runs == ["run"] and stub_data == [CONC]


def test_an_anchor_present_in_the_store_is_still_skipped_by_its_contents(tmp_path, stub_data):
    store = LocalStore(tmp_path)
    _plant(store, CONC, "dataset.json")
    _plant(store, ANCHOR, "report.json")
    runs, _ = score.rebuild_runs(store, _record(CONC, ANCHOR), mech=None)
    assert runs == ["run"] and stub_data == [CONC]


def test_an_absent_data_input_still_fails(tmp_path, stub_data):
    """Only the fit's own kind is recognisable as a seed without its bytes."""
    store = LocalStore(tmp_path)
    with pytest.raises(KeyError, match=CONC):
        score.rebuild_runs(store, _record(CONC, ANCHOR), mech=None)
