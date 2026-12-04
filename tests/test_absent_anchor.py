"""A fit's anchor is a seed: the evidence rebuilds without its bytes.

A campaign pull used to arrive without a cross-study seed, and `rebuild_runs` fetched
the anchor only to discard it, so the reduction died on a KeyError for a file it never
reads. An absent DATA input must still fail: the residual cannot be rebuilt without it.
"""

from __future__ import annotations

import json

import pytest

from tcat_tool.sdk.store.local import LocalStore

from tcat_reduce import score

#: Clearly synthetic ids, of the shapes the store mints.
SPEC = "spec-example-mechanism-2026-01-01-aaaaaa"
CONC = "conc-example-run-2026-01-01-bbbbbb"
ANCHOR = "fit-example-2026-01-01-cccccc"
FIT = "fit-example-2026-01-02-dddddd"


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


def test_an_absent_data_input_still_fails_and_names_the_input(tmp_path, stub_data):
    """Only a seed-minting tool's kind is recognisable as a seed without its bytes;
    absent data is refused by the shared classifier with a message naming it."""
    store = LocalStore(tmp_path)
    with pytest.raises(score.EvidenceMismatch, match=f"{CONC}.*data, not a seed"):
        score.rebuild_runs(store, _record(CONC, ANCHOR), mech=None)


PARENT = "red-example-rung-2026-01-01-eeeeee"


def test_a_fit_seeded_from_a_parent_seed_is_rebuilt_without_reading_the_seed_as_data(
        tmp_path, monkeypatch):
    """A refit seeded by a reduction rung's parent seed (`reduce-report.json`, no
    `dataset.json`) used to fall through to `read_dataset_document` on the seed's
    directory: a FileNotFoundError traceback instead of the rebuilt runs."""
    opened = []

    def read_document(directory):
        opened.append(directory.name)
        return json.loads((directory / "dataset.json").read_text())

    monkeypatch.setattr(score._data, "read_dataset_document", read_document)
    monkeypatch.setattr(score._data, "read_table", lambda d: {})
    monkeypatch.setattr(score._data, "run_from", lambda mech, doc, table, dt, sp: "run")
    store = LocalStore(tmp_path)
    _plant(store, CONC, "dataset.json")
    _plant(store, PARENT, "reduce-report.json")
    runs, _ = score.rebuild_runs(store, _record(PARENT, CONC), mech=None)
    assert runs == ["run"] and opened == [CONC]
