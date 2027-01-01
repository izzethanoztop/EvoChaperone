"""Tests for the NIM client: caching, validation, retries and provenance."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from evochaperone.nim import client


@pytest.fixture()
def nim_env(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "NIM_CACHE", tmp_path / "cache")
    monkeypatch.setattr(client, "NIM_LOG", tmp_path / "nim_calls.jsonl")
    return tmp_path


def _write_response(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_request_key_is_order_insensitive():
    a = {"smiles": "CCO", "num_molecules": 3}
    b = {"num_molecules": 3, "smiles": "CCO"}
    assert client.request_key("genmol", a) == client.request_key("genmol", b)
    assert client.request_key("genmol", a) != client.request_key("molmim", a)


def test_cache_roundtrip(nim_env, monkeypatch):
    calls = []

    def fake_run(tool, req, out, timeout_s, poll_s):
        calls.append(tool)
        _write_response(out, {"status": "success",
                              "molecules": [{"smiles": "CCO", "score": 0.5}]})
        return 0, "ok"

    monkeypatch.setattr(client, "_run_cli", fake_run)
    body = {"smiles": "CCO", "num_molecules": 1}
    first = client.call("genmol", body, allow_hosted=True)
    second = client.call("genmol", body)
    assert not first.cache_hit and second.cache_hit
    assert len(calls) == 1
    assert second.response["molecules"][0]["smiles"] == "CCO"
    log = (nim_env / "nim_calls.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log) == 2
    assert json.loads(log[0])["status"] == "ok"


def test_invalid_smiles_dropped(nim_env, monkeypatch):
    def fake_run(tool, req, out, timeout_s, poll_s):
        _write_response(out, {"status": "success", "molecules": [
            {"smiles": "CCO", "score": 0.7},
            {"smiles": "not_a_smiles!!", "score": 0.9},
        ]})
        return 0, "ok"

    monkeypatch.setattr(client, "_run_cli", fake_run)
    res = client.call("genmol", {"smiles": "CCO"}, allow_hosted=True)
    assert len(res.response["molecules"]) == 1
    assert res.warnings and "invalid SMILES" in res.warnings[0]


def test_all_invalid_smiles_raises(nim_env, monkeypatch):
    def fake_run(tool, req, out, timeout_s, poll_s):
        _write_response(out, {"status": "success",
                              "molecules": [{"smiles": "###", "score": 0.9}]})
        return 0, "ok"

    monkeypatch.setattr(client, "_run_cli", fake_run)
    with pytest.raises(client.NimError):
        client.call("genmol", {"smiles": "CCO"}, allow_hosted=True)


def test_transient_retry(nim_env, monkeypatch):
    state = {"n": 0}

    def fake_run(tool, req, out, timeout_s, poll_s):
        state["n"] += 1
        if state["n"] == 1:
            return 1, "Hata: HTTP 503 service unavailable"
        _write_response(out, {"status": "success",
                              "molecules": [{"smiles": "CCO", "score": 0.5}]})
        return 0, "ok"

    monkeypatch.setattr(client, "_run_cli", fake_run)
    res = client.call("genmol", {"smiles": "CCO"}, backoff_s=0.0, allow_hosted=True)
    assert res.attempts == 2 and state["n"] == 2


def test_schema_error_fails_fast(nim_env, monkeypatch):
    state = {"n": 0}

    def fake_run(tool, req, out, timeout_s, poll_s):
        state["n"] += 1
        return 1, "Hata: HTTP 422 body -> output_format: Input should be 'mmcif'"

    monkeypatch.setattr(client, "_run_cli", fake_run)
    with pytest.raises(client.NimError):
        client.call("boltz2", {"polymers": []}, backoff_s=0.0, allow_hosted=True)
    assert state["n"] == 1


def test_proteinmpnn_validation(nim_env, monkeypatch):
    def fake_run(tool, req, out, timeout_s, poll_s):
        _write_response(out, {"mfasta": ">input\nAGS", "scores": [1.5]})
        return 0, "ok"

    monkeypatch.setattr(client, "_run_cli", fake_run)
    res = client.call("proteinmpnn", {"input_pdb": "x"}, allow_hosted=True)
    assert res.response["mfasta"].startswith(">input")


def _mini_cif() -> str:
    return (
        "data_s\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
        "_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 C CA . ALA A 1 1 ? 0.0 0.0 0.0 1.0 20.0 1 A 1\n"
    )


def test_boltz2_nested_affinities_with_null_embedding(nim_env, monkeypatch):
    def fake_run(tool, req, out, timeout_s, poll_s):
        _write_response(out, {
            "structures": [{"structure": _mini_cif()}],
            "complex_plddt_scores": [0.9],
            "iptm_scores": [0.85],
            "affinities": {
                "B": {
                    "affinity_pred_value": [-0.43],
                    "affinity_probability_binary": [0.80],
                    "affinity_pic50": [8.77],
                    "affinity_embedding": None,
                }
            },
        })
        return 0, "ok"

    monkeypatch.setattr(client, "_run_cli", fake_run)
    res = client.call("boltz2", {"polymers": [{"id": "A", "sequence": "A"}]}, allow_hosted=True)
    assert res.response["affinities"]["B"]["affinity_pic50"] == [8.77]


def test_boltz2_rejects_nan_affinity(nim_env, monkeypatch):
    def fake_run(tool, req, out, timeout_s, poll_s):
        _write_response(out, {
            "structures": [{"structure": _mini_cif()}],
            "affinities": {"B": {"affinity_pred_value": [float("nan")]}},
        })
        return 0, "ok"

    monkeypatch.setattr(client, "_run_cli", fake_run)
    with pytest.raises(client.NimError):
        client.call("boltz2", {"polymers": [{"id": "A", "sequence": "A"}], "n": 2}, retries=1, allow_hosted=True)


@pytest.mark.live_nim
@pytest.mark.skipif(not __import__("os").environ.get("EVOCHAPERONE_NIM_LIVE"),
                    reason="live NIM test disabled; set EVOCHAPERONE_NIM_LIVE=1")
def test_live_genmol_smoke():
    res = client.call("genmol", {"smiles": "CCO", "num_molecules": 2,
                                 "temperature": 1.0, "noise": 0.5, "scoring": "QED"},
                      allow_hosted=True)
    assert res.response["molecules"]
