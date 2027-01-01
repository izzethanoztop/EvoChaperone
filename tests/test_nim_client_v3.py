"""Unit tests for EvoChaperone v3 NVIDIA NIM client catalog, consent gating, and validators."""
from __future__ import annotations

import base64
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from evochaperone.nim import client


@pytest.fixture()
def v3_nim_env(tmp_path, monkeypatch):
    monkeypatch.delenv("NIMCODE_ALLOW_HOSTED", raising=False)
    monkeypatch.setattr(client, "NIM_CACHE", tmp_path / "cache")
    monkeypatch.setattr(client, "NIM_LOG", tmp_path / "nim_calls.jsonl")
    return tmp_path


def test_supported_catalog_has_all_12_tools():
    expected = {
        "boltz2",
        "diffdock",
        "msa",
        "proteinmpnn",
        "molmim",
        "genmol",
        "evo2",
        "evo2forward",
        "openfold2",
        "openfold3",
        "rfdiffusion",
        "rfd4",
    }
    assert expected.issubset(client.SUPPORTED)
    for t in expected:
        assert t in client.VALIDATORS


def test_allow_hosted_default_false_blocks_uncached_calls(v3_nim_env, monkeypatch):
    called = {"n": 0}

    def fake_run(*args, **kwargs):
        called["n"] += 1
        return 0, "ok"

    monkeypatch.setattr(client, "_run_cli", fake_run)
    with pytest.raises(client.NimError, match="allow_hosted=True"):
        client.call("genmol", {"smiles": "CCO", "num_molecules": 1})
    assert called["n"] == 0


def test_env_allow_hosted_and_cli_flag_forwarding(v3_nim_env, monkeypatch):
    seen_cmds = []
    fake_js = v3_nim_env / "nimcode.js"
    fake_js.write_text("// stub", encoding="utf-8")
    monkeypatch.setattr(client, "NIMCODE_JS", fake_js)

    def fake_sp(cmd, capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace"):
        seen_cmds.append(cmd)
        out_idx = cmd.index("--out") + 1
        Path(cmd[out_idx]).write_text(
            json.dumps({"status": "success", "molecules": [{"smiles": "CCO", "score": 0.8}]}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_sp)
    monkeypatch.setenv("NIMCODE_ALLOW_HOSTED", "1")
    res = client.call("genmol", {"smiles": "CCO", "num_molecules": 1})
    assert not res.cache_hit
    assert "--allow-hosted" in seen_cmds[0]


def test_diffdock_openfold_rfd_and_evo2forward_validators(v3_nim_env, monkeypatch):
    pdb_txt = (
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 90.00           N\n"
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 90.00           C\n"
        "END\n"
    )
    sdf_txt = (
        "\n     RDKit          3D\n\n"
        "  1  0  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "M  END\n"
    )
    buf = io.BytesIO()
    np.savez(buf, output_layer=np.zeros((2, 4), dtype=np.float32))
    b64_npz = base64.b64encode(buf.getvalue()).decode("ascii")

    payloads = {
        "diffdock": {"ligand_positions": [sdf_txt], "position_confidence": [-0.42]},
        "openfold2": {"structures_with_scores": [{"structure": pdb_txt, "plddt": 0.91}]},
        "openfold3": {"structures": [{"structure": pdb_txt}]},
        "rfdiffusion": {"output_pdb": pdb_txt},
        "rfd4": {"designs": [{"design_id": "d0", "sequence": "A", "structure": {"content": pdb_txt}}]},
        "evo2forward": {"data": b64_npz},
    }

    def fake_run(tool, req, out, timeout_s, poll_s, *, allow_hosted=False):
        assert allow_hosted is True
        Path(out).write_text(json.dumps(payloads[tool]), encoding="utf-8")
        return 0, "ok"

    monkeypatch.setattr(client, "_run_cli", fake_run)
    for tool in payloads:
        res = client.call(tool, {"probe": tool}, allow_hosted=True)
        assert not res.cache_hit and res.response_sha256

    # Reject non-finite DiffDock confidence
    def bad_dd(tool, req, out, timeout_s, poll_s, *, allow_hosted=False):
        Path(out).write_text(json.dumps({"ligand_positions": [sdf_txt], "position_confidence": [float("nan")]}), encoding="utf-8")
        return 0, "ok"

    monkeypatch.setattr(client, "_run_cli", bad_dd)
    with pytest.raises(client.NimError, match="non-finite"):
        client.call("diffdock", {"probe": "bad"}, retries=1, allow_hosted=True)


def test_cli_nim_cofold_requires_allow_hosted(v3_nim_env, monkeypatch, capsys):
    from evochaperone.cli import main as cli_main

    monkeypatch.setattr(client, "_run_cli", lambda *a, **k: (0, "ok"))
    with pytest.raises(client.NimError):
        cli_main(["nim-cofold", "--sequence", "MKTAYIAK", "--no-msa"])


def test_cli_nim_cofold_with_mock_msa_and_boltz2(v3_nim_env, monkeypatch, capsys):
    from evochaperone.cli import main as cli_main

    cif_txt = (
        "data_s\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
        "_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 C CA . ALA A 1 1 ? 0.0 0.0 0.0 1.0 20.0 1 A 1\n"
    )

    def fake_run(tool, req, out, timeout_s, poll_s, *, allow_hosted=False):
        assert allow_hosted is True
        if tool == "msa":
            Path(out).write_text(json.dumps({"alignments": {"uniref90": {"a3m": {"alignment": ">query\nMKTAYIAK"}}}}))
        else:
            Path(out).write_text(json.dumps({
                "structures": [{"structure": cif_txt}],
                "iptm_scores": [0.88],
                "ptm_scores": [0.91],
                "complex_plddt_scores": [0.93],
            }))
        return 0, "ok"

    monkeypatch.setattr(client, "_run_cli", fake_run)
    rc = cli_main([
        "nim-cofold",
        "--sequence", "MKTAYIAK",
        "--smiles", "CCO",
        "--allow-hosted",
        "--out", str(v3_nim_env / "cofold_out"),
        "--format", "json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["used_msa_nim"] is True
    assert payload["iptm_scores"] == [0.88]
    assert Path(payload["cif_path"]).exists()

