"""Self-contained interactive HTML report generation for EvoChaperone."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _escape(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def render_mol_svg(smiles: str, *, width: int = 340, height: int = 220) -> str:
    """Render an inline 2D SVG depiction of ``smiles`` via RDKit when installed."""
    try:
        from rdkit import Chem
        from rdkit.Chem.Draw import rdMolDraw2D

        mol = Chem.MolFromSmiles(str(smiles).strip())
        if mol is None:
            return ""
        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        opts = drawer.drawOptions()
        opts.clearBackground = False
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        if "<?xml" in svg:
            svg = svg.split("?>", 1)[1].strip()
        return svg
    except Exception:
        return ""


def _render_py3dmol_embed(
    struct_text: str | None,
    struct_fmt: str,
    pockets: list[dict[str, Any]],
    focus_pos: int | None = None,
) -> str:
    if not struct_text:
        return "<div class='note'>No 3D coordinates supplied for embedded WebGL viewer.</div>"
    try:
        import py3Dmol

        view = py3Dmol.view(width="100%", height=460)
        view.addModel(struct_text, struct_fmt)
        view.setStyle({"cartoon": {"colorscheme": "chain", "opacity": 0.90}})
        view.addStyle(
            {"hetflag": True, "not": {"resn": ["HOH", "WAT"]}},
            {"stick": {"colorscheme": "greenCarbon", "radius": 0.24}},
        )
        if focus_pos is not None:
            view.addStyle(
                {"resi": int(focus_pos)},
                {"stick": {"color": "#D55E00", "radius": 0.30}},
            )
        class_colors = {"I": "#0072B2", "II": "#D55E00", "III": "#009E73", "IV": "#CC79A7"}
        for p in pockets[:10]:
            if p.get("center_x") is None or p.get("center_y") is None or p.get("center_z") is None:
                continue
            col = class_colors.get(str(p.get("pocket_class", "I")), "#0072B2")
            view.addSphere({
                "center": {"x": float(p["center_x"]), "y": float(p["center_y"]), "z": float(p["center_z"])},
                "radius": 2.3,
                "color": col,
                "opacity": 0.68,
            })
        view.zoomTo()
        return view._make_html()
    except Exception:
        return (
            "<div class='note'><code>py3Dmol</code> is not installed in this environment; "
            "pocket coordinates remain listed in the table below.</div>"
        )


def _render_pocket_xy_svg(pockets: list[dict[str, Any]]) -> str:
    """Offline-safe SVG map of detected pocket centroids colored by Class I-IV."""
    pts = [
        p for p in pockets
        if p.get("center_x") is not None and p.get("center_y") is not None
    ]
    if not pts:
        return ""
    xs = [float(p["center_x"]) for p in pts]
    ys = [float(p["center_y"]) for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    dx = max(max_x - min_x, 1.0)
    dy = max(max_y - min_y, 1.0)
    cols = {"I": "#0072B2", "II": "#D55E00", "III": "#009E73", "IV": "#CC79A7"}
    circles = []
    for p in pts[:24]:
        cx = 28 + 264 * (float(p["center_x"]) - min_x) / dx
        cy = 188 - 156 * (float(p["center_y"]) - min_y) / dy
        pc = str(p.get("pocket_class", "I"))
        col = cols.get(pc, "#0072B2")
        vol = float(p.get("volume_A3") or 60.0)
        rad = max(5.0, min(14.0, (vol ** 0.33) * 1.4))
        circles.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{col}" fill-opacity="0.72" '
            f'stroke="#0f172a" stroke-width="1"><title>Class {pc} rank {p.get("rank")} '
            f'({p.get("source")})</title></circle>'
            f'<text x="{cx + rad + 3:.1f}" y="{cy + 3:.1f}" font-size="10" fill="#1e293b">{pc}{p.get("rank","")}</text>'
        )
    legend = (
        '<text x="16" y="18" font-size="11" font-weight="bold" fill="#0f172a">Pocket Centroid Projection (X-Y, Offline Map)</text>'
        '<text x="16" y="212" font-size="10" fill="#475569">Colors: Class I (blue), II (orange-red), III (teal), IV (purple)</text>'
    )
    return (
        '<svg viewBox="0 0 340 220" width="100%" style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px">'
        + legend
        + "".join(circles)
        + "</svg>"
    )


def _base_css() -> str:
    return """
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
    .wrap { max-width: 1180px; margin: 0 auto; padding: 24px; }
    .hero { background: linear-gradient(120deg, #0f172a, #1e3a8a); color: #fff; padding: 20px 24px; border-radius: 12px; margin-bottom: 18px; }
    .hero h1 { margin: 0 0 6px 0; font-size: 22px; }
    .hero p { margin: 0; font-size: 13px; color: #cbd5e1; }
    .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 18px; }
    .kpi { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px; }
    .kpi .lbl { font-size: 11px; color: #64748b; text-transform: uppercase; letter-spacing: .04em; }
    .kpi .val { font-size: 20px; font-weight: 700; margin-top: 4px; color: #0f172a; }
    .grid2 { display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; margin-bottom: 18px; }
    .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; margin-bottom: 16px; }
    .card h2 { margin: 0 0 10px 0; font-size: 15px; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid #e2e8f0; }
    th { background: #f1f5f9; font-weight: 600; color: #334155; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
    .b-I { background: #dbeafe; color: #1d4ed8; }
    .b-II { background: #ffedd5; color: #c2410c; }
    .b-III { background: #d1fae5; color: #047857; }
    .b-IV { background: #f3e8ff; color: #7e22ce; }
    .b-pass { background: #dcfce7; color: #166534; }
    .b-fail { background: #fee2e2; color: #991b1b; }
    .note { font-size: 12.5px; color: #475569; padding: 10px; background: #f1f5f9; border-radius: 8px; }
    @media (max-width: 900px) { .grid2 { grid-template-columns: 1fr; } }
    """


def build_structure_html_report(
    report: dict[str, Any],
    *,
    struct_path: Path | None = None,
    struct_text: str | None = None,
    struct_fmt: str | None = None,
    medchem_result: dict[str, Any] | None = None,
    out_path: str | Path | None = None,
) -> str:
    """Build a self-contained single-file HTML report with py3Dmol 3D, BSA, Class I-IV, Class III dV, and MedChem QC."""
    if struct_text is None and struct_path is not None and Path(struct_path).exists():
        sp = Path(struct_path)
        struct_text = sp.read_text(encoding="utf-8", errors="ignore")
        if struct_fmt is None:
            struct_fmt = "cif" if sp.suffix.lower() in (".cif", ".mmcif") else "pdb"
    fmt = struct_fmt or "pdb"

    pockets = report.get("pockets") or []
    interfaces = report.get("interfaces") or []
    ms = report.get("mutation_scan")
    cc = report.get("class_counts") or {}
    focus_pos = int(ms["pos"]) if isinstance(ms, dict) and ms.get("pos") is not None else None

    viewer_html = _render_py3dmol_embed(struct_text, fmt, pockets, focus_pos=focus_pos)
    xy_svg = _render_pocket_xy_svg(pockets)

    iface_rows = "".join(
        f"<tr><td>{_escape(x.get('chain_a'))}–{_escape(x.get('chain_b'))}</td>"
        f"<td>{_escape(x.get('bsa_A2'))}</td>"
        f"<td>{_escape(x.get('n_ca_contacts_8A'))}</td>"
        f"<td><span class='badge {'b-pass' if x.get('biological_interface') else 'b-fail'}'>"
        f"{'Biological (>=400)' if x.get('biological_interface') else 'Weak/Crystal (<400)'}</span></td></tr>"
        for x in interfaces
    ) or "<tr><td colspan='4'>Single-chain or no inter-chain interfaces</td></tr>"

    pkt_rows = "".join(
        f"<tr><td><span class='badge b-{_escape(p.get('pocket_class','I'))}'>Class {_escape(p.get('pocket_class'))}</span></td>"
        f"<td>{_escape(p.get('source'))}</td><td>{_escape(p.get('rank'))}</td>"
        f"<td>{_escape(p.get('score'))}</td><td>{_escape(p.get('volume_A3'))}</td>"
        f"<td>{_escape(p.get('n_residues'))}</td><td>{_escape(';'.join(p.get('chains') or []))}</td>"
        f"<td>{_escape(p.get('mean_rsa'))}</td></tr>"
        for p in pockets[:30]
    ) or "<tr><td colspan='8'>No pockets detected</td></tr>"

    class3_html = "<div class='note'>No missense mutation Class III scan requested.</div>"
    if isinstance(ms, dict) and ms:
        opener = ms.get("is_class3_opener")
        class3_html = (
            f"<table><tr><th>Mutation</th><td><b>{_escape(ms.get('mutation'))}</b> (Chain {_escape(ms.get('chain'))})</td></tr>"
            f"<tr><th>WT / Mut Cavity</th><td>{_escape(ms.get('wt_cavity_vol_A3'))} &rarr; {_escape(ms.get('mut_cavity_vol_A3'))} &Aring;&sup3;</td></tr>"
            f"<tr><th>&Delta;V (Opener &ge;10 &Aring;&sup3;)</th><td><b>{_escape(ms.get('delta_cavity_vol_A3'))} &Aring;&sup3;</b> "
            f"<span class='badge {'b-III' if opener else 'b-fail'}'>{'Class III Opener' if opener else 'Non-opener'}</span></td></tr>"
            f"<tr><th>WT RSA / Method</th><td>{_escape(ms.get('wt_rsa'))} / {_escape(ms.get('method'))}</td></tr></table>"
        )

    medchem_html = ""
    if isinstance(medchem_result, dict) and medchem_result.get("valid_smiles"):
        svg2d = render_mol_svg(str(medchem_result.get("canonical_smiles", "")))
        passed = bool(medchem_result.get("passes_medchem_qc"))
        medchem_html = (
            "<div class='card'><h2>Medicinal Chemistry QC &amp; 2D Depiction</h2>"
            "<div class='grid2'>"
            f"<div>{svg2d or '<div class=note>SVG unavailable</div>'}</div>"
            f"<div><table><tr><th>Verdict</th><td><span class='badge {'b-pass' if passed else 'b-fail'}'>{_escape(medchem_result.get('medchem_verdict'))}</span></td></tr>"
            f"<tr><th>QED / SA Score</th><td>{_escape(medchem_result.get('qed'))} / {_escape(medchem_result.get('sa_score'))}</td></tr>"
            f"<tr><th>MW / cLogP</th><td>{_escape(medchem_result.get('mw'))} / {_escape(medchem_result.get('clogp'))}</td></tr>"
            f"<tr><th>Alerts (PAINS/BRENK/NIH/Ring)</th><td>{_escape(medchem_result.get('pains_alerts'))}; {_escape(medchem_result.get('brenk_alerts'))}; "
            f"{_escape(medchem_result.get('nih_alerts'))}; {_escape(medchem_result.get('reactive_ring_alerts'))}</td></tr>"
            f"</table></div></div></div>"
        )

    raw_json = json.dumps(report, default=str).replace("</", "<\\/")
    chains_summary = ", ".join(f"{k}({v})" for k, v in (report.get("chains") or {}).items())
    class_str = f"{cc.get('I', 0)} / {cc.get('II', 0)} / {cc.get('III', 0)} / {cc.get('IV', 0)}"
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EvoChaperone Report — {_escape(report.get('structure'))}</title>
<style>{_base_css()}</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>EvoChaperone Multi-State Structural Report — {_escape(report.get('structure'))}</h1>
    <p>Detector: {_escape(report.get('detector'))} | Chains: {_escape(chains_summary)}</p>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Polymer Chains</div><div class="val">{len(report.get('chains') or {})}</div></div>
    <div class="kpi"><div class="lbl">Bio Interfaces (&ge;400 &Aring;&sup2;)</div><div class="val">{_escape(report.get('n_biological_interfaces', 0))}</div></div>
    <div class="kpi"><div class="lbl">Total Pockets</div><div class="val">{_escape(report.get('n_pockets_total', 0))}</div></div>
    <div class="kpi"><div class="lbl">Class I / II / III / IV</div><div class="val">{class_str}</div></div>
  </div>
  <div class="grid2">
    <div class="card"><h2>Interactive 3D Multi-State Structure &amp; Pockets (py3Dmol)</h2>{viewer_html}</div>
    <div>
      <div class="card"><h2>Biological Interface Gate (BSA &ge; 400 &Aring;&sup2;)</h2>
        <table><thead><tr><th>Chains</th><th>BSA (&Aring;&sup2;)</th><th>C&alpha; Contacts</th><th>Status</th></tr></thead><tbody>{iface_rows}</tbody></table>
      </div>
      <div class="card"><h2>Class III Cavity Scan (&Delta;V)</h2>{class3_html}</div>
      {f"<div class='card'>{xy_svg}</div>" if xy_svg else ""}
    </div>
  </div>
  {medchem_html}
  <div class="card">
    <h2>Detected Binding Pockets &amp; Cavities (Top {min(len(pockets), 30)} of {len(pockets)})</h2>
    <table><thead><tr><th>Class</th><th>Source</th><th>Rank</th><th>Score</th><th>Vol (&Aring;&sup3;)</th><th>Res</th><th>Chains</th><th>RSA</th></tr></thead>
    <tbody>{pkt_rows}</tbody></table>
  </div>
</div>
<script type="application/json" id="evochaperone-raw-report">{raw_json}</script>
</body>
</html>
"""
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(html_doc, encoding="utf-8")
    return html_doc


def _batch_row_html(r: dict[str, Any]) -> str:
    dv = r.get("delta_cavity_vol_A3")
    dv_s = _escape(dv) if dv is not None else "—"
    link_s = f'<a href="{_escape(r.get("item_html"))}">Open 3D Report</a>' if r.get("item_html") else "—"
    return (
        f"<tr><td><b>{_escape(r.get('name'))}</b></td><td>{_escape(r.get('structure'))}</td>"
        f"<td>{_escape(r.get('n_chains'))}</td><td>{_escape(r.get('n_biological_interfaces'))}</td>"
        f"<td>{_escape(r.get('n_pockets_total'))}</td>"
        f"<td>{_escape(r.get('class_I'))}/{_escape(r.get('class_II'))}/{_escape(r.get('class_III'))}/{_escape(r.get('class_IV'))}</td>"
        f"<td>{_escape(r.get('mutation') or '—')}</td><td>{dv_s}</td>"
        f"<td>{_escape(r.get('medchem_verdict') or '—')}</td><td>{link_s}</td></tr>"
    )


def build_batch_html_report(summary_rows: list[dict[str, Any]], *, out_path: str | Path | None = None) -> str:
    """Build a self-contained HTML index summarizing multi-target batch-analyze outputs."""
    rows_html = "".join(_batch_row_html(r) for r in summary_rows)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>EvoChaperone Batch Summary</title><style>{_base_css()}</style></head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>EvoChaperone Batch Structural &amp; MedChem Summary ({len(summary_rows)} targets)</h1>
    <p>Multi-state interface BSA (&ge;400 &Aring;&sup2;), Class I–IV pocket classification, Class III &Delta;V cavity opening, and MedChem QC</p>
  </div>
  <div class="card">
    <table>
      <thead><tr><th>Target</th><th>Structure</th><th>Chains</th><th>Bio Iface</th><th>Pockets</th><th>I/II/III/IV</th><th>Mutation</th><th>&Delta;V (&Aring;&sup3;)</th><th>MedChem QC</th><th>Detail</th></tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
  </div>
</div>
</body></html>"""
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(doc, encoding="utf-8")
    return doc
