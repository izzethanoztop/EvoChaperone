"""Physiological pH 7.4 protonation standardization and 3D ligand extraction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds


@dataclass
class ProtonationResult:
    smiles_in: str
    smiles_ph74: str
    formal_charge: int
    rules_applied: list[str]


# SMARTS rules for dominant microspecies at physiological pH 7.4
_CARBOXYLATE_SMARTS = Chem.MolFromSmarts("[CX3:1](=[OX1])[OX2H1;+0]")
_TETRAZOLE_NH_SMARTS = Chem.MolFromSmarts("[nX3H1;+0]1nnnn1")
_SULFONAMIDE_NH_SMARTS = Chem.MolFromSmarts("[NX3H1;+0][SX4](=[OX1])(=[OX1])[#6]")
_ALIPHATIC_AMINE_SMARTS = Chem.MolFromSmarts(
    "[NX3;H2,H1,H0;+0;!$(NC=[O,S]);!$(N[a]);!$(N[S](=O)=O);!$(N=*);!$(N#*);!$(N[N,O,F,Cl,Br,I]);!$(NC=N)]"
)
_AMIDINE_GUANIDINE_SMARTS = Chem.MolFromSmarts("[NX2;H1,H0;+0]=[CX3]([NX3])[#6,#7]")


def _has_strong_alpha_ewg(atom: Chem.Atom) -> bool:
    """Reject amines directly beta/alpha to strong EWG that depress pKa below 6.5 (e.g., CF3CH2NH2 pKa~5.7)."""
    for nb in atom.GetNeighbors():
        if nb.GetSymbol() == "C":
            for nb2 in nb.GetNeighbors():
                if nb2.GetIdx() == atom.GetIdx():
                    continue
                if nb2.GetSymbol() in ("F", "Cl") and sum(
                    1 for x in nb2.GetNeighbors() if x.GetSymbol() in ("F", "Cl")
                ) >= 2:
                    return True
                # Direct carbonyl or sulfonyl on alpha carbon? Handled by SMARTS,
                # check beta-CF3 specifically: N-CH2-CF3
                if nb2.GetSymbol() == "C":
                    halos = sum(1 for x in nb2.GetNeighbors() if x.GetSymbol() in ("F", "Cl"))
                    if halos >= 2:
                        return True
    return False


def protonate_mol_ph74(mol: Chem.Mol, preserve_coords: bool = True) -> tuple[Chem.Mol, ProtonationResult]:
    """Standardize an RDKit molecule to its dominant pH 7.4 microspecies.

    Preserves existing 3D heavy-atom coordinates when ``preserve_coords=True``
    and regenerates explicit hydrogens in 3D when a conformer is present.
    """
    smiles_in = Chem.MolToSmiles(Chem.RemoveHs(mol))
    had_3d = preserve_coords and mol.GetNumConformers() > 0
    work = Chem.RemoveHs(Chem.Mol(mol))
    rw = Chem.RWMol(work)
    rules: list[str] = []

    # 1. Deprotonate carboxylic acids (pKa ~ 3-5 -> carboxylate -1)
    for match in rw.GetSubstructMatches(_CARBOXYLATE_SMARTS):
        o_idx = match[2]
        atom = rw.GetAtomWithIdx(o_idx)
        atom.SetFormalCharge(-1)
        atom.SetNumExplicitHs(0)
        rules.append(f"deprotonate_carboxyl@atom{o_idx}")

    # 2. Deprotonate acidic 1H-tetrazoles (pKa ~ 4.9 -> -1)
    for match in rw.GetSubstructMatches(_TETRAZOLE_NH_SMARTS):
        n_idx = match[0]
        atom = rw.GetAtomWithIdx(n_idx)
        atom.SetFormalCharge(-1)
        atom.SetNumExplicitHs(0)
        rules.append(f"deprotonate_tetrazole@atom{n_idx}")

    # 3. Protonate amidines / guanidines (pKa ~ 11-13 -> +1); keep conjugated
    #    biguanides strictly monoprotonated (pKa1 ~ 12, pKa2 ~ 3 -> +1 at pH 7.4).
    amidine_candidates = sorted(
        {m[0] for m in rw.GetSubstructMatches(_AMIDINE_GUANIDINE_SMARTS)},
        key=lambda idx: (rw.GetAtomWithIdx(idx).GetDegree(), idx),
    )
    protonated_amidines: list[int] = [
        a.GetIdx()
        for a in rw.GetAtoms()
        if a.GetAtomicNum() == 7 and a.GetFormalCharge() > 0
    ]
    for n_idx in amidine_candidates:
        atom = rw.GetAtomWithIdx(n_idx)
        if atom.GetFormalCharge() != 0:
            continue
        if protonated_amidines:
            dm = Chem.GetDistanceMatrix(rw)
            if any(int(dm[n_idx, prev]) <= 4 for prev in protonated_amidines):
                continue
        atom.SetFormalCharge(1)
        atom.SetNoImplicit(False)
        protonated_amidines.append(n_idx)
        rules.append(f"protonate_amidine@atom{n_idx}")

    # 4. Protonate basic aliphatic amines (pKa ~ 8-11 -> +1), e.g., piperidine in Rezatapopt
    for match in rw.GetSubstructMatches(_ALIPHATIC_AMINE_SMARTS):
        n_idx = match[0]
        atom = rw.GetAtomWithIdx(n_idx)
        if atom.GetFormalCharge() != 0 or _has_strong_alpha_ewg(atom):
            continue
        atom.SetFormalCharge(1)
        atom.SetNoImplicit(False)
        rules.append(f"protonate_aliphatic_amine@atom{n_idx}")

    out_noh = rw.GetMol()
    Chem.SanitizeMol(out_noh)
    smiles_ph74 = Chem.MolToSmiles(out_noh)
    formal_charge = int(Chem.GetFormalCharge(out_noh))

    if had_3d:
        out_h = Chem.AddHs(out_noh, addCoords=True)
    else:
        out_h = Chem.AddHs(out_noh)

    return out_h, ProtonationResult(
        smiles_in=smiles_in,
        smiles_ph74=smiles_ph74,
        formal_charge=formal_charge,
        rules_applied=rules,
    )


def protonate_smiles_ph74(smiles: str) -> ProtonationResult:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    _, res = protonate_mol_ph74(mol, preserve_coords=False)
    return res


def extract_boltz_ligand_coords(
    atom_elements: Sequence[str],
    atom_xyz: Sequence[Sequence[float]],
    smiles: str,
) -> tuple[Chem.Mol, dict[str, float]]:
    """Map 3D heavy-atom coordinates from mmCIF/PDB onto a SMILES template via graph isomorphism.

    Never assumes atom index order in mmCIF matches SMILES order. Validates covalent
    bond lengths after mapping so scrambled geometries fail loudly.
    """
    tmpl = Chem.MolFromSmiles(smiles)
    if tmpl is None:
        raise ValueError(f"Invalid template SMILES: {smiles}")
    tmpl_noh = Chem.RemoveHs(tmpl)
    n_expected = tmpl_noh.GetNumAtoms()
    if len(atom_elements) != n_expected:
        raise ValueError(
            f"Heavy atom count mismatch: structure={len(atom_elements)} vs smiles={n_expected}"
        )

    rw = Chem.RWMol()
    conf3d = Chem.Conformer(n_expected)
    for i, (elem, xyz) in enumerate(zip(atom_elements, atom_xyz)):
        clean_el = str(elem).strip().capitalize()
        idx = rw.AddAtom(Chem.Atom(clean_el))
        conf3d.SetAtomPosition(idx, [float(xyz[0]), float(xyz[1]), float(xyz[2])])
    mol3d = rw.GetMol()
    mol3d.AddConformer(conf3d, assignId=True)
    rdDetermineBonds.DetermineConnectivity(mol3d, useVdw=False)

    query = Chem.RWMol(mol3d)
    for b in query.GetBonds():
        b.SetBondType(Chem.BondType.UNSPECIFIED)

    target_flat = Chem.RWMol(tmpl_noh)
    for b in target_flat.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
    target_flat = target_flat.GetMol()
    Chem.SanitizeMol(
        target_flat,
        Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
    )
    match = target_flat.GetSubstructMatch(query)
    if len(match) != n_expected:
        raise RuntimeError(
            f"Graph isomorphism mapping failed for ligand ({len(match)}/{n_expected} atoms matched)"
        )

    mapped_conf = Chem.Conformer(n_expected)
    for q_idx, t_idx in enumerate(match):
        mapped_conf.SetAtomPosition(t_idx, list(conf3d.GetAtomPosition(q_idx)))
    tmpl_noh.AddConformer(mapped_conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(tmpl_noh)

    bond_lengths = [
        float(
            np.linalg.norm(
                np.array(mapped_conf.GetAtomPosition(b.GetBeginAtomIdx()))
                - np.array(mapped_conf.GetAtomPosition(b.GetEndAtomIdx()))
            )
        )
        for b in tmpl_noh.GetBonds()
    ]
    min_bl = min(bond_lengths) if bond_lengths else 0.0
    max_bl = max(bond_lengths) if bond_lengths else 0.0
    if bond_lengths and (min_bl < 0.85 or max_bl > 2.05):
        raise RuntimeError(
            f"Mapped ligand bond geometry invalid (min={min_bl:.2f} A, max={max_bl:.2f} A)"
        )

    mol_h = Chem.AddHs(tmpl_noh, addCoords=True)
    return mol_h, {"min_bond_A": round(min_bl, 3), "max_bond_A": round(max_bl, 3)}
