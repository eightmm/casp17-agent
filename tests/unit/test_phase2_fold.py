"""Phase-2 complex folding: YAML shape and multi-ligand CIF splitting."""

from __future__ import annotations

from pathlib import Path

import gemmi
import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

from casp17.fold.boltz2 import prepare_phase2_inputs
from casp17.fold.extract import extract_cofolded_complex
from casp17.io.series_spec import parse_stage2_csv

_STAGE2_CSV = (
    "CASP target,ligand code,canonical_smiles,stoichiometry,"
    "ligand code,canonical_smiles,stoichiometry\n"
    "L010016,HTX00050570,CCO,2,ZN,[Zn++],1\n"
)
_SEQUENCE = "ACDEFGHIKL"


def _specs() -> list[object]:
    return parse_stage2_csv(_STAGE2_CSV)


def test_phase2_yaml_groups_copies_and_folds_the_cofactor_by_ccd(tmp_path: Path) -> None:
    msa = tmp_path / "receptor_A.msa.csv"
    msa.write_text("key,sequence\n-1,ACDEFGHIKL\n", encoding="utf-8")
    paths = prepare_phase2_inputs(
        _specs(), tmp_path / "inputs", receptor_sequence=_SEQUENCE, msa_path=msa
    )

    assert [p.name for p in paths] == ["L010016.yaml"]
    body = yaml.safe_load(paths[0].read_text())
    protein, fragment, cofactor = body["sequences"]
    assert protein["protein"]["msa"] == str(msa.resolve())
    # Both copies share one entity so Boltz features them once, and the chain ids
    # are the LIGAND record ids the submission will carry.
    assert fragment["ligand"] == {"id": ["L1", "L2"], "smiles": "CCO"}
    assert cofactor["ligand"] == {"id": "L3", "ccd": "ZN"}
    # Phase 2 is a pose task; asking for affinity would only cost inference time.
    assert "properties" not in body


def test_phase2_yaml_without_an_msa_says_so_explicitly(tmp_path: Path) -> None:
    paths = prepare_phase2_inputs(
        _specs(), tmp_path / "inputs", receptor_sequence=_SEQUENCE, msa_path=None
    )
    body = yaml.safe_load(paths[0].read_text())
    assert body["sequences"][0]["protein"]["msa"] == "empty"


def _write_complex_cif(path: Path, *, ligand_chains: dict[str, tuple[str, list[tuple]]]) -> None:
    """Build a minimal cofold-shaped CIF: one protein chain plus named ligand chains."""
    structure = gemmi.Structure()
    model = gemmi.Model("1")

    protein = gemmi.Chain("A")
    for i, (name, atom_name) in enumerate([("ALA", "CA"), ("GLY", "CA")], start=1):
        residue = gemmi.Residue()
        residue.name = name
        residue.seqid = gemmi.SeqId(i, " ")
        atom = gemmi.Atom()
        atom.name = atom_name
        atom.element = gemmi.Element("C")
        atom.pos = gemmi.Position(float(i), 0.0, 0.0)
        atom.occ = 1.0
        atom.b_iso = 50.0
        residue.add_atom(atom)
        protein.add_residue(residue)
    model.add_chain(protein)

    for chain_id, (resname, atoms) in ligand_chains.items():
        chain = gemmi.Chain(chain_id)
        residue = gemmi.Residue()
        residue.name = resname
        residue.seqid = gemmi.SeqId(1, " ")
        for atom_name, element, x, y, z in atoms:
            atom = gemmi.Atom()
            atom.name = atom_name
            atom.element = gemmi.Element(element)
            atom.pos = gemmi.Position(x, y, z)
            atom.occ = 1.0
            atom.b_iso = 50.0
            residue.add_atom(atom)
        chain.add_residue(residue)
        model.add_chain(chain)

    structure.add_model(model)
    structure.setup_entities()
    path.write_text(structure.make_mmcif_document().as_string(), encoding="utf-8")


def _ethanol_atoms(offset: float) -> list[tuple]:
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=3) == 0  # type: ignore[no-untyped-call]
    mol = Chem.RemoveHs(mol)
    conf = mol.GetConformer()
    out: list[tuple] = []
    for i, atom in enumerate(mol.GetAtoms()):  # type: ignore[no-untyped-call]
        pos = conf.GetAtomPosition(i)
        symbol = atom.GetSymbol()
        out.append((f"{symbol}{i + 1}", symbol, pos.x + offset, pos.y, pos.z))
    return out


def test_extract_complex_maps_each_chain_to_its_ligand_record(tmp_path: Path) -> None:
    cif = tmp_path / "L010016_model_0.cif"
    _write_complex_cif(
        cif,
        ligand_chains={
            "L1": ("UNL", _ethanol_atoms(0.0)),
            "L2": ("UNL", _ethanol_atoms(20.0)),
            "L3": ("ZN", [("ZN", "Zn", 5.0, 5.0, 5.0)]),
        },
    )
    spec = parse_stage2_csv(_STAGE2_CSV)[0]

    complex_ = extract_cofolded_complex(
        cif, entries=[(e.mdl_id, e.smiles) for e in spec.entries]
    )

    assert [mdl_id for mdl_id, _ in complex_.ligands] == [1, 2, 3]
    assert complex_.receptor_pdb.startswith("ATOM")
    assert "TER" in complex_.receptor_pdb
    zinc = dict(complex_.ligands)[3]
    # The lone metal keeps the +2 the organizers' SMILES declares; a PDB-derived
    # zinc would come back neutral and lose the M CHG line Example 6.1 shows.
    assert zinc.GetNumAtoms() == 1
    assert zinc.GetAtomWithIdx(0).GetFormalCharge() == 2
    assert dict(complex_.ligands)[1].GetNumAtoms() == 3


def test_extract_complex_refuses_to_shift_copies_when_a_chain_is_missing(
    tmp_path: Path,
) -> None:
    cif = tmp_path / "L010016_model_0.cif"
    _write_complex_cif(
        cif,
        ligand_chains={
            "L1": ("UNL", _ethanol_atoms(0.0)),
            "L3": ("ZN", [("ZN", "Zn", 5.0, 5.0, 5.0)]),
        },
    )
    spec = parse_stage2_csv(_STAGE2_CSV)[0]
    with pytest.raises(LookupError, match="'L2' missing"):
        extract_cofolded_complex(cif, entries=[(e.mdl_id, e.smiles) for e in spec.entries])
