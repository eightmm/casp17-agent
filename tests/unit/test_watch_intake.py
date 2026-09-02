"""Intake parsing: sequence/SMILES views, molecule-type detection, target build."""

from __future__ import annotations

from casp17.watch.intake import (
    build_target,
    detect_molecule_type,
    parse_sequence_file,
    parse_smiles_file,
)

_R2390_SEQ = ">R2390 0 34 residues,|\nGGUGGGUUCUUCCUCGCCACGGUAAAAACAAGGA\n"
_R2390_SMI = (
    "ID\tName\tSMILES\tTask\n"
    "0\tNMN\tNC(=O)c1ccc[n+](c1)[C@@H]2O[C@H](CO[P](O)(O)=O)[C@@H](O)[C@H]2O\tP\n"
)
_PROT_SEQ = ">T1234 A 12 residues\nMKVLINGKTLKG\n"
_DNA_SEQ = ">D1000 0 10 residues\nACGTACGTAC\n"


def test_detect_rna_from_uracil() -> None:
    assert detect_molecule_type("GGUGGG", prefix="R", is_nucleic=True) == "rna"


def test_detect_protein() -> None:
    assert detect_molecule_type("MKVLINGK", prefix="T", is_nucleic=False) == "protein"


def test_detect_dna() -> None:
    assert detect_molecule_type("ACGTACGT", prefix="D", is_nucleic=True) == "dna"


def test_acgt_without_nucleic_prior_is_protein() -> None:
    # ACGT is a valid protein subsequence; without a nucleic prior, stay protein.
    assert detect_molecule_type("ACGT", prefix="T", is_nucleic=False) == "protein"


def test_parse_sequence_rna_chain_id() -> None:
    records = parse_sequence_file(_R2390_SEQ)
    assert records == [("0", "GGUGGGUUCUUCCUCGCCACGGUAAAAACAAGGA")]


def test_parse_smiles_row() -> None:
    rows = parse_smiles_file(_R2390_SMI)
    assert rows == [
        (0, "NMN", "NC(=O)c1ccc[n+](c1)[C@@H]2O[C@H](CO[P](O)(O)=O)[C@@H](O)[C@H]2O")
    ]


def test_build_target_rna() -> None:
    target = build_target("R2390", _R2390_SEQ, _R2390_SMI, is_nucleic=True)
    assert target.target_id == "R2390"
    assert len(target.chains) == 1
    assert target.chains[0].chain_id == "0"
    assert target.chains[0].molecule_type == "rna"
    assert target.ligands[0].index == 0
    assert target.ligands[0].name == "NMN"


def test_build_target_protein() -> None:
    smi = "ID\tName\tSMILES\tTask\n0\tLIG\tCCO\tP\n"
    target = build_target("T1234", _PROT_SEQ, smi, is_nucleic=False)
    assert target.chains[0].molecule_type == "protein"
    assert target.chains[0].chain_id == "A"


_L01_SMI = (
    "CASP_ID\tCanonical_smiles\n"
    "L010001\tO=C(O)c1cc2ccccc2c(=O)s1\n"
    "L010002\tCl.c1ccc(C2NCCc3sccc32)cc1\n"
)
_T2451_SEQ = ">T2451 BifA, , 12 residues|\nELEKDLRDALQR\n"
_T2451_SMI = "ID\tName\tSMILES\tTask\t\t\t\n0\tLIG\tNc1n[nH]c(N)c1N=Nc1ccccc1F\tP\n"


def test_parse_series_smiles_two_column_schema() -> None:
    # L-targets serve CASP_ID/Canonical_smiles instead of ID/Name/SMILES/Task;
    # the old int-id + 3-column requirement silently yielded zero ligands.
    rows = parse_smiles_file(_L01_SMI)
    assert rows == [
        (0, "L010001", "O=C(O)c1cc2ccccc2c(=O)s1"),
        (1, "L010002", "Cl.c1ccc(C2NCCc3sccc32)cc1"),
    ]


def test_regular_schema_still_parses_after_series_support() -> None:
    assert parse_smiles_file(_T2451_SMI) == [(0, "LIG", "Nc1n[nH]c(N)c1N=Nc1ccccc1F")]


def test_build_target_applies_stoichiometry() -> None:
    target = build_target(
        "T2451", _T2451_SEQ, _T2451_SMI, is_nucleic=False, chain_copies={"A": 2}
    )
    assert [c.copies for c in target.chains] == [2]
    assert len(target.ligands) == 1


def test_build_target_defaults_to_one_copy() -> None:
    target = build_target("T2451", _T2451_SEQ, _T2451_SMI, is_nucleic=False)
    assert [c.copies for c in target.chains] == [1]


def test_build_target_ignores_mismatched_stoichiometry() -> None:
    # one sequence record but a two-subunit stoichiometry: refuse to guess
    target = build_target(
        "T2451", _T2451_SEQ, _T2451_SMI, is_nucleic=False, chain_copies={"A": 2, "B": 3}
    )
    assert [c.copies for c in target.chains] == [1]
