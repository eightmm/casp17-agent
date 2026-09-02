"""Convert receptor PDB / ligand SDF into AutoDock Vina-ready PDBQT files.

Two paths:

1. **Meeko (preferred)**: when the optional ``[chem]`` extras are installed
   (``meeko``, ``openbabel-wheel``), we use Meeko's ``MoleculePreparation`` for
   ligands and its ``PDBQTMolecule`` for receptors. Meeko keeps stereochemistry
   and assigns Vina-compatible AutoDock atom types directly.
2. **Open Babel CLI fallback**: when only ``obabel`` is on disk we call
   ``obabel -ipdb <r> -opdbqt -xr -O <out>`` for the receptor and
   ``obabel -isdf <l> -opdbqt -O <out>`` for the ligand. Less faithful but
   self-contained when Meeko isn't available.

Both helpers return ``Path``; raise ``RuntimeError`` only when neither path
succeeds, so the caller can always rely on the file existing on success.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from rdkit import Chem


def _meeko_available() -> bool:
    try:
        import meeko  # noqa: F401
    except Exception:
        return False
    return True


def _obabel_path() -> Path | None:
    found = shutil.which("obabel")
    if found:
        return Path(found)
    # openbabel-wheel installs the `obabel` CLI next to the interpreter. SLURM
    # jobs call python by absolute path without activating the venv, so the
    # venv bin dir is not on PATH — resolve it explicitly.
    candidate = Path(sys.executable).parent / "obabel"
    return candidate if candidate.is_file() else None


def receptor_to_pdbqt(receptor_pdb: Path, out_pdbqt: Path) -> Path:
    """Convert a receptor PDB block into PDBQT (rigid receptor)."""
    out_pdbqt.parent.mkdir(parents=True, exist_ok=True)

    if _meeko_available():
        # Meeko 0.7.x: PDBQTReceptor accepts only an already-converted PDBQT
        # string. PDB → PDBQT conversion is handled by the bundled CLI helper
        # ``mk_prepare_receptor.py`` (Gasteiger charges + AutoDock atom typing).
        import sys as _sys

        prep = Path(_sys.executable).parent / "mk_prepare_receptor.py"
        if prep.is_file():
            out_basename = out_pdbqt.with_suffix("")
            cmd = [
                str(prep),
                "--read_pdb",
                str(receptor_pdb),
                "-o",
                str(out_basename),
                "-p",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            generated = out_basename.with_suffix(".pdbqt")
            if proc.returncode == 0 and generated.is_file() and generated.stat().st_size > 0:
                if generated != out_pdbqt:
                    generated.replace(out_pdbqt)
                return out_pdbqt

    obabel = _obabel_path()
    if obabel is not None:
        cmd = [
            str(obabel),
            "-ipdb",
            str(receptor_pdb),
            "-opdbqt",
            "-xr",
            "-O",
            str(out_pdbqt),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and out_pdbqt.is_file() and out_pdbqt.stat().st_size > 0:
            return out_pdbqt
        raise RuntimeError(
            f"obabel receptor PDBQT conversion failed: stderr={proc.stderr.strip()!r}"
        )

    raise RuntimeError(
        "no PDBQT prep backend available. Install Meeko via "
        "`uv pip install -e .[chem]` or place obabel on PATH."
    )


def ligand_to_pdbqt(ligand_sdf: Path, out_pdbqt: Path) -> Path:
    """Convert a single-conformer ligand SDF into a Vina-ready PDBQT."""
    out_pdbqt.parent.mkdir(parents=True, exist_ok=True)

    if _meeko_available():
        try:
            from meeko import MoleculePreparation, PDBQTWriterLegacy

            suppl = Chem.SDMolSupplier(str(ligand_sdf), removeHs=False)
            mol = next((m for m in suppl if m is not None), None)
            if mol is None:
                raise RuntimeError(f"could not read mol from {ligand_sdf}")
            mol = Chem.AddHs(mol, addCoords=True)
            prep = MoleculePreparation()
            prep.prepare(mol)
            mol_setups = prep.setup
            setup = mol_setups[0] if isinstance(mol_setups, list) else mol_setups
            text = PDBQTWriterLegacy.write_string(setup)
            if isinstance(text, tuple):
                text = text[0]
            out_pdbqt.write_text(text, encoding="utf-8")
            return out_pdbqt
        except Exception:
            pass

    obabel = _obabel_path()
    if obabel is not None:
        cmd = [
            str(obabel),
            "-isdf",
            str(ligand_sdf),
            "-opdbqt",
            "-O",
            str(out_pdbqt),
            "--gen3d",
            "no",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and out_pdbqt.is_file() and out_pdbqt.stat().st_size > 0:
            return out_pdbqt
        raise RuntimeError(
            f"obabel ligand PDBQT conversion failed: stderr={proc.stderr.strip()!r}"
        )

    raise RuntimeError(
        "no PDBQT prep backend available. Install Meeko or obabel."
    )


def pdbqt_to_sdf(pdbqt_path: Path, out_sdf: Path, *, mode_index: int = 1) -> Path:
    """Pull a single mode out of a Vina output PDBQT and write it as SDF.

    Vina's PDBQT carries N MODEL blocks (modes); we select ``mode_index`` and
    convert via Meeko (preferred) or obabel.
    """
    out_sdf.parent.mkdir(parents=True, exist_ok=True)

    text = pdbqt_path.read_text(encoding="utf-8")
    selected: list[str] = []
    in_mode = False
    for line in text.splitlines():
        if line.startswith("MODEL"):
            try:
                n = int(line.split()[1])
            except (IndexError, ValueError):
                continue
            in_mode = n == mode_index
            if in_mode:
                selected.append(line)
            continue
        if line.startswith("ENDMDL") and in_mode:
            selected.append(line)
            break
        if in_mode:
            selected.append(line)
    if not selected:
        raise ValueError(f"mode {mode_index} not present in {pdbqt_path}")

    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", suffix=".pdbqt", delete=False
    ) as tmp:
        tmp.write("\n".join(selected) + "\n")
        tmp_path = Path(tmp.name)

    try:
        if _meeko_available():
            try:
                from meeko import PDBQTMolecule, RDKitMolCreate

                pmol = PDBQTMolecule.from_file(str(tmp_path))
                # Meeko 0.7.x renamed export_rdkit_mol() — use RDKitMolCreate.
                mols = RDKitMolCreate.from_pdbqt_mol(pmol)
                if not mols:
                    raise RuntimeError("Meeko returned no RDKit mols")
                mol = mols[0]
                writer = Chem.SDWriter(str(out_sdf))
                try:
                    writer.write(mol)
                finally:
                    writer.close()
                return out_sdf
            except Exception:
                pass

        obabel = _obabel_path()
        if obabel is not None:
            cmd = [str(obabel), "-ipdbqt", str(tmp_path), "-osdf", "-O", str(out_sdf)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and out_sdf.is_file() and out_sdf.stat().st_size > 0:
                return out_sdf
            raise RuntimeError(
                f"obabel PDBQT->SDF failed: stderr={proc.stderr.strip()!r}"
            )

        raise RuntimeError("no PDBQT post-processing backend available.")
    finally:
        tmp_path.unlink(missing_ok=True)


__all__ = ["ligand_to_pdbqt", "pdbqt_to_sdf", "receptor_to_pdbqt"]
