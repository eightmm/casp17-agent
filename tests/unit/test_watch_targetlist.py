"""Target-list parsing against a saved CASP17 list snapshot."""

from __future__ import annotations

from pathlib import Path

import pytest

from casp17.watch.targetlist import ligand_targets, parse_targetlist

_FIXTURE = Path(__file__).parents[1] / "fixtures" / "casp17_targetlist.html"


def _html() -> str:
    return _FIXTURE.read_text(encoding="utf-8", errors="replace")


def test_parse_finds_named_targets() -> None:
    entries = {e.name: e for e in parse_targetlist(_html())}
    assert "R2390" in entries
    r2390 = entries["R2390"]
    assert r2390.numeric_id == 154
    assert r2390.has_ligand
    assert r2390.is_nucleic


def test_ligand_targets_filter() -> None:
    names = {e.name for e in ligand_targets(_html())}
    # known ligand targets from the snapshot
    assert {"R2390", "R2387", "R2365", "T2383"} <= names
    # every returned entry must actually be flagged ligand
    assert all(e.has_ligand for e in ligand_targets(_html()))


def test_protein_ligand_not_nucleic() -> None:
    entries = {e.name: e for e in parse_targetlist(_html())}
    t2383 = entries["T2383"]
    assert t2383.has_ligand
    assert not t2383.is_nucleic


def _row(*cells: str, target_id: int = 999) -> str:
    body = "".join(f"<td>{c}</td>" for c in cells)
    return f'<tr><td><a href="target.cgi?id={target_id}">{target_id}.</a></td>{body}</tr>'


_T2451_ROW = _row(
    "T2451",
    "h Prot /Ligand /Ensmbl",
    "255",
    "A2",
    "2026-07-27 2026-07-30",
    "2026-08-08",
    "2026-08-10",
    "from: 2026-08-10 to: 2026-08-13",
    "BifA",
    target_id=255,
)
_T2413V1_ROW = _row(
    "T2413v1",
    "h Prot /Ligand",
    "271",
    "A1",
    "2026-07-29",
    "2026-08-12",
    "2026-08-19",
    "-",
    "corrected SMILES",
    target_id=300,
)


def test_rerelease_v1_name_is_kept() -> None:
    # CASP re-issues a target as <name>v1 when the original inputs were wrong;
    # dropping the row here would hide the target from the watcher entirely.
    entries = {e.name: e for e in parse_targetlist(_T2413V1_ROW)}
    assert "T2413v1" in entries
    assert entries["T2413v1"].numeric_id == 300
    assert entries["T2413v1"].has_ligand


def test_stoichiometry_gives_chain_copies() -> None:
    entry = parse_targetlist(_T2451_ROW)[0]
    assert entry.stoichiometry == "A2"
    assert entry.chain_copies == {"A": 2}
    assert entry.is_ensemble


def test_monomer_stoichiometry() -> None:
    entry = parse_targetlist(_T2413V1_ROW)[0]
    assert entry.chain_copies == {"A": 1}
    assert not entry.is_ensemble


def test_hetero_stoichiometry() -> None:
    entry = parse_targetlist(_row("T2500", "h Prot /Ligand", "300", "A2B2", "2026-07-01"))[0]
    assert entry.chain_copies == {"A": 2, "B": 2}


def test_missing_stoichiometry_is_none() -> None:
    entry = parse_targetlist(_row("T2501", "h Prot /Ligand", "300", "-", "2026-07-01"))[0]
    assert entry.stoichiometry is None
    assert entry.chain_copies == {}


def test_fetch_retries_then_succeeds(monkeypatch: object) -> None:
    import casp17.watch.targetlist as tl

    calls: list[float] = []

    def flaky(req: object, timeout: float = 0.0) -> object:
        calls.append(timeout)
        if len(calls) < 3:
            raise TimeoutError("timed out")

        class _Resp:
            def __enter__(self) -> _Resp:
                return self

            def __exit__(self, *a: object) -> None:
                return None

            def read(self) -> bytes:
                return b"<html>ok</html>"

        return _Resp()

    monkeypatch.setattr(tl.urllib.request, "urlopen", flaky)  # type: ignore[attr-defined]
    out = tl.fetch_targetlist(timeout=10.0, sleep=lambda _s: None)
    assert out == "<html>ok</html>"
    # each retry widens the timeout so a slow-but-alive server still answers
    assert calls == [10.0, 20.0, 40.0]


def test_fetch_raises_after_all_attempts(monkeypatch: object) -> None:
    import casp17.watch.targetlist as tl

    def always_fail(req: object, timeout: float = 0.0) -> object:
        raise TimeoutError("timed out")

    monkeypatch.setattr(tl.urllib.request, "urlopen", always_fail)  # type: ignore[attr-defined]
    try:
        tl.fetch_targetlist(timeout=1.0, sleep=lambda _s: None)
    except RuntimeError as exc:
        assert "after 3 attempts" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")


_PAGE_HTML = """
<html><body><table>
<tr><td>Target:</td><td>T2451</td></tr>
<tr><td>Type:</td><td>All-group target</td></tr>
<tr><td>Is protein multimer?</td><td>Yes</td></tr>
<tr><td>Is ligand target?</td><td>Yes</td></tr>
<tr><td>Entry Date:</td><td>2026-07-27</td></tr>
<tr><td>Server Expiration Date:</td><td>2026-07-30</td></tr>
<tr><td>Human Expiration Date:</td><td>2026-08-10</td></tr>
<tr><td>Protein:</td><td>BifA</td></tr>
<tr><td>Residues:</td><td>255</td></tr>
<tr><td>Method:</td><td>X-RAY</td></tr>
<tr><td>Additional Information:</td><td>The protein is a homodimer that
crystallizes in two distinct conformations (v1 and v2).
Please submit models for conformation 1 as models 1-5, and those for
conformation 2 as 6,7,8,9,0.</td></tr>
<tr><td>Ligand: C1=CC=C(C(=C1)N=NC2=C(NN=C2N)N)F</td></tr>
<tr><td>Sequence:</td><td>&gt;T2451 BifA</td></tr>
</table></body></html>
"""


def test_target_page_extracts_submission_fields() -> None:
    from casp17.watch.targetpage import parse_target_page

    page = parse_target_page(_PAGE_HTML, name="T2451")
    assert page.fields["human_expiration"] == "2026-08-10"
    assert page.fields["server_expiration"] == "2026-07-30"
    assert page.fields["method"] == "X-RAY"
    assert page.fields["protein_name"] == "BifA"
    assert page.is_multimer


def test_target_page_captures_additional_information_verbatim() -> None:
    from casp17.watch.targetpage import parse_target_page

    page = parse_target_page(_PAGE_HTML, name="T2451")
    # the model-numbering instruction is the whole reason we read this page
    assert "homodimer" in page.additional_information
    assert "6,7,8,9,0" in page.additional_information
    assert page.mentions_conformations
    # it must not swallow the sequence dump that follows
    assert ">T2451" not in page.additional_information


def test_target_page_extracts_ligand_smiles() -> None:
    from casp17.watch.targetpage import parse_target_page

    page = parse_target_page(_PAGE_HTML, name="T2451")
    assert page.ligand_smiles == ("C1=CC=C(C(=C1)N=NC2=C(NN=C2N)N)F",)


def test_target_page_markdown_carries_instructions() -> None:
    from casp17.watch.targetpage import parse_target_page

    md = parse_target_page(_PAGE_HTML, name="T2451").as_markdown()
    assert "Additional Information (verbatim)" in md
    assert "conformation 2 as 6,7,8,9,0" in md
    assert "**Is protein multimer?**: Yes" in md


def test_target_page_without_additional_information() -> None:
    from casp17.watch.targetpage import parse_target_page

    page = parse_target_page(
        "<html><body>Target:<br>T2409<br>Method:<br>X-RAY<br></body></html>",
        name="T2409",
    )
    assert page.fields["method"] == "X-RAY"
    assert page.additional_information == ""
    assert not page.mentions_conformations
    assert "_(none given on the page)_" in page.as_markdown()


def test_target_page_fetch_retries(monkeypatch: object) -> None:
    import casp17.watch.targetpage as tp

    calls: list[float] = []

    def flaky(req: object, timeout: float = 0.0) -> object:
        calls.append(timeout)
        if len(calls) < 2:
            raise TimeoutError("timed out")

        class _Resp:
            def __enter__(self) -> _Resp:
                return self

            def __exit__(self, *a: object) -> None:
                return None

            def read(self) -> bytes:
                return _PAGE_HTML.encode()

        return _Resp()

    monkeypatch.setattr(tp.urllib.request, "urlopen", flaky)  # type: ignore[attr-defined]
    html_text = tp.fetch_target_page_html("T2451", timeout=5.0, sleep=lambda _s: None)
    assert "homodimer" in html_text
    assert calls == [5.0, 10.0]


def test_target_page_shell_for_unknown_target_is_rejected() -> None:
    # predictioncenter answers 200 with a blank form for an unknown name; its
    # defaults parse into plausible-looking fields, so validity must be checked
    # against the rendered Target field rather than the HTTP status.
    from casp17.watch.targetpage import parse_target_page

    shell = (
        "<html><body>Type:<br>All-group target<br>"
        "Is protein multimer?<br>No<br>Method:<br>X-RAY<br></body></html>"
    )
    page = parse_target_page(shell, name="NOSUCHTARGET9999")
    assert not page.is_valid
    assert parse_target_page(_PAGE_HTML, name="T2451").is_valid


def test_fetch_target_page_raises_on_shell(monkeypatch: object) -> None:
    import casp17.watch.targetpage as tp

    class _Resp:
        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *a: object) -> None:
            return None

        def read(self) -> bytes:
            return b"<html><body>Method:<br>X-RAY<br></body></html>"

    monkeypatch.setattr(tp.urllib.request, "urlopen", lambda *a, **k: _Resp())  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="does not describe that target"):
        tp.fetch_target_page("T9999")
