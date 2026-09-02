"""Fetch and parse a CASP17 per-target page.

``target.cgi?target=<name>&view=ligand`` returns the full target page: an HTML
document, not the plain-text views :mod:`casp17.watch.intake` pulls. It is the
only place several modelling-critical facts appear —

- ``Is protein multimer?`` and the free-text ``Additional Information``, which is
  where organizers put per-target submission instructions (T2451: "homodimer
  that crystallizes in two distinct conformations (v1 and v2). Please submit
  models for conformation 1 as models 1-5, and those for conformation 2 as
  6,7,8,9,0")
- the experimental ``Method`` (X-RAY / NMR / EM)
- ``Server``/``Human Expiration Date``, which can disagree with the date the
  target-list row yields

Missing that text is how a target gets modelled as a monomer with five models
when the page asked for a dimer with ten. The parser is deliberately dumb — it
flattens the page to text and reads ``label: value`` pairs — because the exact
table markup is not stable enough to target with selectors.
"""

from __future__ import annotations

import html
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field

TARGET_PAGE_URL = "https://predictioncenter.org/casp17/target.cgi?target={name}&view=ligand"

_SCRIPT_RE = re.compile(r"(?is)<(script|style)\b.*?</\1>")
_TAG_RE = re.compile(r"<[^>]*>")
_WS_RE = re.compile(r"[ \t]+")

# Labels the page prints as their own line, immediately followed by the value.
_FIELDS = {
    "Target": "target_id",
    "Type": "target_type",
    "Is protein multimer?": "is_multimer",
    "Is CAPRI target?": "is_capri",
    "Is ligand target?": "is_ligand",
    "Entry Date": "entry_date",
    "Server Expiration Date": "server_expiration",
    "Human Expiration Date": "human_expiration",
    "Protein": "protein_name",
    "Organism": "organism",
    "Residues": "residues",
    "Method": "method",
}
# Where the page stops describing the target and starts dumping sequence/template.
_BODY_STOP = ("Sequence:", "Template:", "Ligand:")


@dataclass(frozen=True)
class TargetPage:
    """Structured view of one CASP target page."""

    name: str
    fields: dict[str, str] = field(default_factory=dict)
    additional_information: str = ""
    ligand_smiles: tuple[str, ...] = ()
    text: str = ""

    @property
    def is_valid(self) -> bool:
        """True when the page actually describes the requested target.

        An unknown target name does NOT 404 — the CGI answers 200 with the empty
        page shell, whose form defaults parse into confident-looking nonsense
        ("Is protein multimer?: No", "Method: X-RAY"). The rendered ``Target``
        field is the only reliable proof the page is about the target we asked
        for.
        """
        return self.fields.get("target_id", "").strip().upper() == self.name.upper()

    @property
    def is_multimer(self) -> bool:
        return self.fields.get("is_multimer", "").strip().lower().startswith("y")

    @property
    def mentions_conformations(self) -> bool:
        """True when the page asks for multiple conformations (ensemble target)."""
        return "conformation" in self.additional_information.lower()

    def as_markdown(self) -> str:
        """Render the modelling-relevant parts for a research prompt."""
        lines = [f"# CASP17 target page — {self.name}", ""]
        for label, key in _FIELDS.items():
            if val := self.fields.get(key):
                lines.append(f"- **{label}**: {val}")
        if self.ligand_smiles:
            lines.append(f"- **Ligand SMILES**: {', '.join(self.ligand_smiles)}")
        lines += ["", "## Additional Information (verbatim)", ""]
        lines.append(self.additional_information or "_(none given on the page)_")
        return "\n".join(lines) + "\n"


def fetch_target_page_html(
    name: str,
    *,
    timeout: float = 30.0,
    attempts: int = 3,
    backoff: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Return the raw target-page HTML, retrying with a widening timeout."""
    url = TARGET_PAGE_URL.format(name=name)
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "casp17-watch/1.0"}
            )
            with urllib.request.urlopen(req, timeout=timeout * (2**attempt)) as resp:
                return str(resp.read().decode("utf-8", errors="replace"))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            if attempt + 1 < attempts:
                sleep(backoff * (2**attempt))
    raise RuntimeError(
        f"target page fetch failed for {name} after {attempts} attempts: "
        f"{type(last).__name__}: {last}"
    ) from last


def page_to_text(page_html: str) -> list[str]:
    """Flatten the page to non-empty text lines."""
    body = _SCRIPT_RE.sub(" ", page_html)
    text = html.unescape(_TAG_RE.sub("\n", body))
    return [_WS_RE.sub(" ", line).strip() for line in text.splitlines() if line.strip()]


def parse_target_page(page_html: str, *, name: str) -> TargetPage:
    """Parse the target page into labelled fields plus the free-text block."""
    lines = page_to_text(page_html)
    fields: dict[str, str] = {}
    additional: list[str] = []
    smiles: list[str] = []

    for i, line in enumerate(lines):
        label = line.rstrip(":").strip()
        if label in _FIELDS and _FIELDS[label] not in fields:
            # The value is the next line; a label immediately followed by another
            # label means the page left that field blank.
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if nxt.rstrip(":").strip() not in _FIELDS:
                fields[_FIELDS[label]] = nxt
        if line.startswith("Ligand:") and (val := line.split(":", 1)[1].strip()):
            smiles.append(val)
        if label == "Additional Information":
            for follow in lines[i + 1 :]:
                if follow.rstrip(":").strip() in _FIELDS or follow.startswith(
                    _BODY_STOP
                ):
                    break
                additional.append(follow)

    return TargetPage(
        name=name,
        fields=fields,
        additional_information=" ".join(additional).strip(),
        ligand_smiles=tuple(smiles),
        text="\n".join(lines),
    )


def fetch_target_page(name: str, **kwargs: object) -> TargetPage:
    """Fetch and parse the target page for ``name``.

    Raises when the server returns the empty page shell for an unknown target,
    so callers never mistake form defaults for real target metadata.
    """
    raw = fetch_target_page_html(name, **kwargs)  # type: ignore[arg-type]
    page = parse_target_page(raw, name=name)
    if not page.is_valid:
        raise ValueError(
            f"target page for {name} does not describe that target "
            f"(rendered Target field: {page.fields.get('target_id')!r}) — "
            "the CGI returns 200 with an empty shell for unknown names"
        )
    return page
