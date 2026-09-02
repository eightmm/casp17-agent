"""Build the (pdb_id, chain_id, ccd_code, resolution) index by querying RCSB.

Two API hops:
1. RCSB Search API (POST search/v2/query) — list every X-ray/cryo-EM entry that
   has at least one deposited non-polymer instance. Returns entry IDs only.
2. RCSB Data API (POST graphql) — for each batch of 100 entries, retrieve
   polymer chain IDs, non-polymer CCD codes, and resolution.

The result is a TSV that ``scripts/build_ligand_db.py`` ingests.

Simplification (intentional): we associate every non-polymer CCD in an entry
with every polymer chain in the same entry. That over-includes some pairs (a
ligand bound only to chain A is also written as bound to chain B), but Lane B's
``mcs_ratio >= 0.4`` filter is the real gate downstream. Recovering true
chain-level binding would need a separate ``ligand interactions`` API pass and
costs ~5x more calls; we'll add that when retrospective evaluation shows it
matters.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
USER_AGENT = "casp17-own/0.1 (research; contact via repo)"


def _post_json(url: str, payload: dict, *, timeout: float = 60.0) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def fetch_holo_entry_ids() -> list[str]:
    """Return every experimental entry id that has at least one nonpolymer instance."""
    payload = {
        "query": {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "operator": "greater",
                "attribute": "rcsb_entry_info.deposited_nonpolymer_entity_instance_count",
                "value": 0,
            },
        },
        "request_options": {
            "return_all_hits": True,
            "results_content_type": ["experimental"],
            "results_verbosity": "compact",
        },
        "return_type": "entry",
    }
    data = _post_json(SEARCH_URL, payload, timeout=120.0)
    ids = data.get("result_set") or []
    if not isinstance(ids, list):
        raise RuntimeError(f"Unexpected RCSB Search payload shape: {type(ids)}")
    return [str(x) for x in ids]


_ENTRY_GRAPHQL = """
query Entries($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_entry_info {
      resolution_combined
    }
    pdbx_database_status {
      recvd_initial_deposition_date
    }
    polymer_entities {
      rcsb_polymer_entity_container_identifiers {
        auth_asym_ids
      }
    }
    nonpolymer_entities {
      pdbx_entity_nonpoly {
        comp_id
      }
    }
  }
}
"""


def fetch_entry_details(
    entry_ids: list[str], *, batch_size: int = 100, sleep_s: float = 0.05
) -> Iterator[tuple[str, list[str], list[str], float | None, str | None]]:
    """Yield (entry_id, chain_ids, comp_ids, resolution, deposit_date) per entry."""
    for start in range(0, len(entry_ids), batch_size):
        batch = entry_ids[start : start + batch_size]
        for attempt in range(3):
            try:
                resp = _post_json(
                    GRAPHQL_URL,
                    {"query": _ENTRY_GRAPHQL, "variables": {"ids": batch}},
                    timeout=90.0,
                )
                break
            except (urllib.error.URLError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(2.0)
        entries = (resp.get("data") or {}).get("entries") or []
        for entry in entries:
            if not entry:
                continue
            entry_id = entry["rcsb_id"]
            res_combined = (entry.get("rcsb_entry_info") or {}).get("resolution_combined")
            resolution: float | None = None
            if isinstance(res_combined, list) and res_combined:
                try:
                    resolution = float(res_combined[0])
                except (TypeError, ValueError):
                    resolution = None
            deposit = (entry.get("pdbx_database_status") or {}).get("recvd_initial_deposition_date")
            chain_ids: list[str] = []
            for pent in entry.get("polymer_entities") or []:
                ids = (pent.get("rcsb_polymer_entity_container_identifiers") or {}).get(
                    "auth_asym_ids"
                ) or []
                chain_ids.extend(ids)
            chain_ids = sorted(set(chain_ids))
            comp_ids: list[str] = []
            for nent in entry.get("nonpolymer_entities") or []:
                comp = (nent.get("pdbx_entity_nonpoly") or {}).get("comp_id")
                if comp:
                    comp_ids.append(comp)
            comp_ids = sorted(set(comp_ids))
            yield entry_id, chain_ids, comp_ids, resolution, deposit
        if sleep_s:
            time.sleep(sleep_s)


def write_tsv(rows: Iterable[tuple[str, str, str, float | None, str | None]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        fh.write("pdb_id\tchain_id\tccd_code\tresolution\tr_free\trelease_date\n")
        for pdb_id, chain_id, ccd, resolution, deposit in rows:
            res = f"{resolution:.2f}" if resolution is not None else ""
            date = deposit or ""
            fh.write(f"{pdb_id}\t{chain_id}\t{ccd}\t{res}\t\t{date}\n")
            n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/templates/_raw/pdb_ligand.tsv"),
        help="output TSV path",
    )
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None, help="cap entries (debugging)")
    parser.add_argument(
        "--cached-entry-list",
        type=Path,
        help="optional pre-saved holo entry id JSON list (skip Search API)",
    )
    args = parser.parse_args(argv)

    if args.cached_entry_list and args.cached_entry_list.is_file():
        entry_ids = json.loads(args.cached_entry_list.read_text(encoding="utf-8"))
        print(f"[idx] loaded {len(entry_ids)} entry ids from cache")
    else:
        print("[idx] querying RCSB Search API for holo entries...")
        entry_ids = fetch_holo_entry_ids()
        print(f"[idx] {len(entry_ids)} holo entries")
        if args.cached_entry_list:
            args.cached_entry_list.parent.mkdir(parents=True, exist_ok=True)
            args.cached_entry_list.write_text(json.dumps(entry_ids), encoding="utf-8")
            print(f"[idx] cached entry id list -> {args.cached_entry_list}")

    if args.limit is not None:
        entry_ids = entry_ids[: args.limit]
        print(f"[idx] limited to {len(entry_ids)} entries")

    rows: list[tuple[str, str, str, float | None, str | None]] = []
    started = time.time()
    n_entries = 0
    for entry_id, chain_ids, comp_ids, resolution, deposit in fetch_entry_details(
        entry_ids, batch_size=args.batch_size
    ):
        n_entries += 1
        for ch in chain_ids:
            for ccd in comp_ids:
                rows.append((entry_id, ch, ccd, resolution, deposit))
        if n_entries % 5000 == 0:
            elapsed = time.time() - started
            rate = n_entries / max(elapsed, 0.01)
            eta = (len(entry_ids) - n_entries) / max(rate, 0.01)
            print(
                f"[idx] {n_entries}/{len(entry_ids)} entries  "
                f"{len(rows)} rows  rate={rate:.1f}/s  eta={eta/60:.1f}m"
            )

    n_written = write_tsv(rows, args.out)
    print(f"[idx] wrote {n_written} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
