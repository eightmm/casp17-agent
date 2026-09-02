# Scientific run: 20260714-ligand-series-strategy-v1

**Question:** Which of CASP17 L01 and L02 should receive the first structure-guided docking smoke test, and what pre-registered panel can falsify its chemistry prior before a full screen?
**Review:** passed

## Plan

- **completed:** Verify accepted ligand inputs, provenance, chemistry strata, and deterministic panels.
- **completed:** Inspect experimental receptor states, exact L02-to-8RBL mapping, and release dates.
- **completed:** Select the receptor-calibration planning route and record the missing specifications that block any docking run.
- **completed:** Record the docking gates and explicitly stop before resource-consuming docking or submission.
- **completed:** Review claims, artifact traceability, and interpretation boundaries after corrections.

## Claims

- **C1-library-panel-boundary:** The accepted libraries support deterministic small-panel selection, but their full panel records have no task codes and are not LG-submission-ready. — evidence: library\_audit.json, report.md
- **C2-l02-structure-state:** CASP L02 target C253 maps exactly to deposited 8RBL CSO268 after CSO-to-Cys normalization used only for sequence identity; 8RBL contains SAH and is the primary observed state, while 8RAQ CYS268+SAM is sensitivity-only. — evidence: l02\_target\_to\_8rbl\_mapping.tsv, l02\_mapping\_summary.json, receptor\_audit.json, evidence.json, report.md
- **C3-pre-entry-structure-eligibility:** All four experimental structures used for strategy selection were released before the saved CASP target entry date. — evidence: release\_audit.json, target\_l01\_official.html, target\_l02\_official.html, pdb\_8WEM\_metadata.json, pdb\_9XVH\_metadata.json, pdb\_8RAQ\_metadata.json, pdb\_8RBL\_metadata.json
- **C4-provisional-strategy:** No immediate ligand-docking screen or calibration run is selected. L02 is prioritized only for observed-state calibration-protocol specification, while L01 remains blocked on metal-aware evaluation; this is not a docking result, binding claim, or ligandability conclusion. — evidence: plan.md, report.md, result.json, receptor\_audit.json

## Visual results

No raster image artifacts recorded.

## Files

- [plan.md](plan.md) — approved-plan; SHA-256 `74fd3321f23e202117372b8717aefb93a99095222184b74af256052fe9f5ee71`
- [report.md](report.md) — research-report; SHA-256 `b01a709956cb3367e54c2c87e260dc2f79393c7301590df43f59e077b349111d`
- [library\_audit.json](library_audit.json) — analysis-result; SHA-256 `0038c06c430075b9d8a4db75b0f3e4038baa57b3ec471651e1fee00f8847af97`
- [receptor\_audit.json](receptor_audit.json) — analysis-result; SHA-256 `ec12f7af0b6771a54f2fac835c5836a18350cecfb36228e6f3e9d4ed05e08edc`
- [release\_audit.json](release_audit.json) — release-audit; SHA-256 `cf23bf0f5dd22e46462938f60f513ce46698f1a537ccbd06cfc52bd433528fb2`
- [l02\_target\_to\_8rbl\_mapping.tsv](l02_target_to_8rbl_mapping.tsv) — sequence-mapping; SHA-256 `1485a54ff5ab57df1079d141cc7f808bb7f7725b878a6ce79cd2ef82a10e77e8`
- [l02\_mapping\_summary.json](l02_mapping_summary.json) — mapping-summary; SHA-256 `48f3164b992b7073a10dc04b45205f1e370d8c5117c3ca9e570c0968b65a0f59`
- [candidate\_panels.tsv](candidate_panels.tsv) — candidate-panel; SHA-256 `804687e0f572df8533171cdb8efa948bbce3b84d539ed8d7b1602fd233ca5f35`
- [result.json](result.json) — strategy-decision; SHA-256 `7965c0e3a91239ed8c7ade4b2c72a089b4031522d62592aaff9f4132e526947e`
- [evidence.json](evidence.json) — evidence-record; SHA-256 `d652adb2d978e206d0963aad9b325c166ec8c3a7b4d33da20965d46110b725a1`
- [compute-environment.json](compute-environment.json) — compute-environment; SHA-256 `f5ba648d773a75e140865ef6ac459a4ad94edd4509ed1167d7cd5bc228e4c0e4`
- [execution.log](execution.log) — execution-log; SHA-256 `f2fc3a7813c876935b268cc4d1c6d553864f75fb5af45be4bd7da532a0ec4155`
- [verification.md](verification.md) — verification-record; SHA-256 `a5a9849fbdbbe4b6b18f6bd97e6d6f3e21bf61e6987c2369dc235f0f77569bef`
- [review.science.json](review.science.json) — independent-science-review; SHA-256 `6bad404b2e966f4d75722d01ec7d3fceb7db7b89caada99f5fcad8132390ea1a`
- [review.deterministic.final.json](review.deterministic.final.json) — deterministic-artifact-review; SHA-256 `901c63d7d00aa05be77f85b488662475ee888b1ce79414f4d60f515898faa0df`
- [target\_l01\_official.html](target_l01_official.html) — source-snapshot; SHA-256 `fd3a04867979744467615fb024f10c8287610a3813390913a9432a8d14dc1e5c`
- [target\_l02\_official.html](target_l02_official.html) — source-snapshot; SHA-256 `18c6ce806d4bc4a5fe823e63eb4fcd4e8fd883677aa7253666cc6b141087b982`
- [pdb\_8WEM\_metadata.json](pdb_8WEM_metadata.json) — source-snapshot; SHA-256 `6b81d9f832d65dcceb3dac2eecae316fee78361c77ffb9bedf5ce80b6ce92cbe`
- [pdb\_9XVH\_metadata.json](pdb_9XVH_metadata.json) — source-snapshot; SHA-256 `01b045fafab1bb549648ade6cf223bce95cbf9fb76abec8cc7d28372c9387b47`
- [pdb\_8RAQ\_metadata.json](pdb_8RAQ_metadata.json) — source-snapshot; SHA-256 `80bc77a206190ff480d237c586218be64ff490daafa142d53cd6088ac55d04e7`
- [pdb\_8RBL\_metadata.json](pdb_8RBL_metadata.json) — source-snapshot; SHA-256 `c0599041fd8b3c0e1c4c5457a8f4b756da92ac416e0607777fe3ec4b254b8663`

_Generated from `manifest.json`; this index is a derived view, not evidence._
