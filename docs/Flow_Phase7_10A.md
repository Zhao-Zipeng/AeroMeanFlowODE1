# Phase 7.10A: Full Target V2 Cache Generation Hard Stop

## Status

**Phase 7.10A did not complete.** Full generation stopped at the first hard-acceptance violation,
as required by the prompt. Flow was not trained, Phase 8 was not entered, and Target V2,
Quality Gate, SafetyCost, loss, temperature, uniform mix, source ratio, and Flow Head were not
modified.

The failure is a specification-level boundary conflict:

- fixed Quality Gate: `J_proposal <= J_AERO + 1e-6`;
- strict audit definition: `P_worse = sum_{J_target > J_AERO} w_target`;
- hard acceptance: `P_worse = 0`.

The gate can legally admit a target for which `0 < J_target - J_AERO <= 1e-6`. The full dataset
contains such a case.

## A. Complete Manifest

`flow_targets_v2_full/manifest.json` was generated from the existing, unmodified
`YOPODataset` split:

| Split | Observations | Environment count | Scene count |
| --- | ---: | ---: | ---: |
| Train | 360,000 | 4 | 40 environment×scene strata |
| Val | 40,000 | 4 | 40 environment×scene strata |

Every entry records dataset index, sample ID, environment ID/name, scene ID, split-local index,
and relative image path. Train/val sample IDs are unique and disjoint.

- Manifest size: 112,507,688 bytes.
- Manifest SHA256: `bee742d48159e9314a5b0bc62c9bde710276b7363582168dde7593b737cbc63b`.

## B. Cache Count / Size At Stop

| Split | Valid cache files | Compressed bytes |
| --- | ---: | ---: |
| Train | 1,524 | 13,981,628 |
| Val | 0 | 0 |

The process stopped while evaluating the 1,525th train observation. The failing cache was not
written. There are no `.npz.tmp` files, so the atomic-write requirement held. All 1,524 written
files passed V2 schema validation, identity/fingerprint validation, post-write reload, and the
strict hard-condition check before generation advanced.

## C. Generation Throughput

At the last periodic progress record:

- processed: 1,024 / 360,000 train observations;
- generation rate: 50.41 observations/s;
- proposal rate: 193,571 proposals/s;
- device: CPU;
- peak CUDA memory: `null` because CUDA was unavailable.

No final throughput is reported because the run intentionally aborted before its performance
summary could be finalized.

## D. Exact Failure

| Field | Value |
| --- | --- |
| Split / index | train / 1524 |
| Sample ID | `895b2a6341e77415a8971e04` |
| Environment / scene | cave (0) / 0 |
| Local split index | 1524 |
| Image | `cave/0/img_9294.png` |
| Primitive | 5 |
| J_AERO | 2.17521071434021 |
| Selected target cost | 2.1752116680145264 |
| Target minus AERO | **+9.5367431640625e-7** |
| Target weight | 0.0977858230471611 |
| Strict P_worse | **0.0977858230471611** |
| P_beyond_1e-6 | 0 |
| J_expected minus J_AERO | -0.16823984796380387 |
| Qualified proposal count | 11 |

The selected target lies inside the fixed `+1e-6` gate by about `4.63e-8`, so selection is
consistent with the accepted V2 implementation. Its cost is nevertheless strictly greater than
`J_AERO`, which makes strict `P_worse` nonzero. The weighted expected cost remains substantially
better than AERO, but that does not satisfy the explicit `P_worse=0` hard criterion.

## E. Root-Cause Classification

- Cache corruption: **no**. The failing sample was detected before write.
- Cost instability: **no evidence**. Reproduction with the same deterministic observation,
  checkpoint, proposal seed, stable full-scene SafetyCost, and selector produced the same values.
- Target V2 configuration drift: **no**. Metadata locks M=256, 64/64/128 proposals, alpha=0.2,
  temperature=0.5, uniform mix=0.2, R_max=8, and the accepted code/config hashes.
- Quality Gate implementation bug: **no**. The observed target satisfies the configured
  `J_target <= J_AERO + 1e-6` comparison.
- Root cause: **the tolerance-aware gate and tolerance-free P_worse hard criterion are not
  logically equivalent at full-dataset scale**.

Resolving this requires a later explicit decision among changing the gate to strict `<= J_AERO`,
defining `P_worse` relative to `J_AERO + tolerance`, or another approved boundary policy. Every
option changes either the fixed teacher behavior or the requested audit definition, so none was
applied in this phase.

## F-M. Full Audit Sections Unavailable

Overall, environment, scene, R, fallback, N_eff, diversity, source, Phase 7.9 comparison, and
forest-specific **full-dataset** results are intentionally not reported. Only 0.423% of train and
none of validation were generated; presenting partial numbers as a full audit would be invalid.

Forest was not reached because the real dataset index is ordered by environment and the failure
occurred in cave/scene 0. Existing Phase 7.9 forest findings remain unchanged but are not a
substitute for the requested full audit.

## N. Hard Acceptance

**Failed and stopped immediately.** The observed strict `P_worse` is nonzero. Generation was not
resumed after diagnosis.

## O. Fresh Flow V2 Training Recommendation

**Do not start fresh Flow V2 training yet.** The complete cache and full audit do not exist. A
subsequent instruction must first resolve the Quality Gate/P_worse boundary policy; generation
can then safely resume or be regenerated according to that decision.

## Reproducibility And Protection

The initialized `flow_targets_v2_full/metadata.yaml` stores the AERO checkpoint, SafetyCost,
manifest, proposal/selector/config, and full-cache builder hashes. Protected cache fingerprints
after the abort remain identical to their pre-generation values:

| Protected cache | Files | Combined SHA256 |
| --- | ---: | --- |
| V1 | 13 | `6aee07417c92f7884c5e247c042df8b2b27ae3dd53edfecb3cef1eb1f7b71adb` |
| V2 debug | 13 | `bbec5a7f08dcf9ede2cafe2e1fbb5b38113a012ff891dc949ec2321f48365ad6` |
| V2 scale-up | 1,201 | `550e645f9add9277accfe75edfa2ab953a23afc403b04207a59072dd0f12978f` |

Implementation tests passed 9/9, including streaming-audit equivalence and cache identity checks.
Resume behavior was separately exercised on two real observations in `/tmp`: compatible files
were validated and skipped without overwrite.

Machine-readable failure evidence is stored at
`outputs/flow_phase7_10A/phase7_10A_failure.json`.

Stopped at the required Phase 7.10A hard-failure boundary. No git commit or git push was run.
