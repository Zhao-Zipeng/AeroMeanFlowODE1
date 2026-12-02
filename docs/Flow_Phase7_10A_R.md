# Phase 7.10A-R: Tolerance-Aware Acceptance Resolution

## Status

**Phase 7.10A-R hard-stopped during full train cache generation.** The original Phase 7.10A
boundary conflict was resolved as specified, and the original failing sample passed the new
tolerance-aware policy. A later train sample produced a selected target whose cached cost is
strictly more than `J_AERO + 1e-6`; the run therefore stopped immediately under sections 9 and
10 of the Phase 7.10A-R specification.

Flow was not trained, Phase 8 was not entered, and Target V2, SafetyCost, loss, target generation,
Quality Gate, or Flow were not modified.

## A. Specification Conflict

Phase 7.10A combined these rules:

- Quality Gate: `J_target <= J_AERO + 1e-6`;
- strict diagnostic: `P_strict_worse = sum(w_j where J_j > J_AERO)`;
- old hard acceptance: `P_strict_worse = 0`.

A target with `0 < J_target - J_AERO <= 1e-6` is legal under the gate but fails the old hard
acceptance. The original train index 1524 sample is exactly such a case.

## B. Chosen Tolerance-Aware Policy

The audit now keeps all three metrics with fixed `epsilon = 1e-6`:

```text
P_strict_worse            = sum w_j [J_j > J_AERO]
P_within_tolerance_worse  = sum w_j [J_AERO < J_j <= J_AERO + epsilon]
P_beyond_tolerance        = sum w_j [J_j > J_AERO + epsilon]
```

Every audited primitive verifies
`P_strict_worse = P_within_tolerance_worse + P_beyond_tolerance` within `1e-12`.
The hard conditions are now `P_beyond_tolerance = 0`, maximum target delta no greater than
`epsilon`, and `J_expected <= J_AERO + epsilon`. Strict worse mass remains a diagnostic and does
not independently stop generation.

## C. Teacher Generation Remained Unchanged

The accepted teacher configuration remains:

| Parameter | Value |
| --- | --- |
| Proposals | M=256, aero/anchor/Sobol = 64/64/128 |
| Quality Gate | `J_proposal <= J_AERO + 1e-6` |
| Selection | R_max=8, preselect=20, diversity alpha=0.2 |
| Weighting | temperature=0.5, uniform_mix=0.2 |
| Empty gate | singleton deterministic AERO fallback |
| SafetyCost | candidate-independent full-scene V1 |

No teacher code or parameter was changed. Only audit definitions, hard-condition reporting, and
cache compatibility metadata were changed.

## D. Original Failed-Sample Reproduction

The Phase 7.10A sample reproduced as required:

| Field | Value |
| --- | ---: |
| Train index | 1524 |
| Sample ID | `895b2a6341e77415a8971e04` |
| Primitive | 5 |
| J_AERO | 2.17521071434021 |
| J_target | 2.1752116680145264 |
| Delta | 9.5367431640625e-7 |
| P_strict_worse | 0.0977858230471611 |
| P_within_tolerance_worse | 0.0977858230471611 |
| P_beyond_tolerance | 0 |
| J_expected - J_AERO | -0.16823984796380387 |

This sample passes the new tolerance-aware hard acceptance.

## E. Cache Resume Compatibility

Generation identity and audit policy are now separate metadata concepts. The generation
fingerprint includes the Target V2 algorithm, proposal configuration, Quality Gate, selector,
weighting configuration, AERO checkpoint, SafetyCost, dataset split/manifest, and seeds. It does
not include the audit policy or the full builder script hash.

- Generation fingerprint: `9b266c4600b22d6a2d461b8022313a6808d5a57b46cb60d394248b085416858c`.
- Manifest SHA256: `bee742d48159e9314a5b0bc62c9bde710276b7363582168dde7593b737cbc63b`.
- Existing caches were schema-, sample-ID-, observation-fingerprint-, environment-, scene-, and
  generation-fingerprint-validated before being skipped.
- The 1,525 caches present at resume were not overwritten.

## F. Full Generation Result

The requested 360,000 train plus 40,000 validation cache did **not** complete because the fixed
hard condition failed.

| Split | Required | Valid caches at stop | Completion |
| --- | ---: | ---: | ---: |
| Train | 360,000 | 233,525 | 64.87% |
| Val | 40,000 | 0 | 0% |

The train cache contains all observations before index 233525: cave 90,000, forest 90,000, and
pillar 53,525. Compressed train cache payload is 2,153,543,226 bytes. There are no temporary
cache files, and the failing cache was not written.

## G. Overall Audit

A full overall audit is unavailable. Only 233,525 of 400,000 required observations exist, and
validation generation never started. Reporting partial aggregate values as full-dataset results
would be invalid.

## H. Environment Audit

The environment audit is unavailable for the same reason. Cave and forest train caches are
complete, pillar is partial, wall is absent, and every validation environment is absent.

## I. Scene Audit

The scene audit is unavailable. The run stopped in pillar scene 5; later pillar scenes, all wall
scenes, and all validation scenes have no formal full-cache coverage.

## J. Strict Versus Tolerance-Aware Worse Mass

The original boundary sample demonstrates the intended resolution: its nonzero strict worse mass
is entirely within tolerance. The later full-run failure is different:

| Field | Formal batch=32 value |
| --- | ---: |
| Train index | 233525 |
| Sample ID | `ed3a75252753c91a617d5d12` |
| Environment / scene | pillar (2) / 5 |
| Primitive / target slot | 6 / 1 |
| J_AERO | 0.9654003977775574 |
| J_target | 0.9654014110565186 |
| Delta | **1.0132789611816406e-6** |
| Weight | 0.31521764397621155 |
| P_beyond_tolerance | **0.31521764397621155** |

The exact batch=32 values reproduced in an isolated 32-observation run. A single-observation
replay produced `J_AERO=0.9654009342193604`, `J_target=0.9654018878936768`, and delta
`9.5367431640625e-7`, showing float32 batch-path sensitivity at the threshold.

The teacher gate evaluates float32 `J_AERO + 1e-6`. Rounding that sum can admit a float32 target
whose two stored values differ by slightly more than exact decimal `1e-6`. The audit intentionally
did not reinterpret this as within tolerance, because the specification explicitly requires a
hard stop for any cached `J_target > J_AERO + 1e-6` and forbids widening or adapting epsilon.

## K. Target V2 Final Acceptance

**Failed.** The formal batch=32 result has `P_beyond_tolerance > 0` and maximum target delta
greater than `1e-6`. Full generation and full audit therefore cannot be accepted. Machine-readable
evidence is in `outputs/flow_phase7_10A/hard_failure_latest.json`.

The protected inputs remain unchanged:

| Cache | Files | Combined SHA256 |
| --- | ---: | --- |
| V1 | 13 | `6aee07417c92f7884c5e247c042df8b2b27ae3dd53edfecb3cef1eb1f7b71adb` |
| V2 debug | 13 | `bbec5a7f08dcf9ede2cafe2e1fbb5b38113a012ff891dc949ec2321f48365ad6` |
| V2 scale-up | 1,201 | `550e645f9add9277accfe75edfa2ab953a23afc403b04207a59072dd0f12978f` |

## L. Fresh Flow V2 Training Recommendation

**Do not train fresh Flow V2 yet.** The teacher stage cannot be declared complete because the
full cache and audit do not exist and the fixed hard acceptance failed. A subsequent specification
decision must resolve float32 Quality Gate comparison semantics versus exact cached-value audit
semantics. Phase 7.10A-R itself must not make that decision by changing epsilon, adding relative
tolerance, or altering Target V2.

Stopped at the required hard-failure boundary. No Flow training, Phase 8 work, git commit, or git
push was performed.
