# Phase 7.10A-R2: Canonical Float32 Gate Semantics

## Status

**Phase 7.10A-R2 passed.** The complete Target V2 cache contains 360,000 train and 40,000
validation observations. Full validation and audit covered all 6,000,000 observation-primitive
groups. Every selected target passes the canonical Quality Gate and `P_gate_violation=0` for both
splits.

Target V2 can now be frozen for the first formal experiment. Fresh Flow V2 training is the
recommended next phase, but no Flow training or Phase 8 work was performed here.

## Canonical Predicate

Generation, cache validation, and audit now call the same shared predicate:

```python
eps = tensor(1e-6, dtype=J_AERO.dtype, device=J_AERO.device)
quality_threshold = J_AERO + eps
qualified = J_target <= quality_threshold
```

The fixed epsilon is unchanged. There is no adaptive tolerance, relative tolerance, `nextafter`,
extra margin, or doubled tolerance. The change only eliminates the previous mismatch between the
teacher's float32 addition/comparison and the audit's float64 subtraction/comparison.

`P_strict_worse` and `float64(J_target)-float64(J_AERO)` remain diagnostics. They do not define
teacher legality. Hard acceptance uses only the canonical predicate and
`P_gate_violation = sum(w_j where canonical predicate is false)`.

## Boundary Samples

Both historical boundary samples reproduce the teacher's original acceptance:

| Field | Sample A | Sample B |
| --- | ---: | ---: |
| Train index | 1524 | 233525 |
| Sample ID | `895b2a6341e77415a8971e04` | `ed3a75252753c91a617d5d12` |
| Primitive / target slot | 5 / 4 | 6 / 1 |
| J_AERO | 2.17521071434021 | 0.9654003977775574 |
| J_target | 2.1752116680145264 | 0.9654014110565186 |
| float32 epsilon representation | 9.999999974752427e-7 | 9.999999974752427e-7 |
| Canonical quality threshold | 2.1752116680145264 | 0.9654014110565186 |
| Stored float64 delta | 9.5367431640625e-7 | 1.0132789611816406e-6 |
| Canonical gate margin | 0 | 0 |
| Canonical qualified | true | true |
| P_strict_worse | 0.0977858230471611 | 0.31521764397621155 |
| P_gate_violation | 0 | 0 |

Sample B explains the previous R hard stop: its stored-value float64 delta is slightly above the
decimal epsilon, while its target is exactly equal to the threshold produced by the teacher's
float32 addition. The previous audit applied a different predicate and incorrectly rejected a
target the teacher had legally qualified.

## Implementation And Compatibility

- `policy/flow_targets_v2.py` owns `quality_threshold` and `is_quality_qualified`; selection and
  cache validation call these helpers directly.
- `data_process/build_flow_targets_v2_full.py` imports those same function objects for generation
  enforcement and audit. There is no duplicate hard qualification expression.
- `J_expected` is computed from stored float32 weights and costs using float32 accumulation.
- Resume evaluates a complete model batch whenever that batch contains missing cache entries, so
  a partial boundary batch retains the original batch=32 AERO forward path.
- The old selector SHA256 was first validated, then migrated to the stable generation-semantics
  identity `target-v2-canonical-float32-quality-gate-v1`.
- Current generation fingerprint:
  `879777bbe216ba7986fde9bd62118afdccf34b4b6fe0caaa6fe4f9435bd1db53`.
- Manifest SHA256:
  `bee742d48159e9314a5b0bc62c9bde710276b7363582168dde7593b737cbc63b`.

All 233,525 caches present at the R stop were validated before skip and were not overwritten. A
32-observation boundary resume generated index 233525 with the exact historical batch=32 values;
the final full resume validated 233,536 caches and generated the remaining 126,464 train caches.

## Full Generation

| Split | Observations | Generated in final resume | Validated/skipped | Wall time | Cache bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 360,000 | 126,464 | 233,536 | 2,869.82 s | 3,360,460,131 |
| Val | 40,000 | 40,000 | 0 | 786.14 s | 373,821,002 |

The train timing includes validation of the existing cache. New validation generation sustained
50.88 observations/s and 195,385 proposals/s. CUDA was unavailable, so generation ran on CPU.
There are exactly 400,000 cache files and no temporary files.

## Overall Audit

| Metric | Train | Val |
| --- | ---: | ---: |
| Observations / primitive groups | 360,000 / 5,400,000 | 40,000 / 600,000 |
| Mean J_AERO | 2.283205 | 2.294832 |
| Mean J_best | 1.995586 | 2.005062 |
| Mean J_expected | 2.081117 | 2.091227 |
| Mean / median expected gain | 0.202087 / 0.050415 | 0.203604 / 0.050605 |
| Canonical J_expected qualified | 100.000% | 100.000% |
| Mean / max P_gate_violation | 0 / 0 | 0 / 0 |
| Mean / max P_strict_worse | 7.181e-6 / 1.0 | 6.624e-6 / 1.0 |
| Mean / median N_eff | 3.364826 / 1.999465 | 3.370811 / 1.999512 |
| Mean entropy (nats) | 0.886671 | 0.888715 |
| Mean max weight | 0.601446 | 0.600960 |
| Weighted / unweighted diversity (m) | 0.744659 / 0.958721 | 0.743937 / 0.957359 |
| R>=2 | 56.035% | 56.081% |
| Fallback | 29.730% | 29.673% |
| Mean qualified proposals | 8.378952 | 8.437803 |

The total strict-worse probability mass across all groups is 38.7762 train and 3.9747 val, but
all of it is canonical in-gate mass. `P_gate_violation` is exactly zero. Twenty train groups and
two val groups have a tiny negative float32 expected gain; the minima are `-7.153e-7` and
`-5.960e-7`, and every expected value remains within its canonical threshold.

## Float Diagnostics

| Selected-target statistic | Train | Val |
| --- | ---: | ---: |
| Count | 19,640,793 | 2,188,052 |
| Stored float64 delta mean | -0.347020 | -0.348776 |
| Stored float64 delta min | -13.892369 | -10.466244 |
| Stored float64 delta max | 1.013278961e-6 | 9.536743164e-7 |
| Canonical gate margin mean | 0.347021 | 0.348777 |
| Canonical gate margin min | 0 | 0 |
| Canonical gate margin max | 13.892371 | 10.466245 |

The zero minimum gate margin is expected for targets exactly on a representable float32
threshold. It is not a violation.

## Environment Audit

Environment IDs are 0=cave, 1=forest, 2=pillar, and 3=wall.

| Split / env | J_AERO | J_best | J_expected | Gain | P_gate | N_eff | Weighted div. | R>=2 | Fallback |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train / cave | 2.7530 | 2.4128 | 2.5049 | 0.2481 | 0 | 3.1516 | 0.7216 | 53.11% | 32.06% |
| Train / forest | 2.7086 | 2.4526 | 2.5263 | 0.1823 | 0 | 2.7202 | 0.5637 | 43.28% | 41.96% |
| Train / pillar | 1.6810 | 1.3689 | 1.4719 | 0.2091 | 0 | 4.3556 | 1.0350 | 72.71% | 15.32% |
| Train / wall | 1.9901 | 1.7481 | 1.8214 | 0.1688 | 0 | 3.2319 | 0.6583 | 55.03% | 29.59% |
| Val / cave | 2.7720 | 2.4303 | 2.5236 | 0.2484 | 0 | 3.1720 | 0.7240 | 53.42% | 31.82% |
| Val / forest | 2.7061 | 2.4454 | 2.5204 | 0.1857 | 0 | 2.7402 | 0.5677 | 43.64% | 41.62% |
| Val / pillar | 1.6900 | 1.3803 | 1.4827 | 0.2073 | 0 | 4.3455 | 1.0241 | 72.42% | 15.54% |
| Val / wall | 2.0113 | 1.7642 | 1.8382 | 0.1731 | 0 | 3.2255 | 0.6599 | 54.85% | 29.71% |

Every environment has positive expected gain and zero gate-violation mass. Forest remains the
least multimodal environment and has the highest fallback rate; pillar has the largest N_eff and
diversity.

## Scene Audit

All 40 train and 40 validation environment-scene strata were audited. Every scene has
`max_P_gate_violation=0`.

| Diagnostic | Train | Val |
| --- | --- | --- |
| Lowest mean gain | wall/6: 0.159539 | wall/6: 0.154669 |
| Highest mean gain | cave/7: 0.265909 | cave/7: 0.282283 |
| Highest fallback | forest/8: 43.668% | forest/8: 44.000% |
| Lowest R>=2 | forest/8: 41.332% | forest/8: 40.880% |

The complete per-scene tables are stored in the machine-readable audit rather than duplicated in
this report.

## R And Qualified-Proposal Distributions

| Distribution | Train groups | Val groups |
| --- | ---: | ---: |
| R=1 | 2,374,104 | 263,517 |
| R=2 | 493,257 | 54,361 |
| R=3-4 | 623,059 | 68,965 |
| R=5-8 | 1,909,580 | 213,157 |
| Q=0 | 1,605,439 | 178,035 |
| Q=1 | 768,665 | 85,482 |
| Q=2 | 493,257 | 54,361 |
| Q=3-4 | 623,059 | 68,965 |
| Q=5-8 | 654,576 | 72,711 |
| Q>=9 | 1,255,004 | 140,446 |

The median R and median qualified count are both 2 in both splits. Fallback counts equal Q=0
counts exactly.

## Source Distribution

| Source metric | Train aero / anchor / Sobol / fallback | Val aero / anchor / Sobol / fallback |
| --- | --- | --- |
| Selected-count ratio | 63.113% / 11.159% / 17.554% / 8.174% | 63.358% / 11.030% / 17.475% / 8.137% |
| Probability mass | 54.532% / 5.946% / 9.792% / 29.730% | 54.724% / 5.867% / 9.736% / 29.673% |

Best proposal sources are aero-centered 82.887%, anchor-centered 6.439%, and Sobol 10.674% for
train; validation is 83.104%, 6.332%, and 10.564%.

## Scale-Up Comparison

Compared with the Phase 7.9 stratified scale-up audit, the full cache is consistent:

- mean expected gain: train `+0.00109`, val `-0.01686`;
- mean N_eff: train `+0.00014`, val `+0.08043`;
- weighted diversity: train `+0.00868 m`, val `+0.00819 m`;
- R>=2: train `-0.232` points, val `+2.047` points;
- fallback: train `+0.817` points, val `-2.694` points.

The nonzero strict-worse diagnostic is newly visible only because the full audit contains
float32 boundary cases and retains this metric. It does not indicate a canonical gate failure.

## Final Decision

Target V2 passes the final teacher acceptance:

- complete 360,000/40,000 cache and unique manifest coverage;
- all schemas, identities, fingerprints, and cache values valid;
- `P_gate_violation=0` overall, by environment, and by scene;
- positive mean expected gain for every environment and every scene;
- nontrivial multimodal support and diversity;
- V1, debug V2, and scale-up V2 protected cache fingerprints unchanged.

**Freeze Target V2** with M=256, 25/25/50 proposal sources, float32 epsilon=1e-6 canonical
Quality Gate, R_max=8, alpha=0.2, temperature=0.5, uniform_mix=0.2, current fallback, checkpoint,
and SafetyCost. Do not revisit the boundary policy for the first paper experiment.

**Recommend Fresh Flow V2 training next:** pretrained AERO representation + newly initialized
Flow Head + the frozen full Target V2 cache. Do not continue from the V1 Flow checkpoint.

Machine-readable audit:
`outputs/flow_phase7_10A/phase7_10A_R2_audit.json`. The older
`hard_failure_latest.json` records the superseded R audit-semantics mismatch and is not the R2
acceptance result.

No Flow training, Phase 8 work, git commit, or git push was performed.
