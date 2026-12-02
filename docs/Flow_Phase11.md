# AERO Flow Phase 11 Safety-aware CostHead

## Scope

Only `candidate_cost_head` was trained. AERO, Flow, Target V2, YOPOLoss and
SafetyLoss were frozen/read-only. The source is the formal Phase 9 best at
update 27000.

## Objective

`L_total_reg + 0.1 L_total_rank + 0.5 L_components + 0.2 L_safety_rank`.
The safety ranking score includes the predicted safe component and the existing
feasibility penalty, so the deployed total-score formula is unchanged.

## Fixed validation

| Metric | Phase 9 source | Phase 11 best |
| --- | ---: | ---: |
| Mean selection regret | 0.198277 | 0.191955 |
| P90 selection regret | 0.454828 | 0.404152 |
| Mean safety gap vs total oracle | 0.184362 | 0.153451 |
| P90 safety gap vs total oracle | 0.563351 | 0.448442 |
| Pure safety regret | 0.310246 | 0.279336 |
| Better than AERO | 64.00% | 69.00% |

The checkpoint gate never accepts a model whose mean total selection regret is
more than `0.000000` above
the Phase 9 source. If update 0 remains best, the safety refinement did not pass
and closed-loop Flow evaluation must not claim an improved CostHead.
