# One-step multimodal policy toy — protocol fixed before the main run

Question: can the project's one-step generative parameterization express three
valid solutions, and are those modes retained during subsequent task optimization?

This is a **2-D mechanism experiment**, not a UAV benchmark or a comparison with
an independently implemented original MeanFlow. No new entropy mechanism is added.
The scoring network and vision/primitive/physical parts are deliberately absent.

## Design

- Three equal-weight Gaussian target modes: (-0.60,-0.40), (0.60,-0.40), (0,0.65),
  isotropic standard deviation 0.10. The same target samples are accessible to
  distribution-only and joint training.
- A 64-wide, three-layer SiLU MLP with time embedding and zero output initialization.
  Its 2-D output follows the project's `g=z-u` / fixed-b=0 convention.
- Copy the MFI mathematical expression, target stop-gradient, target clipping
  [-5,5], adaptive power .2 and epsilon 1e-4 from `loss/meanflow_loss.py`.
  A test compares both loss and every parameter gradient against that actual function.
- Time grid N=50; MFI weight .5; Adam learning rate 3e-4; batch=128; K_train=K_eval=8.
- CPU, one thread, deterministic Torch operations; seeds **0,1,2**. No seed selection.
- First train MFI for 6,000 updates. This tests whether modes are learned at all.
- Fork the exact same warmed-up weights into distribution-only, task-only and joint
  continuations. Fresh Adam for every branch. Each branch receives 4,000 updates.
  Branch optimizer reset is deliberate and identical, not an accidental resume difference.
- Two pre-specified task scenarios: **equal** minima and **unequal** minima with
  offsets [0,.03,.06]. The latter favours mode 1; losing lower-quality modes there
  is not automatically an optimization failure. All three remain acceptable solutions
  under the same geometric validity definition.
- Task cost is a smooth soft minimum of squared distances to the three centers plus
  scenario offsets, temperature .035, shifted by .035*log(3).
- Task aggregation uses detached softmin weights over each K=8 group at temperature
  .2, mirroring the project's trajectory aggregation principle. There is no learned
  selector; min-cost selection is an explicitly labelled analytical oracle diagnostic.

## Evaluation and displays

- Evaluate every 200 updates on **4,096** generated actions: 512 independent K=8
  groups, always one forward per group (batched for throughput). This is not K=4096.
- Evaluation noise is fixed across checkpoints and methods within each seed;
  held-out target reference and training RNGs are independent.
- An action is valid only if within radius .18 of a target center. A mode is covered
  if at least 2% of **all** samples fall inside its valid neighborhood. Far samples
  do not count simply because a center is nearest.
- Report all three mode masses, coverage (0..3), valid fraction, mean cost,
  K-oracle cost, at-least-one-valid probability, and sliced W1 to the original target.
  Sliced W1 diagnoses distribution fit, not task optimality after adaptation.
- Keep the original target reference validity: a Gaussian has tails outside the
  accepted radius, so perfect target matching need not yield 100% valid samples.
- Preset plot snapshots: 0%,25%,50%,100% of each phase. The overview uses seed 0
  selected in advance; individual seed panels and seed-aggregate curves are retained.
- Samples outside fixed axes are counted and disclosed; never silently filter them.
- Absence of mode collapse is an admissible result and will be reported. Do not tune
  losses or seeds after looking at the figures to manufacture a preferred outcome.

## References and boundary

- Local source: `../loss/meanflow_loss.py`, `../loss/aero_flow_loss.py`.
- Visualization inspiration: https://github.com/HiccupRL/Generative-Policy-Toy
- Training-evolution inspiration: QVPO, NeurIPS 2024, Figure 2:
  https://papers.nips.cc/paper_files/paper/2024/file/6111371a868af8dcfba0f96ad9e25ae3-Paper-Conference.pdf
- New implementation; no external repository code is vendored or executed.
- Toy outcome alone cannot establish UAV safety, closed-loop generalization, or
  novelty relative to MeanFlow/MeanFlowQL.
