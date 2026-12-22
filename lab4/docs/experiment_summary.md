# Experiment 4 experiment summary

## Objective and constraints

Each independent sample maps `168 × 6` schedule features to 96 future oil-temperature values. The first 72 rows are already-effective schedule history, and row `72+j` corresponds to future hour `j`. Input contains no historical oil temperature. All test predictions must use only the corresponding sample and training-derived parameters.

## Fixed validation

- Training samples: 13,673
- Fixed holdout: 2,200 samples, split seed 2026
- Development training samples: 11,473
- Primary metric: overall MAE over all forecast positions

## Main optimization history

| Stage | Method | Best validation MAE |
|---|---|---:|
| Direct baseline | Multi-output ridge on flattened input | 1.841265 |
| Physical nonlinear ridge | Mode decoding, squares and convective interactions | 1.134745 |
| Shared-state regression | Causal exponential summaries across eight half-lives | 1.063866 |
| Early TCN ensemble | TCN with multiple widths and thermodynamic drivers | 0.652338 |
| Context ensemble | Causal/centered TCNs and multiple seeds | 0.633315 |
| Single-state thermal head | Recurrent heat state plus local residual | 0.630278 |
| Centered multi-thermal ensemble | Four learned heat-inertia states | 0.625602 |
| Causal multi-thermal ensemble | Four/eight states, global pooling and expanded drivers | 0.619455 |

## Breakthrough analysis

Ordinary TCN learns a finite temporal convolution kernel but combines fast disturbances, medium heat accumulation, and slow residual heat in one representation. The multi-state thermal head instead maintains:

- an equilibrium temperature for each state;
- a state- and input-dependent decay coefficient;
- a recurrent hidden temperature for each time scale;
- a separate local TCN residual prediction.

Four-state validation MAE fell below 0.634 for a single model, and later eight-state blending reached 0.628719 for the best single model. The final ten-model fusion reached 0.619455.

## Nested weight validation

For 40 repeated random half-splits:

- one half estimates non-negative ensemble weights;
- the other half evaluates the resulting ensemble;
- the multi-state system beat the previous strong system in **40/40** splits;
- mean unseen-half MAE improved from 0.630276 to 0.619457.

This confirms that the improvement is not an artifact of fitting weights to the complete holdout set.

## Final residuals

- Overall MAE: 0.619455
- Within-sample dynamic MAE: 0.579809
- MAE after oracle sample-offset correction: 0.575884
- Sample-level residual offset standard deviation: 0.290449

The remaining gap to 0.60 is dominated by sample-level hidden state not directly observed in the 168 plan rows. Several attempted corrections, including offset stacking, dynamic horizon/mode gates, and ordinary centered residual TCNs, did not generalize.

## Rejected or low-impact methods

| Method | Observation |
|---|---|
| GRU and BiGRU | Lower single-model accuracy; small early ensemble contribution |
| Convolutional Transformer | Independent errors but weak standalone MAE |
| Trajectory-difference loss | Improved training signal but negligible final gain |
| Dynamic horizon/mode ensemble weights | Nested gain below `6e-6` |
| Sample-offset meta correction | Lost in all 30 nested splits |
| Ordinary centered-residual TCN | Nearly no learnable improvement |

The experiment therefore moved from generic sequence capacity toward physically structured recurrent thermal states, which provided the largest late-stage improvement.

