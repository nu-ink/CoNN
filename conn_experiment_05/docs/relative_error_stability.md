# CONN-005-002-A: relative functional error policy

## Policy freeze and mathematical review

Policy 1 and functional/threshold measurement schema 2 are frozen here before final
corrected baseline execution. The selected screen is

    tau_ref = 64 * eps64 * max(m,n) * ||A||F * ||X||F

Epsilon is obtained from Torch; unit roundoff u=eps64/2. A and X have compatible
units, so tau_ref has the same output units as ||AX||F. Positive uniform rescaling
of either operand scales both reference and tolerance equally in exact arithmetic.
There is no absolute magnitude floor that would reject a well-conditioned 1e-100 I.

For conventional multiplication with inner dimension n and round-to-nearest arithmetic,
the standard reference is |fl(AX)-AX| <= gamma_n |A||X|,
gamma_n=nu/(1-nu). Consequently the Frobenius error bound is at most
gamma_n ||A||F ||X||F, under its arithmetic assumptions and without range exceptions.
See [Higham's matrix multiplication analysis](https://nhigham.com/2022/09/13/what-is-fast-matrix-multiplication/).
This source supports the arithmetic reference, not our chosen safety multiplier.

The selected screen exceeds that norm-product arithmetic bound by approximately
128*max(m,n)/n. It is deliberately conservative: it also screens outputs sensitive
to normwise perturbations of generated operators and SVD-derived directions. It is
not a rigorous bound on those direction perturbations. In a nearly null or degenerate
subspace, a backward-stable SVD need not select identical right singular vectors.
Arithmetic error for fixed supplied A/X and uncertainty in which X was supplied are
different issues. No particular backend, threading, or SVD cause has been established
for the user's historical Ubuntu discrepancy.

Alternatives considered: gamma_n*||abs(A)@abs(X)||F is a sharper, input-sensitive
arithmetic bound but does not cover source/direction generation uncertainty; gamma_n
times the norm product uses n rather than max(m,n) but has the same limitation.
A fixed absolute floor would break scaling invariance. A task-specific weak-signal
model could support a different future policy, but is not silently substituted here.

Before implementation, the unchanged 92-case fixture grid was screened at multipliers
1,8,32,64,128. Counts (positive near-zero / positive defined) were respectively
180/3980, 191/3969, 194/3966, 194/3966, 194/3966. Each had 552 measured zero-reference
and 184 empty populations. This sensitivity audit evaluates conservatism; it is not
an optimization to obtain exactly seven exclusions. The selected 64 margin was assessed
against dimensions, scaling, and weak signals independently of those seven anomalies.

## Contract

All original absolute errors and finite raw ratios are preserved. Each record includes
the measured reference norm, input/operator Frobenius norms, tolerance, eligibility,
schema version, and fingerprints of actual inputs and computed output arrays.

| Status | Raw ratio | Validated ratio | Relative eligibility |
| --- | --- | --- | --- |
| defined: R>tau | E/R | E/R | true |
| near_zero_reference: 0<R<=tau | E/R | null | false |
| zero_reference_exact: R=E=0 | null | null | false |
| zero_reference_nonzero_error: R=0,E>0 | null | null | false |
| empty_population | null | null | false |

The inclusive boundary is tested with adjacent representable values. Exact-zero
labels describe measured outputs, not a proof of mathematical zero. Absolute zero
error remains evidence of exact measured absolute recovery. Schema 1's zero-valued
relative convention at exact zero is retired only for functional measurements;
matrix-level relative Frobenius semantics are unchanged. JSON uses null; CSV uses
empty fields. No output rounding is introduced.

## Weak signals and numerical range

diag(1,1e-16) evaluated on e2 is full rank in exact arithmetic and has a genuine
nonzero output, but this normwise screen marks it near-zero. A diagonal multiplication
can compute that small output accurately. The classification therefore means uncertain
under the selected global perturbation scale, not proven information loss or proven
inaccuracy of that multiplication. Raw and absolute measurements remain visible.

Ordinary norms are retained to preserve existing measurements. A scaled norm fallback
is used only when a direct norm overflows or underflows for a finite nonzero array.
Tolerance products use exponent decomposition to avoid avoidable intermediate range
loss. Nonfinite matrix products, differences, norms, or unrepresentable nonzero
tolerances/ratios raise FloatingPointError and cannot become successful zero records.
Underflow inside individual matrix-product terms cannot in general be inferred from
the rounded output; no all-range correctness guarantee is made. Subnormal arithmetic
can violate the usual relative-error model and is explicitly outside that guarantee.

## Thresholds and migration

Only `relative_error_eligible=true` rows may qualify. Groups report eligible/excluded,
near-zero, zero, and empty counts, plus met/not_met/no_eligible_measurements. No eligible
rows means no minimum rank or byte count. Rank-dependent population and sampled-rank
disclosures remain in force. An undefined relative ratio is not an absolute failure.

The comparison utility reads schema 1 without inventing reference norms or input
fingerprints. It distinguishes expected migration differences from preservation failures,
and writes every changed threshold decision to threshold_differences.csv. Historical
artifacts are never upgraded in place. Source identity differences are explicit.

The seven reported M04_64x32 ranks 2,3,6,8,16,24,30 are validation controls, not production
exceptions. Corrections are generic across shapes, scales, and populations. Backend-level
causation remains unresolved; fingerprint diagnostics aid future localization but do
not reconstruct missing historical intermediates.
