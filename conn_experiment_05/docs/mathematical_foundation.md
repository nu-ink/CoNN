# Mathematical foundation

Let A be a nonempty finite real m by n matrix and p=min(m,n). All calculations use
CPU float64. Reduced SVD yields A=U diag(s) Vh, with p singular values in descending
order. The retained approximation is Ak=Uk diag(sk) Vhk for an integer 0<=k<=p.
At k=0, empty factors decode to the all-zero matrix of the recorded shape.

## Established baseline and scope

The Eckart-Young-Mirsky result makes truncated SVD an optimal rank-at-most-k
approximation in Frobenius and spectral norms:

    ||A-Ak||F^2 = sum(s[i]^2 for i>=k)
    ||A-Ak||2   = s[k] if k<p else 0

Indices above are zero-based. At full retention the theoretical truncation error is
zero, while measured reconstruction may have rounding error. This established result
is the reference, not a novelty claim. See the [Netlib numerical-linear-algebra reference](https://netlib.org/lapack/lawnspdf/lawn299.pdf).

Retained spectral energy is sum(sk^2)/sum(s^2). The evaluator scales by s[0] before
the energy ratio to avoid unnecessary squared-magnitude overflow. For the zero matrix,
this fraction is undefined, not evidence of 100% information retention.

## Three recovery categories

Structural recovery reports original and reconstructed numerical ranks, requested k,
signed rank difference (reconstructed minus original), and reconstructed/original rank.
Both operators use the same absolute threshold:

    rank_tol = 8 * float64_eps * max(m,n) * sigma1(A)
    rank = number of singular values strictly greater than rank_tol

At a zero original this threshold is zero and the rank ratio is undefined. Numerical
rank depends on precision and tolerance; it is neither exact algebraic rank nor
information content. The 8 multiplier gives a declared conservative diagnostic margin
over the usual dimension-scaled roundoff estimate, not a universal rank definition.

Numerical recovery measures Frobenius, relative Frobenius, and spectral error separately.
Identity-validation absolute tolerance is

    64 * float64_eps * max(m,n) * ||A||F

This dimension/magnitude-scaled roundoff allowance is fixed before execution. It is
zero for the exactly zero operator; baseline zero reconstruction must then be exact.
The multiplier accommodates the multiple SVD/product/norm operations in these small
fixtures. It is an engineering check, not a rigorous worst-case error bound. Tests
also check analytical values and relative errors at scales 1e-100, 1, and 1e100.
No guarantee is made for arbitrary magnitudes near float64 overflow/underflow.

Functional recovery defines f(x)=Ax. Inputs are columns of X. Per-input absolute
error is ||Ax-Akx||2. Aggregate relative error is ||AX-AkX||F/||AX||F.
For functional measurement schema 2, every zero-reference relative ratio is undefined,
including exact absolute recovery. This explicitly replaces schema 1's zero-valued
0/0 convention for functional metrics; matrix-level relative Frobenius semantics are
unchanged. Positive references at or below tau_ref=64*eps64*max(m,n)*||A||F*||X||F
retain a raw ratio but no validated ratio. Only references strictly above tau_ref are
eligible for relative thresholds. An empty population is unevaluated and never qualifies.
See [the policy review](relative_error_stability.md) for arithmetic bounds, weak-signal
limitations, numerical range handling, and the distinction between a screening policy
and a proof of zero information.

For standard-basis X=I, aggregate relative functional error equals relative Frobenius
error. For unit-norm inputs, sup ||(A-Ak)x||2 = ||A-Ak||2. These equalities do not
provide independent scientific confirmation. Recovery on a restricted subspace does
not imply recovery on arbitrary inputs.

## Non-identifiability and SVD ambiguity

diag(4,1) and diag(4,2) have the same rank-one collapsed operator diag(4,0).
One explicitly shared retained state therefore cannot identify both originals.
diag(4,99) restores rank but has Frobenius errors 98 and 97 against those originals.
This distinguishes restoring rank from recovering original information.

SVD signs can change together in corresponding U/Vh components. Repeated singular
values permit rotations within a singular subspace and nonunique truncated operators
when the truncation boundary splits that subspace. Tests compare analytical residuals,
operators where uniquely identified, and invariants. They do not demand identical factors
across platforms. Direction-specific diagnostics at degenerate boundaries can vary.

## Storage and minima

Dense payload is 8mn bytes. Standard retained factor payload is 8k(m+n+1) bytes.
The actual representation also includes canonical metadata and explicit framing.
Negative storage savings are valid observations. These counts are neither entropy
estimates nor theoretical minimum-information bounds. No compute-cost claim is made.

A threshold minimum is limited to this encoding, fixture, evaluated input population,
and enumerated ranks. Exhaustive rank enumeration is not a search over all possible
encodings. Singular directions derived from the source are evaluation information,
and never decoder side information.
