# Retained-state contract, version 1

`encode(matrix, retained_rank)` accepts a finite nonempty 2D strided CPU float64
tensor and a Python integer k in [0,min(m,n)]. Booleans are not integer ranks.
The encoder calls `torch.linalg.svd(matrix, full_matrices=False)` except at rank zero,
where no factorization is necessary. It retains independent contiguous cloned slices:

| Field | Content |
| --- | --- |
| u | m by k CPU float64 tensor |
| s | k nonnegative, descending float64 singular values |
| vh | k by n CPU float64 tensor |
| original_shape | positive integer pair (m,n) |
| retained_rank | integer k |
| dtype | literal `float64` |
| format_version | integer 1 |

The original tensor, residual, discarded factors, source fixture ID, source seed,
and generating recipe are absent. No cache or original reference is retained.
Shapes and backing-storage sizes are validated. Factors have no autograd graph,
storage offset, padding, or discarded backing storage, and own separate storage.

`decode(state)` validates again and returns `(state.u * state.s) @ state.vh`.
It accepts no original, input probes, fixture family, or configuration. It calls no
fixture/evaluation code and performs no lookup. The Python module is not an adversarial
sandbox: isolation means this documented data/API boundary and implementation, not a
claim that arbitrary Python code cannot inspect other process memory.

The dataclass is frozen but PyTorch tensor contents remain mutable. Caller mutation
can change reconstruction; nonfinite or inconsistent content is rejected at consumption.
Do not mutate state concurrently. Validation does not certify orthogonality or that
externally constructed factors actually came from an SVD. Factors define the decoded
operator; SVD correctness is verified separately against analytical controls.

## Portable serialization

No pickle or `torch.load` is used. Serialization is exactly:

1. Eight ASCII bytes `CONNSVD1`.
2. Eight-byte unsigned little-endian canonical-metadata byte length.
3. UTF-8 JSON with sorted keys, separators `,` and `:`, no whitespace/NaN.
4. U, s, Vh in that order, row-major, IEEE float64 little-endian values.

Canonical JSON has exactly `dtype`, `format_version`, `original_shape`, and
`retained_rank`; dimensions determine factor lengths. Deserialization rejects unknown
fields, unsupported metadata, truncated/trailing payload, and invalid factors, then
creates owned CPU float64 tensors. The format contains no regeneration identifier.

## Budget interpretation

`total_retained_bytes` = factor payload + canonical metadata + additional retained
information (zero). `serialized_bytes` adds the 16-byte framing. Storage percentages
use total representation bytes against dense tensor payload and are labeled accordingly.
An additional serialized reduction compares equivalent formats: dense payload plus
canonical shape/dtype/version JSON and the same 16-byte framing. It does not compare
an SVD archive to an unframed original without disclosing the difference.

The budget excludes Python object/allocator overhead, evaluator state, research tables,
and figures; these are not decoder inputs. The runner serializes each state in memory
to measure its exact encoded size, but does not persist every retained factor file.
Metadata overhead is present even at k=0. Scalar count measures float entries only;
integer and string metadata is fully counted in metadata bytes.

Tests delete and garbage-collect the source matrix, verify storage independence, and
decode serialized state in a fresh Python process that imports only the codec. Equivalent
SVD sign conventions are tested without treating byte identity as a platform invariant.
