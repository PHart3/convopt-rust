# Verified Semidefinite Programming in Rust

This branch contains a [Verus](https://github.com/verus-lang/verus) verification of the SDP solver on the [`main` branch](https://github.com/PHart3/convopt-rust/tree/main). Verus checks the solver's routines against their mathematical specifications, from the linear algebra up to the reported residuals.

## Relation to `main`

Both branches run the same solver. They share the algorithm, the data representations, the tolerances, and the `f64` arithmetic. The bugs that verification exposed have been fixed on `main` as well.

The code here differs in two ways. It carries specifications, loop invariants, and proofs, and it rewrites constructs that Verus does not support without changing the computation. For example, iterator chains became index loops, `panic!` became a trusted `abort`, and long functions were split into helpers that follow the proof structure. `VERIFICATION_PROGRESS.md` lists every such rewrite.

## How it was built

We guided Claude (Fable 5.1) to generate the entire verification, overseeing the work, refining the design specifications, and curating the output. The process ran on these files:

- `CLAUDE.md`: the project instructions, covering what to prove, the floating-point model, the trusted-base policy, and the workflow rules.
- `prompt.txt`, `run.sh`: the prompt for a single run and the script that launches it. Each run proves the next layers whose dependencies are done, checking each with Verus and `cargo`.
- `DAG.md`: the proof layers, their dependencies, and their status. Claude drafted it in its first run, and we reviewed it before any proofs began.
- `VERIFICATION_PROGRESS.md`: the state passed between runs, including layer status, verified-function counts, and open issues.
- `TRUSTED_BASE.md`: every trusted item, with its justification.
- `EXPOSED_BUGS.md`: bugs the verification uncovered in the original code, written for human review.
- `VERUS_AUDIT_GAPS.md`: Codex's audit of an early version. It found two places where the specifications claimed less than intended. Claude has since closed both, and closing the first exposed a bug in the dual solve.
- `ADDITIONAL_PROOFS.md`: five further statements relating the standard form and its residuals to feasibility of the user's problem, posed and proved by Claude after the main layers.
- `END_TO_END_SOUNDNESS.md`: the handoff that Claude worked from in a final run to state the solver's guarantee on the user's problem.

## What is proved

Basic floating-point operations are modeled as exact real arithmetic. Under this model, Verus proves the following.

- **Conversion.** The solver's standard form encodes the user's problem faithfully. Feasible points of the user's problem lift to feasible points of the standard form with the same objective value.
- **Linear algebra.** The constraint operator and its adjoint, Gaussian elimination, the `LDL^T` factorization, the triangular solvers, and the PSD check all meet their specifications.
- **Eigensolvers.** Both Jacobi variants share one verified rotation and return `A = Q B Q^T` with `Q^T Q = I`. The cached variant selects the intended pivot, and the cyclic variant visits every pair exactly once per sweep.
- **Iteration.** Starting from the initial point, each step applies the specified Wen–Goldfarb–Yin update. The returned solution is one of the iterates produced this way.
- **Residuals.** The reported primal infeasibility, dual infeasibility, and duality gap are exactly the KKT residuals of the returned iterate, whose dual slack is positive semidefinite.
- **Returned solution.** The verified entry point `sdpad_verified` states its guarantee on the user's problem. Every equality residual and every LMI residual at the returned solution is bounded by the reported primal infeasibility, scaled by `1 + ||b||` and, with constraint reduction, by a data-dependent constant. The reported value is the objective at the solution. After termination with accuracy or stagnation, every LMI slack satisfies the PSD check's bound up to its LMI residual, and with accuracy the primal infeasibility is below the tolerance.

Convergence and floating-point error are outside the scope of this verification. The guarantees cover normal returns, not runs that abort on a failed numerical check.

## Trusted base

The trusted base consists of the exact-real model, a few contracts for standard library functions, and wrappers for `f64` negation and `panic!`, which Verus rejects. All of it lives in `src/trusted.rs`, and `TRUSTED_BASE.md` documents each item. The rest of the code is fully proved. It declares no axioms, contracts, or `external_body` functions and calls no `assume` or `admit`.

## Repository layout

- `src/lin_alg/`: the executable linear algebra (`matrix.rs`, `sym_matrix.rs`, `jacobi.rs`, `comparison.rs`), alongside `*_spec.rs` files of definitions and lemmas.
- `src/sdp.rs`, `src/sdp_altdir.rs`: the problem conversion and the solver, with their proofs.
- `src/sdp_spec.rs`, `src/sdpad_spec.rs`, `src/feas_spec.rs`: specifications of the standard form, the iteration, and the feasibility correspondence.
- `src/trusted.rs`, `src/real_spec.rs`: the trusted model and supporting lemmas about real arithmetic.
- `src/sdp_tests.rs`, `src/main.rs`: the runtime tests and example runner.

The Markdown files at the root are described under [How it was built](#how-it-was-built).

**Note:** If you only want the verified Jacobi eigensolver, look at [`src/lin_alg/jacobi.rs`](src/lin_alg/jacobi.rs). It contains both pivoting variants (`jacobi_eigen_cach` and `jacobi_eigen_cyc`) along with the wrappers `poseigendecomp` and `negeigendecomp`. Their specifications and lemmas are in `jacobi_spec.rs`, `eigen_spec.rs`, and `spectral_spec.rs` in the same directory. The module also depends on the `SymMatrix` type from `sym_matrix.rs`, on the trusted model in `src/trusted.rs`, and on the real-arithmetic lemmas in `src/real_spec.rs`. Because these files import much of the rest of `src/lin_alg/`, the simplest way to reuse the eigensolver is to copy that whole directory along with `src/trusted.rs` and `src/real_spec.rs`.

## Checking the proofs

With Verus 0.2026.08.23 installed, run from the repository root:

```bash
verus src/lib.rs --crate-type=lib --edition=2024 -V no-solver-version-check
```

The final option skips an exact version check. The Z3 binary used here reports `4.16.0` with a build hash, and Verus expects just `4.16.0`.

On our personal Ubuntu, the last full Verus run took under 15 seconds, reporting 1043 verified items and 0 errors.

The solver still builds and runs as ordinary Rust:

```bash
cargo run
cargo test
```

## License

This project is licensed under the Mozilla Public License 2.0. See [LICENSE](LICENSE.txt) for details.
