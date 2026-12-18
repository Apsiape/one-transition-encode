# Changes in version 1.1.0

**What one pressure-type curve can encode**  
Seth Douglas and Nidhal Mghirbi  
[Archive and programs](https://doi.org/10.5281/zenodo.25143431) · First deposited 13 December 2026

## Correction of scope

The abstract of version 1.0.0 overstated the lattice result. It opened with the pressure of one material, suggesting that the paper had constructed a lattice interaction with the stated limiting profiles. No such realization is established here. The earlier title was *What one phase transition can encode*.

The title, abstract, introduction and Table 1 now distinguish three results that do not depend on a lattice pressure construction. Theorems A–C classify and test convex curves. Theorem D gives a two-sided separation for ordered stochastic histories under its update and convergence hypotheses. Theorems E–F concern spin correlations on graphs. Theorem F uses inverse string uniqueness.

## Assumptions and proofs

- Section 7 separates the variational estimate from the conditional applications. Theorem G states three implications for a specified cost. The common assumptions include a single perturbation radius valid at every scale. The quantum scan requires thermal bounds. The classical isotherm also requires field bounds. The ground pressure requires the rectangle formula for the substituted clock. None of those model-specific inputs is proved here.
- The estimates needed for uniform magnetization and for edit energies, lengths and times are stated separately. The adaptive location guarantee requires a short bracket and coarse constants. The finite-box schedule gives eventual accuracy under the relevant lattice assumptions.
- Section 8.3 starts from an abstract curve. It makes the transport, restart and split-cone estimates for the modified noisy program explicit and conditional.
- The definition of a computable scan specifies the point, value and slope needed for tangent subtraction. Theorem C is proved on the curve alone. The graph transform now uses the direct dilation bound on that curve.
- Proposition 9.1 credits [de Leeuw, Moore, Shannon and Shapiro (1956)](https://doi.org/10.1515/9781400882618-010) for the probabilistic computability argument. The proof gives the adaptation to stopping transcripts and error intervals. The discussion of revision distinguishes almost sure convergence from stopping.

## Reproduction

The archive now includes the original `root_change.py` and its recorded output. The unrelated `strips.py` has been removed. Appendix A describes eight primary programs and six additional independent checks. The resistance check uses the included moment record or a fresh run. The numerical tests concern finite instances and do not establish the lattice or noisy-history assumptions.
