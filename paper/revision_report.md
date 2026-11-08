# Revision report: `paper/manuscript.tex`

Outputs 2–5 of the editing brief. Output 1 is `paper/manuscript.tex`. It compiles with pdflatex with no errors. The only warnings are 11 undefined citations, because `IISE-Trans.bib` is not in the repository.

## Output 2. Word counts (running text)

The count covers Sections 1–7 only. It excludes tables, captions, figures (tikz), display equations, the abstract, the appendices, LaTeX comments and `\todo{...}` placeholders. Inline math counts as one word. The same script counted both versions.

| Section | Words before | Words after | % change |
|---|---:|---:|---:|
| 1 Introduction | 771 | 477 | −38.1 |
| 2 Literature review | 0 | 358 | new (was empty) |
| 3 Methodology | 2,286 | 1,689 | −26.1 |
| 4 Numerical study | 917 | 932 | +1.6 |
| 5 Results | 1,440 | 1,169 | −18.8 |
| 6 Discussion | 74 | 421 | +469 |
| 7 Conclusion | 0 | 161 | new (was empty) |
| **Total** | **5,488** | **5,207** | **−5.1** |

The `\todo` placeholders add another 392 words: Lit 158, Method 32, Numerical 46, Results 35, Discussion 93, Conclusion 28.

The changes by section mostly reflect text that moved:
- Introduction → §2: the review of optimization and simulation.
- old §4.2 results → §5.1.
- §5 interpretation → §6.
- §3 formulas → Appendices A and C (stopping rule, choice probabilities, replication allocation, calibration, lead-time rules).

## Output 3. Term list

Counts are from the manuscript body. They exclude LaTeX comments, the abstract (fixed) and the `\todo` after the abstract, which quotes it.

| Term | Where defined | Where used (sections) | Variants found and replaced (count) | Variants kept with another meaning (count) |
|---|---|---|---|---|
| structural visibility; then "visibility" | §1 | 1, 2.1, 2.3, 3.1, 4.2, 5.2–5.4, 6, 7, App. E | none found | none. "the number of mapped products" in the definition is the glossary's own wording (1) |
| observed subnetwork | §3.1 (symbols §3.2) | 3, 4.2, 5.1, 6.1, 7, App. A, E | observed network (2), observed part (3), "visible" in figure/approach text (1) | visible part/portion (4), only in the fixed abstract |
| hidden part | §3.1 | 3.1, 3.3, 4.2, 5.1, 7 | unobserved part (2), unobserved ones (1), "the others are hidden" (1) | — |
| newly visible suppliers | §3.1 | 3.1, 3.4, 4.2, 5.2, 5.3, 6, App. C | suppliers that become visible later (2). In the generator, new supplier(s)/new-supplier (13) became "supplier not yet in the network" / "added supplier", including Fig. 2, Table A1 and Appendix D | — |
| generated networks / network generation | §3.1 | 3–7, App. A, C, E | Plausible networks (Fig. 1 label, 3), plausible network (1), plausible products (1), realizations (1), "plausible surrounding contexts" (1) | — |
| disruption impact | §3.1 (the fixed RQ in §1 is the only earlier use) | 1 (RQ), 3, 4.2, 5.2, 5.3, 6, 7, App. B, E | exposure, meaning impact (Panasonic, 1); "is exposed" (1); vulnerabilities/vulnerable (2); "performance impacts" (Fig. 1, 1); "critical impact" (2) | risk (2: "risk-exposure analysis", "conditional value at risk", cited methods); exposure (3: "risk-exposure analysis" 1, the feature "demand exposure" $e_s$ 2) |
| benchmark | §4.2 | 4.2, 5, 6, 7 | "Simulation of/Simulating the observed subnetwork" (3); "structural reference" (1) | "simulates its observed subnetwork alone" (2): the definition in §4.2 and §3.4, which comes before the definition |
| surrogate without generated networks | §4.2 | 4.2, 5.2, 5.4 | "the two surrogates" (1); "without generated networks" as shorthand (1) | "surrogate (model)" for the proposed approach's own model (kept, 30 mentions of "surrogate" outside that term) |
| load rule | §4.2 | 4.2, 5.2, 5.3, 6.1 | none found | — |
| critical suppliers | §4.2 | 4.2, 5, 6, 7 | high-impact / vulnerable suppliers (2); "critical set" (1); "criticality" (2: Fig. 1 label, approach text); old §2.3 heading (1) | — |
| most critical | — | 5, 6, 7 | none found | — |
| regret | §4.2 | 4.2, 5.2–5.4, 6.2, App. E | "residual gap" / "the gap arises" (2); "unprotected impact" (1); "leaves … of the critical impact unprotected" (2); losses (3: production, disruption, opportunity loss) removed | error (20: rank, relative and feature-percentile error, plus "errors around the selection boundary" in §2.2); gap (9: research gaps in §2) |
| replication | §3.4 | 3.4, 4.2, App. B, C, E | paired runs (2), paired replications (1), "replications per scenario" (3, now "replications") | sample(s) (41: draws of k products, and random samples of suppliers in the audit and calibration); "run" kept for computational cost |
| top set (not in glossary) | §3.4 ("the M suppliers with the highest current scores") | 3.4, 4.2, App. C, E | "top-M set" (1) | — |
| observed products (not in glossary) | §3.1 | 3–7 | mapped products (19) | — |
| observed suppliers (not in glossary) | §3.1 | 3–7, App. C | visible suppliers (outside abstract: 0) | — |
| concentrated suppliers (not in glossary) | §4.2 | 4.2, 5.2, 6.1 | "Suppliers concentrated in the mapped products" (Table 4 header) | — |
| disputed suppliers (not in glossary) | §4.2 | 4.2, 5.2 | "Suppliers most disputed between the methods" (Table 4 header) | — |
| main setting (not in glossary) | §4.2 | 4.2, 5.5 | main run (3) | — |
| size of the observed products (not in glossary) | §4.2 | 4.2, 5.4, 6.2 | "size of the mapped products" (in the mapped-products count) | — |
| stopping size (not in glossary) | §3.3.3 | 5.1, App. A, E | — | — |

Renamed symbols (on top of the renamings you listed):
- `q` (top-set share) → ζ
- `b_m` (backup) → `s^b_m`
- `G_m(t)` → `H_m(t)`
- `D_c` → `J_c`
- `\hat\mu_p` → `\hat o_p`
- `z` → `z_{0.99}`
- replication index `r` → ℓ
- `\widehat q` → `\widehat Q`
- `q_h^+` → `Ω_h`
- the disrupted supplier `s'` → `s^d`, because `s'` is also used as a summation index
- `π_c(n)` → `π_c(n_c)`
- `\hat r_q, \hat p_q, \hat\mu_L, \hat\sigma_L` now carry `c`
- `K` → `K_m` in Table D6

Removed because they were never used again: `V`, `E` in `G=(V,E)`, the sourcing-policy symbol Π, and μ_s.

## Output 4. Problems found but not fixed (all marked `\todo{...}` in the text)

1. **Fixed abstract:** it uses glossary variants ("visible portion", "visible part" ×3, "plausible networks", "suppliers that become visible later", "visible suppliers/products"). It also says the surrogate predicts "most impacts … rather than simulating each one", which implies a saving in simulation effort that §5.5 does not support. The keyword "data farming" is not used in the text. Marked after the abstract.
2. **§2 Literature review:** the content of all three subsections, support for every gap, and a citation for the claim that control theory, Bayesian networks and machine learning are "less intuitive" are missing. Examples of studies that select disrupted suppliers by hand are also needed. Seven `\todo`s.
3. **§3.4:** the meaning of "item" (used in §5.5: "accepted for 67% of the items") is undefined. "Development samples" (where τ is set, and where the audit runs) are undefined.
4. **§4.2:** you noted that the load rule needs a citation. The concentrated suppliers are defined against the full network, which conflicts with "Neither group uses the ground truth".
5. **§5.2, overstated claims:**
   - "most accurate method at every k": at k=40 the surrogate without generated networks also reaches 0.92, with no significant difference.
   - "less accurate by about 0.01 at k=35 and 40": Table 5 shows 0.92 vs 0.94 at k=40.
6. **§6.2:** the previous §5.4 promised "strategies for choosing the products to map" in the Discussion, which was empty. Managerial guidance (actions, acceptable regret level) and links to the literature need your input.
7. **§7:** further limitations and directions need your input.
8. **Appendix A:** `c^max`, the placeholder for lead-time censoring, is not defined anywhere.
9. **Broken reference in the old text:** `Section~\ref{sec:observed}` had no label. It was removed; the groups are now defined in §4.2.
10. **Undefined macros in the old text:** `\genValCoverageMin/Max`, `\dataHOverallMin/Max`, `\dataHAllSuppliers`, `\dataMouser*` and `\dataLT*` were undefined because the `\input` of the number files was commented out. The preamble now loads `report/numbers.tex` and `report/generation/numbers_generation.tex` if they exist, and otherwise prints a `\todo`. The `\todo{date}` in Appendix D was replaced by `\dataMouserFirst` (2026-10-19).
11. **Bibliography:** `IISE-Trans.bib` is not in the repository, so none of the 10 cited keys could be checked.
12. **Other notes:**
    - The blind version printed the template title. It now prints the fixed title.
    - The AI-use statement appears twice: once in blue at the top and once at the end.
    - `R^2` in Appendix D uses the letter R, which also stands for the number of networks.
    - The broken sentence "demonstrated practical value …" (no subject) was joined to its subject in §2.3.

## Output 5. Final check

1. **Glossary variants.** Searched the whole file: text, captions, labels, legends, table headers, notes and appendices. Outside the abstract and its quoting `\todo`, the only matches are the kept other-meaning uses in Output 3: risk 2, exposure 3, error 20, gap 9, sample 41, "mapped products" 1 (in the glossary definition), and "simulates its observed subnetwork alone" 2. All other counts are zero.
2. **Definitions.** Each glossary term has one defining sentence, in its "Define in" section (the defining use is in `\emph`). No term is used before its definition. The one exception is "disruption impact" in the fixed research question (§1), as allowed. The literature review uses plain words ("networks built from that map", "suppliers whose outage would strongly affect operations").
3. **No new terms in Results, Discussion or Conclusion.** The only math in Results is k, R, P* and p-values, all defined earlier. "Items" and "development samples" appear in §5.5 but are introduced in §3.4; their meaning is still a `\todo` (Output 4, item 3).
4. **Notation table (Appendix E).** A script checked every math token in the body against the table, and every table symbol against the body. There are no unmatched symbols. The only operator not listed is NB (the negative binomial). `c^max` is listed with a `\todo`.
5. **References and macros.** All 170 `\ref`s resolve; the compile shows no undefined references and no duplicate labels. Four labels are not referenced (harmless). Every number macro has a `\todo` fallback.
