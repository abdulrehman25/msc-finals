# Response to MDPI Proof Comments — futureinternet-4513482

Dear Editor,

Thank you for the proof and the layout-stage checks. Below we reply to every highlighted comment in the proof, in order of appearance, followed by the two general points raised in your email (table citation order; software versions). All changes are made directly in the attached, revised `futureinternet-4513482-send to proof.tex`, which recompiles cleanly to 28 pages with no errors, no undefined references, and table citations now in strict numerical order (1 through 10).

---

### 1. Title (differs from susy.mdpi.com)

The title in this proof, "Hybrid Content- and Session-Based Anomaly Detection for Web Server Logs," is the correct, final title. If susy.mdpi.com's record differs, please update it to match this proof.

### 2. Author names and affiliations

We found and corrected a real error here: the affiliation block (`\address[1]`) had an email address (`b01654699@studentmail.uws.ac.uk`) appended that does not match the corresponding author's actual student ID or the email already listed in the correspondence line (`b01753459@studentmail.uws.ac.uk`). We removed the incorrect appended email; the correspondence line already carries the correct emails for both corresponding authors (A.R. and M.H.) and needed no change. Author names (Abdul Rehman, Mouhammad Nouman, Muhsin Hassanu) are correct as listed.

One item we cannot verify ourselves and flag for the corresponding author to confirm before final publication: co-author Mouhammad Nouman is currently listed under the same single affiliation (`[1]`, University of the West of Scotland) as the other two authors. We do not have independent confirmation of his current institutional affiliation and defer to the author team on whether this is correct.

### 3. Equipment/software statement (general note on Section 1)

This is a computational study with no laboratory equipment, so the manufacturer/location clause does not apply. The software-version clause is addressed at the specific point software is introduced (Implementation and Reproducibility, see Item 9 below) rather than in the Introduction.

### 4. Italics on "normal" (and the linked instance later in the manuscript)

Removed, per your suggested house style. This also covers the paired instance later in Section 6 ("model generalisation" / "threshold generalisation"), where we replaced the italics with quotation marks instead, since those two terms are being explicitly named and contrasted and benefit from some visual marking; plain italics were not essential there either.

### 5. Table 1 caption / added table rule lines

Acknowledged; no objection to the added `\midrule` lines between rows for clarity, and we understand table position/size may still shift in production.

### 6. Equation check (Section 4.6)

Checked directly: there is exactly one numbered equation in the manuscript (the fusion formula, Equation (1)); no duplicates. Its variables ($w_c$, $w_s$, $s_c$, $s_s$) match the main text's usage exactly, including later uses in Section 5.3 ($w_c = w_s = 0.5$, $w_c = 1$, etc.) — all italic math mode throughout, consistent format.

### 7. Bold formatting on "Self-calibrated thresholding" / "Cross-dataset threshold transfer"

Kept. These are the two named methodological terms compared throughout the Results and Discussion sections, and the bold at their first definition helps readers locate the definition on re-reading.

### 8. Table 8 cited before Table 4 (numerical order / crosses a level-1 heading)

Fixed. The sentence in Section 4.9 (Materials and Methods) that named Table 8 by number before it had been introduced — and before Section 5 (Results) even began — has been reworded to describe the evaluation-set-size point without citing the table number, and instead points the reader to "the baseline-comparison table in Section 5.5" in prose. The substantive content (that classical baselines and our own branches are evaluated on differently sized samples) is unchanged; only the premature numbered citation was removed.

### 9. PyTorch / scikit-learn / GitHub version numbers

Added. The Implementation and Reproducibility section now states: Python v3.11, PyTorch v2.13, scikit-learn v1.9 — the exact versions used to produce every result in the paper, taken directly from the environment the analysis was run in. For "GitHub," we clarified this refers to a repository hosting service rather than versioned research software, and added an access-date citation (`https://github.com`, accessed 17 September 2026) per your equipment/software instruction's fallback rule for items without a version number.

### 10 & 11. "Note:" italics removed (two instances)

Confirmed; the revision is correct as made.

### 12. Special (monospace) font on script filenames

Confirmed keep. `scripts/bootstrap_ci.py` and the other script filenames are kept in `\texttt{}` throughout, consistent with standard convention for literal filenames.

### 13. Figure 1 caption / figure size and colour note

Acknowledged. Figure 1 is a simple two-colour grouped bar chart (original vs. corrected model) with values labelled directly on the bars; there is no special colour coding or symbol requiring additional caption explanation.

### 14. Table 9 cited before Table 5 (numerical order)

Fixed. The Table 4 footnote referenced "Table 9" by number before Tables 5–8 had been introduced. Reworded to "the same 2000-resample bootstrap procedure used for the AUC intervals reported later in this section," which conveys the same information without an out-of-order numbered citation. Table 9 is still fully described in its own right when it appears in Section 5.5.

### 15. Bold formatting on Table 6's best-result values (0.98, 0.121, 1.000, 0.000)

Kept. These bolded values are the row where every metric reaches its best value (full session weight), and the accompanying text explicitly makes this claim ("the best AUC and the best F1 are both still reached only at full session weight"), so the bold directly supports a specific textual claim rather than being decorative.

### 16. Subsection heading duplicated with Table 8's caption

Fixed by rewording the table caption (the subsection heading, "Comparison with Classical Baselines," is the more fundamental anchor and was left unchanged). Table 8's caption is now "Content and fused branch AUC and FPR against Random Forest, Isolation Forest, and One-Class SVM," which is also more specific about what the table actually contains.

### 17. Data Availability Statement content differs from an earlier PDF on file

Confirmed: the text in this proof is the correct, final, intended version. It reflects our most recent revision (a commitment to deposit the codebase, per-request scores, and trained models in a public GitHub repository archived via Zenodo upon acceptance), which was added after an earlier draft you may have on file. Please keep the version in this proof.

### 18. Acknowledgments — consent confirmation

We have left the acknowledgment text as written (thanking the University of the West of Scotland and "their supervisors" generically, without naming any individual beyond the co-authors, who consent by virtue of co-authorship). We cannot independently confirm third-party consent on the corresponding author's behalf; the corresponding author will confirm this directly before final publication.

### 19. Nedelkoski et al. (2020) reference DOI (arXiv vs. published version)

Corrected. We cited the published IEEE ICDM proceedings paper (pp. 1196–1201), so the DOI should point to that version, not the arXiv preprint. We verified the correct DOI via CrossRef (`10.1109/ICDM50108.2020.00148`, resolving to "Self-Attentive Classification-Based Anomaly Detection in Unstructured Logs," Nedelkoski, Bogatinovski, Acker, Cardoso, Kao, ICDM 2020 — matches exactly) and replaced the arXiv DOI with it.

### 20. Kingma and Welling (2014) reference DOI ("same as below")

Kept as-is. Unlike the Nedelkoski reference, this paper was published at ICLR 2014, a venue that did not assign formal proceedings DOIs for that year; the arXiv preprint (`arXiv:1312.6114`) is the standard, canonical, and correct citable identifier for this paper, so no change was needed here.

---

## The two points from your email, addressed directly

**1. Table citations in numerical order, none crossing a level-1 heading.** Both violations (Items 8 and 14 above — Table 8 cited in Section 4, before Section 5 began, and Table 9 cited before Table 5) are fixed. We verified programmatically that every table's first citation in the revised `.tex` now appears in strict numerical order: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10.

**2. Software version numbers.** Added directly in the Implementation and Reproducibility section (Item 9 above): Python v3.11, PyTorch v2.13, scikit-learn v1.9.

---

All changes are implemented directly in the attached `futureinternet-4513482-send to proof.tex`, which we have recompiled and verified (28 pages, no LaTeX errors, no undefined references). One outstanding, non-editorial item remains for the corresponding author to personally confirm before this goes to final publication: Mouhammad Nouman's affiliation listing (Item 2) and the acknowledgment consent (Item 18) — both are factual/consent questions about real people that we address honestly rather than assume.

Thank you again for the thorough production-stage check.
