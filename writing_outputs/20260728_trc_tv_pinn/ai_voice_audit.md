# AI-voice audit (Part III) — main_trc_en.md

Date: 2026-07-28  
Skill: scientific-paper-writer

## Checks performed

| Pattern class | Action |
|---------------|--------|
| Persuasion adverbs (notably / importantly / surprisingly / …) | Softened via automated strip of leading forms |
| Contribution bullet list in Introduction | Rewritten as continuous prose |
| Conclusion bullet “near-term work” | Rewritten as prose paragraphs |
| Abstract length | 214 words (≤250) |
| Highlights | Separate file; each bullet ≤85 characters |
| Fabricated citations | No new refs invented; Liu2024 / Xie2025 DOI verified; Wang[12] flagged for author confirm |
| Numbers | Locked to project results (5.09%, 38.47%, Grid table, etc.) |
| Active voice | Preferred in Intro/Discussion; Methods retain algorithmic passive where procedural |

## Residual risks (author review)

1. Manuscript still contains markdown tables and algorithm blocks (acceptable for draft; convert carefully for elsarticle).
2. Related Work retains “Gap relative to this paper” subheads — fine for draft, optional soften for final.
3. Word count ~8.8k slightly above informal 8k compression target — trim Related Work / experimental roadmap paragraph if EM complains.
4. Confirm reference [12] DOI before submission (`sources/search_log.md`).
5. Replace placeholder author block / ORCID / CRediT before upload.

## Verdict

Package is ready for **advisor review / English polish**, not yet camera-ready EM upload (needs author metadata, graphical abstract image, and optional LaTeX conversion).
