# Cover letter draft — Transportation Research Part C

**To:** Editor-in-Chief, Transportation Research Part C: Emerging Technologies  
**Re:** Submission of research paper  
**Title:** Fast quasi-dynamic traffic assignment under time-varying demand using physics-informed neural surrogates  
**Date:** 2026-07-28

Dear Editor,

We submit the enclosed research paper for consideration in Transportation Research Part C: Emerging Technologies. The manuscript develops a quasi-dynamic traffic assignment framework for time-varying OD demand and a physics-informed neural surrogate that supports fast multi-scenario inference.

The emerging-technology contribution is a time-varying PINN surrogate trained on sequential Frank–Wolfe labels with a full-OD node conservation loss. The transportation-system implication is practical: agencies can scan hundreds to thousands of morning-peak OD scenarios without repeatedly solving multi-period UE online. On Sioux Falls, sequential BPR feedback changes mean link flows by 38.47% relative to independent period-wise UE, while the surrogate reaches 5.09% WMAPE at 85.74× speedup. Grid 8×8 and 10×10 experiments extend the scale evidence (22.98% and 21.33% WMAPE; 145.9× and 319.8× speedup). Period- and link-level diagnostics (PDI/LSI) identify post-peak feedback hotspots without detector data.

We believe the work fits TR-C rather than TR-B because the core claim is an emerging neural surrogate technology for transportation planning workflows (scenario analysis / what-if scanning), not solely a new equilibrium algorithm. The manuscript emphasizes transportation outcomes (flow redistribution, corridor hotspots, amortized scenario cost) alongside methodological detail.

All numerical results are produced by our open experiment scripts. A generative-AI disclosure statement is included for English drafting assistance. We confirm that the work is original, not under review elsewhere, and that all authors approve submission.

Suggested highlights and the manuscript source file accompany this letter. We are happy to provide additional materials (code paths, evaluation JSON) upon request.

Sincerely,  
[Author name]  
[Affiliation]  
[Email]
