# Stage 1 Outline — TR-C Research Paper

Target: Transportation Research Part C: Emerging Technologies  
Working title: Fast quasi-dynamic traffic assignment under time-varying demand using physics-informed neural surrogates  
Numbers locked (do not change): FlowDiff 38.47%; B1 WMAPE 5.09% / 85.74×; Grid8 22.98% / 145.9×; Grid10 21.33% / 319.8×; λ=0.01 residual 161.5 veh; B2 8.88%; T4 / 15↔16 hotspot

## Abstract (≤250 words)
- Context: time-varying OD needs both demand shift and congestion carry-over
- Gap: independent UE misses feedback; full DUO costly
- Method: sequential static UE + BPR inter-period feedback; PINN B1 with FW teacher + full-OD conservation
- Results: FlowDiff 38.47%; B1 5.09% WMAPE, 85.74×; Grid8/10 scale evidence; T4/15↔16 diagnostics
- Implication: fast scenario analysis without full DUO

## 1 Introduction
1. Morning-peak multi-period planning question; 38.47% teaser
2. Static UE + FW background; independent periods physically weak
3. DUO vs affordability; two routes (faster solvers vs NN surrogates)
4. This paper: quasi-dynamic + time-varying PINN + PDI/LSI; contributions in prose; roadmap

## 2 Related Work
- Static/dynamic TA; efficient algorithms (C-BiTA); NN-TA (HetGAT); PINN/conservation; positioning Table 4

## 3 Method
- Problem; OD construction; Alg 1 sequential UE; Alg 2 B1 PINN; conservation full-OD; B2 ablation; FlowDiff/PDI/LSI; Fig 1

## 4 Experiments
- Data/env Table 3; baselines; Table 1 main; E1 Fig2 Table5; E2 Table6 Fig3; λ Table2 Fig4; B2 Alg3; static+Grid Tables 7–8 Fig6; Grid+TV Table9; E4 Fig5; summary

## 5 Discussion
- Feedback necessity; accuracy/efficiency; conservation; B1 vs B2; scale/limits (T5, HetGAT-lite); planning implications

## 6 Conclusions
- Three sentences on framework, SF+Grid numbers, near-term work without generic filler

## Front matter extras
- Highlights (3–5 × ≤85 chars)
- Keywords ≤7
- Data availability; AI declaration; cover letter
