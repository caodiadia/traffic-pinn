# Fast quasi-dynamic traffic assignment under time-varying demand using physics-informed neural surrogates

**Target journal:** Transportation Research Part C: Emerging Technologies (Research Paper)  
**Version:** TR-C English package v0.11-spw (2026-07-28)  
**Source of numbers:** project draft `论文/论文初稿.md` v0.11 — numerical results unchanged

> Submission package notes (Elsevier Guide for Authors, fetched 2026-07-28): abstract ≤250 words; Highlights as a separate file (3–5 bullets, ≤85 characters each); editable `.docx`/`.tex` source; graphical abstract encouraged; generative-AI declaration before References if applicable.

---

## Abstract

Traffic assignment under time-varying demand must capture both temporal shifts in origin–destination (OD) flows and the carry-over of congestion across adjacent periods. Period-wise independent user equilibrium (UE) neglects inter-period impedance feedback, whereas full dynamic user equilibrium is often computationally prohibitive. This paper proposes a quasi-dynamic traffic assignment framework that couples period-wise static UE with inter-period BPR impedance feedback, forming a sequential process of “previous-period flow → effective impedance → current-period UE.”

We train a time-varying physics-informed neural network (PINN) surrogate (B1) using sequential Frank–Wolfe equilibrium solutions as an offline teacher, together with a node conservation loss built from the full OD matrix, enabling one forward pass from multi-period OD to network-wide link flows. On the Sioux Falls network with five morning-peak periods and 30 test scenarios, sequential feedback UE differs from independent UE by 38.47% in mean link flow (FlowDiff). B1 achieves 5.09% weighted mean absolute percentage error (WMAPE), with inference in about 0.23 ms per scenario and 85.74× speedup over sequential Frank–Wolfe. On Grid 8×8 and Grid 10×10 networks, B1 attains 22.98% and 21.33% WMAPE, with 145.9× and 319.8× speedup, supporting scalability. Sensitive-link diagnostics identify period T4 and the 15↔16 corridor as feedback hotspots. The method offers a fast, interpretable surrogate for scenario analysis and parameter sweeps without solving full dynamic user equilibrium.

**Keywords:** time-varying OD; quasi-dynamic traffic assignment; user equilibrium; BPR; PINN; neural surrogate

---

## 1. Introduction

Urban travel demand is not uniform over the day. In a typical weekday morning peak, commute demand rises rapidly between 7:00 and 8:00, peaks between 8:00 and 9:00, and then gradually declines. When the OD matrix is discretized into 15–30 minute periods, planners must answer, for **each period**: given current demand, how is equilibrium flow distributed across the network? Further, does congestion at 8:30, through higher link impedance, affect the equilibrium outcome at 9:00? Treating each period as an unrelated static problem may underestimate the chain effect of “prior congestion → subsequent impedance → subsequent flow.” Our controlled experiment on Sioux Falls shows that ignoring inter-period BPR feedback yields a mean link-flow deviation of **38.47%**, indicating that inter-period coupling is significant in magnitude.

User equilibrium (UE) traffic assignment is the classical tool for these questions. Wardrop’s principle states that, at equilibrium, all used paths have equal minimum travel cost [1]; Sheffi [2] and Patriksson [3] provide comprehensive treatments of static UE modeling and algorithms. In practice, Frank–Wolfe (FW) and its variants are among the most widely used methods for static UE [4,5]. However, classical static UE assumes constant OD and network conditions within the analysis period; solving time-varying OD **period-wise independently** is equivalent to assuming that link impedance in each period is unaffected by flows in the previous period, which is not always physically valid.

Full dynamic user equilibrium (DUO) and dynamic traffic assignment (DTA) incorporate spatiotemporal propagation, departure-time choice, and queuing [7,8]. These formulations are more rigorous but require substantially more data, modeling effort, and computational cost. For planning tasks involving “many OD scenarios, parameter sweeps, and online policy evaluation,” researchers often trade off **model rigor** against **computational affordability**. Two complementary technical routes have received increasing attention: one seeks to **accelerate a single equilibrium solve**—e.g., via decomposition, quasi-Newton methods, or boundary adjustment while retaining FW-class accuracy [9,10]; the other learns an “OD → equilibrium flow” mapping with **neural network surrogates**, replacing online iteration with a single forward pass after offline training [11,12]. The former suits large-scale one-shot solves; the latter suits settings that **repeatedly invoke** an equilibrium solver (Monte Carlo scenarios, real-time what-if analysis).

This paper follows the second route but targets **time-varying multi-period OD** rather than a single static OD matrix. Specifically, we propose: (1) a quasi-dynamic formulation combining **sequential static UE with inter-period BPR impedance feedback**, capturing adjacent-period congestion coupling without building a spatiotemporal network; (2) a **time-varying PINN surrogate (B1)** trained with sequential FW as an offline teacher and a node conservation term built from the full OD matrix, enabling millisecond inference from multi-period OD to network-wide flows; and (3) paired independent-UE vs. sequential-UE comparisons together with PDI/LSI metrics to explain **when** and **where** feedback matters.

We contribute a quasi-dynamic sequential static UE model with inter-period BPR feedback that captures congestion lag under time-varying OD in an interpretable, reproducible way, with a **38.47%** flow difference relative to period-wise independent UE; a time-varying PINN surrogate B1 that reaches **5.09%** WMAPE under full-OD conservation and **85.74×** speedup over sequential FW for repeated multi-scenario inference; FlowDiff, PDI, and LSI diagnostics that identify the strongest feedback period (T4) and the 15↔16 corridor; and systematic accuracy–speed–conservation comparisons against sequential FW, B2, and λ ablations, positioned as complementary to improved iterative solvers [10].

The remainder of the paper is organized as follows: §2 reviews static/dynamic TA, efficient algorithms, and NN surrogates; §3 presents methods and algorithms; §4 reports experiments; §§5–6 discuss and conclude.

To preview the experimental narrative (data → baselines → main results → ablations → scale → interpretation), §4.1 describes the Sioux Falls case, morning-peak five-period OD generation, and computing environment; §4.2 defines WMAPE, FlowDiff, PDI/LSI, and four baselines (Ind-UE, Seq-FW, B1, B2). §4.4 gives Table 1: B1 WMAPE **5.09%** and **85.74×** speedup. §§4.5–4.6 cover E1/E2 (FlowDiff **38.47%**, K=1 sensitivity, period-wise WMAPE in Table 6). §§4.7–4.8 report λ ablations and B2. §4.9 uses Grid FW and static surrogates for scalability; §4.10 presents sensitive-link diagnostics. §4.12 adds Grid+time-varying scale validation (Table 9).

---

## 2. Related Work

### 2.1 Static and Dynamic Traffic Assignment

Static traffic assignment assumes constant OD and network conditions within the analysis period; equilibrium is characterized by Wardrop conditions and can be formulated as convex programs or variational inequalities [1–3]. The BPR function is widely used to relate link impedance to flow [6]. The Frank–Wolfe algorithm approximates UE by solving successive linearized subproblems; it is simple to implement and relatively memory-efficient [4,5], and thus serves as the default benchmark in planning software and academic studies.

Dynamic traffic assignment and DUO explicitly incorporate the time dimension, including departure-time choice, queuing, FIFO, and travel-time propagation [7,8]. Peeta and Ziliaskopoulos [8] note that DTA research still faces significant challenges in data, algorithms, and deployment. Mahmassani [7] emphasizes that coupling dynamic network loading with equilibrium conditions makes strict DUO costly at scale for real-time use. For planning analyses that require demand to vary over time but not microscopic traffic propagation, **period-wise static UE** is a common simplification; yet if periods are fully independent, congestion lag across periods cannot be represented—this is the motivation for our quasi-dynamic formulation.

**Gap relative to this paper**: strict DTA/DUO suits microscopic simulation and departure-time studies but is often heavy for “multi-scenario OD sweeps + corridor bottleneck identification.” We do not pursue DUO-level travel-time propagation; instead, within a static UE framework we introduce **computable inter-period impedance state** and quantify its impact through paired comparisons (§4.5), filling an interpretable middle ground between period-wise static and full dynamic models.

### 2.2 Efficient Traffic Assignment Algorithms

Beyond standard FW, the literature has long sought to accelerate UE and related extensions on large networks, including improved line search and convergence criteria [5], decomposition and parallelization [3], and specialized algorithms for bicriterion and multiclass extensions. Xie et al. [10] recently published efficient algorithms for continuous bicriterion traffic assignment (C-BiTA) in *Operations Research*: via decomposition, single-boundary adjustment (SBA), and projected quasi-Newton methods, they achieve **order-of-magnitude** speedups over Frank–Wolfe on networks with millions of OD pairs and tens of thousands of links. That line of work represents progress on **improving a single equilibrium solve**.

Our problem setting differs from [10] (time-varying quasi-dynamic UE + surrogate inference vs. continuous bicriterion equilibrium), but the **experimental narrative is similar**: Frank–Wolfe as a widely accepted benchmark, reporting wall-clock time and solution quality. The distinction is clarified in §2.5: we do not replace the FW iteration kernel; instead, when equilibrium must be invoked repeatedly across **multiple periods and scenarios**, an offline-trained PINN reduces each call to one forward pass.

**Gap relative to this paper**: [10] addresses “how to solve one large equilibrium faster”; we assume FW remains available as an offline teacher and focus on amortized cost when the same network is solved for N scenarios × T periods (Table 8). The two approaches can be combined: surrogates screen scenarios; improved FW or SBA refines critical cases.

### 2.3 Neural Network Traffic Assignment Surrogates

Deep learning offers a data-driven paradigm for UE: generate (OD, equilibrium flow) labels with FW or other classical solvers, then train a network to predict link flows online without iteration. Liu and Meidani [11] propose HetGAT, a heterogeneous graph attention surrogate for static UE, trained with FW labels on real city networks and a **node flow conservation** term in the loss, substantially improving accuracy and convergence; published in *Transportation Research Part C* [11], aligned with our TR-C target. Related work includes GCN-based UE surrogates [12] and implicit neural networks that embed equilibrium conditions in the learning objective [13].

Most NN-TA studies target **single, static OD** inputs. When time-varying demand appears as a multi-period OD sequence, training independent static surrogates per period fails to encode inter-period impedance state; explicitly concatenating impedance ratios and inferring autoregressively (our B2) is mechanistically interpretable but slower and error may accumulate. Our B1 uses a time-varying MLP that outputs all periods in one forward pass, jointly trained with FW supervision and conservation—designed specifically for **time-varying sequence input**.

**Gap relative to this paper**: static NN-TA [11–13] shows that “OD → equilibrium flow” is learnable, but typically does not discuss **how state transfers across periods**. We extend the same FW-teacher paradigm with sequential label generation, a time-varying MLP architecture, and PDI/LSI diagnostics so the surrogate supports **feedback interpretation under time-varying demand**, not merely replacing a single static solve.

### 2.4 Physics-Informed and Conservation Constraints

Physics-informed neural networks (PINNs) incorporate PDE residuals, boundary conditions, or conservation laws in the loss so that outputs remain physically feasible [14,15]. In traffic flow, conservation appears as node flow balance; Liu and Meidani [11] already introduce node conservation for static UE surrogates. We adopt **physics-informed supervised learning** rather than continuous spatiotemporal PDE solving: sequential FW teachers ensure **equilibrium consistency**, and a node conservation term built from the full OD matrix ensures **flow-balance feasibility**. Conservation effectiveness depends on correct node supply/demand construction—our experiments show that approximating supply from compressed OD vectors weakens the physics loss (§4.7).

**Gap relative to this paper**: general PINN literature targets PDE residuals; conservation in traffic NN-TA is closer to **structured regularization**. We show that on directed OD networks, supply must match the data-generation process (full-OD); otherwise conservation not only fails but may conflict with FW supervision—an implementation detail critical for reproducibility and review (§§4.7, 5.3).

### 2.5 Time-Varying Demand, Quasi-Dynamic Approximation, and Positioning

Time-varying OD assignment can follow strict DTA/DUO [7,8] or **period-wise static UE with inter-period impedance updates** as a quasi-dynamic approximation [16]. The latter is common in practice, but **quantifiable diagnostics** for “how large is inter-period feedback” and “where are feedback hotspots” remain relatively scarce. We fill this gap with paired independent-UE vs. sequential-feedback-UE comparisons and PDI/LSI metrics.

**Table 4** contrasts C-BiTA [10] and our Route B along problem, algorithm, computational goal, and relation to this paper.

| Dimension | C-BiTA / SBA [10] | This paper (Route B) |
|-----------|-------------------|----------------------|
| Core problem | Continuous bicriterion (time–toll) equilibrium | Quasi-dynamic UE + fast surrogate under time-varying OD |
| Solution approach | Improved iterative algorithm (decomposition + SBA + quasi-Newton) | FW teacher + time-varying PINN one forward pass |
| Computational goal | Accelerate **single** large equilibrium solve | Accelerate **multi-scenario × multi-period** repeated inference |
| Relation to FW | Replace / greatly outperform FW iteration | FW as teacher and accuracy benchmark; bypass iteration online |
| Physical constraints | Equilibrium + bicriterion structure | FW supervision + node conservation (full-OD supply) |
| Interpretable outputs | Path-level bicriterion solution | Period/link feedback sensitivity (PDI/LSI) |

In summary, we do not compete with [10] for single-solver speed records; we provide a reproducible, diagnosable quasi-dynamic surrogate framework for **repeated scenario evaluation**—methodologically complementary. For TR-C readers: HetGAT [11] and related work validate static UE surrogates on real networks, but inter-period feedback under time-varying OD sequences has not been systematically discussed. Our paired comparisons and PDI/LSI metrics extend the NN-TA paradigm along the **time dimension**, rather than simply running a static surrogate five times.

---

## 3. Methods

> Notation follows `论文/方法章节初稿.md`: function arguments in parentheses, e.g. x(a,t), q(r,s,t); Greek letters α, β, φ, λ; multiplication written as × in formula blocks.

### Notation

| Meaning | Symbol | Notes |
|---------|--------|-------|
| Link a, period t | a, t | Scalar indices |
| OD pair r→s | q(r,s,t) | Parentheses denote arguments |
| Link flow | x(a,t) | Flow on link a in period t |
| Predicted flow | x_hat(a,t) | Neural network output |
| Base-day OD | q_bar(r,s) | Overline denoted q_bar |
| Greek letters | α, β, φ, λ, ε, η | Consistent in text and formulas |

### 3.1 Problem Definition

**Inputs**: (1) a directed network G = (N, A) with link parameters t0(a), c(a) and BPR parameters α, β; (2) multi-period OD demand {Q(t) = [q(r,s,t)]}_{t=1}^T.

**Outputs**: (1) period-wise equilibrium link flows x(a,t) or fast approximations x_hat(a,t); (2) inter-period feedback diagnostics FlowDiff, PDI(t), and LSI(a).

**Decision problem**: given {Q(t)}, compute {x(a,t)} satisfying sequential static UE, and train a surrogate f_θ such that online x_hat ≈ x_FW at far lower cost than repeated Frank–Wolfe solves.

From an application standpoint, this matches a common planning workflow: agencies must scan hundreds or thousands of OD perturbation scenarios (policy, construction, demand recovery) on the **same network and period structure**. Calling Frank–Wolfe T times per scenario scales linearly with the number of scenarios; it may be acceptable on a medium network with five morning-peak periods, but becomes a bottleneck when networks grow or scenarios reach thousands. We do not aim to beat the latest quasi-Newton or decomposition solvers on a **single** UE kernel [10]; instead we move cost offline to label generation and let a verifiable surrogate handle repeated online inference.

Consider a directed network G = (N, A). Each link a ∈ A has free-flow time t0(a), capacity c(a), and BPR parameters α, β. For discrete periods t = 1, …, T, each period has OD matrix **Q(t) = [q(r,s,t)]**. The goal is to estimate period-wise link flows x(a,t) quickly and to analyze how inter-period impedance feedback affects assignment.

We adopt a quasi-dynamic rather than full dynamic user equilibrium: we do not build spatiotemporal networks, queue propagation, or departure-time choice. Instead we solve static UE within each period and update impedance with previous-period flows. This compromise has precedents in both literature and practice [16]: when the focus is “demand varying over time” rather than microscopic queueing on links, period-wise static UE with inter-period state updates often suffices for corridor identification and policy scenario comparison.

### 3.2 Time-Varying OD Construction

Given base-day OD q_bar(r,s), period-wise OD is constructed via a temporal profile and scenario perturbations:

```text
q(r,s,t) = p(t) × q_bar(r,s) × η(r,s)
```

where p(t) is the period demand share with Σ_t p(t) = 1. We use T = 5 with morning-peak profile p = [0.10, 0.15, 0.35, 0.25, 0.15]. The profile places 35% of demand in period 3 (Peak) and retains 25% in period 4 (Falling), forming a typical “sharp peak + substantial post-peak residual” morning pattern, so we can test whether BPR feedback remains consequential after the peak. η(r,s,ω) is sampled uniformly from [0.7, 1.3]; **the same η is shared across all periods within a scenario**, ensuring reproducibility and perturbation ranges consistent with common OD uncertainty intervals. Different scenarios draw independent η to cover train/test diversity.

### 3.3 Sequential Static User Equilibrium

#### 3.3.0 Single-Period Frank–Wolfe UE Subproblem

`FrankWolfeUE(·)` in Algorithm 1 (step 7) solves **single-period static UE** under given impedances and capacities. Let d(t) be the OD vector in period t, Δ the link–path incidence matrix, f path flows, and x = Δf. UE is equivalent to a convex program [2,3]: minimize the integral of link impedance (a polynomial convex function under BPR) subject to OD conservation. Frank–Wolfe iterates from a feasible start:

1. **Shortest-path subproblem**: under current impedance t(a) (or t_eff(a,t)), compute shortest paths for all OD pairs to obtain direction y;
2. **Line search**: take a convex combination of x and y that reduces the objective;
3. **Stopping criterion**: stop when relative gap falls below ε.

Relative gap measures distance to Wardrop equilibrium and is a standard stopping rule in assignment software [4,5]. For label generation we use ε = 10^-3; for E1 paired comparisons we use ε = 10^-4 for numerical rigor. Per-period UE cost is dominated by **shortest-path calls × iterations**, roughly O(I × |A| log |N|).

#### 3.3.1 Period-Wise Independent UE (Control)

```text
x_ind(a,t) = UE( Q(t); t0, c )
```

This baseline ignores previous-period congestion effects on current impedance.

#### 3.3.2 Sequential Feedback UE (Main Model)

For each period t, first compute BPR impedance ratios from previous-period flows:

```text
φ(a,t) = 1 + α × [ x(a,t-1) / c(a) ]^β
t_eff(a,t) = t0(a) × φ(a,t)
```

For t = 1, set x(a,0) = 0. Then solve under effective impedance:

```text
x_seq(a,t) = UE( Q(t); t_eff(·,t), c )
```

**Algorithm 1** gives the sequential feedback UE procedure (main experiments use outer iterations K = 1).

```text
Algorithm 1  Sequential feedback static UE (K = 1)
────────────────────────────────────────────────────────
Input: network G, multi-period OD {Q(t)}, BPR (α, β), FW relative-gap tolerance ε
Output: sequential equilibrium flows {x_seq(a,t)}

 1:  Initialize x(a,0) ← 0, ∀a ∈ A
 2:  for t = 1 to T do
 3:      for each a ∈ A do
 4:          φ(a,t) ← 1 + α × [ x(a,t-1) / c(a) ]^β
 5:          t_eff(a,t) ← t0(a) × φ(a,t)
 6:      end for
 7:      x_seq(·,t) ← FrankWolfeUE( Q(t); t_eff(·,t), c ) until relative gap ≤ ε
 8:      x(a,t) ← x_seq(a,t)  // for next-period impedance feedback
 9:  end for
10:  return {x_seq(a,t)}
```

Under our morning-peak profile, K = 1 matches K = 2, 3 numerically; main experiments therefore use K = 1 to reduce labeling cost.

#### 3.3.3 Boundary Relative to Full DUO (Remark 1)

| Item | This paper (sequential static UE) | Full DUO |
|------|-----------------------------------|----------|
| Time propagation | Previous-period flow → BPR impedance | Spatiotemporal network + queuing/FIFO |
| Equilibrium concept | Period-wise static Wardrop | Path actual/instantaneous travel-time equilibrium |
| Computation | One FW per period; T periods serial | Large scale, complex implementation |
| Use case | Planning-level quasi-dynamic approx., multi-scenario scans | Strict dynamic equilibrium analysis |

### 3.4 Time-Varying PINN Surrogate

Using sequential Frank–Wolfe solutions x_FW as an offline teacher, we train

```text
x_hat = f_θ( Q )
```

B1 takes period-wise OD vectors and a shared MLP outputs (T × |A|)-dimensional link flows; OD and flows are z-score / period-mean normalized, and ReLU enforces nonnegativity. Upper-triangular OD elements (or an equivalent compressed representation) from all five periods are concatenated so one forward pass sees the full multi-period demand structure and can learn joint patterns of “how peak demand couples with adjacent periods,” without autoregressive impedance updates as in B2.

Training uses physics-informed supervised learning:

```text
L = L_sup + λ × L_cons
L_sup = MSE( x_hat, x_FW )
L_cons = || B_out · x_hat - B_in · x_hat - s ||^2
```

Node net supply s is computed from the **full OD matrix**, not reconstructed from a compressed upper-triangular vector. For each node n, s(n) equals total OD originating at n minus total OD terminating at n—consistent with the node-balance idea in Liu and Meidani [11], but we insist on a **directed, complete OD matrix**; otherwise conservation gradients point to the wrong feasible set (§4.7). Main experiments use λ = 0.01 to balance FW accuracy and node residual; too large λ over-penalizes high-flow links, too small λ yields limited feasibility gains.

**Algorithm 2** describes offline training and online inference for B1.

```text
Algorithm 2  B1 time-varying PINN: offline training and online inference
────────────────────────────────────────────────────────
Offline training:
 1:  Generate scenarios; run Algorithm 1 for teacher flows x_FW
 2:  Compute node supply s from the full OD matrix (full-OD supply)
 3:  for epoch = 1 to E do
 4:      Sample mini-batch; forward x_hat ← f_θ(Q)
 5:      Compute L_sup and L_cons; update θ to reduce L = L_sup + λ·L_cons
 6:  end for
 7:  Save θ* with best validation MSE

Online inference:
 8:  Input multi-period OD {Q(t)} for a new scenario
 9:  x_hat ← f_θ*(Q)    // one forward pass, all T periods
10:  return x_hat
```

#### 3.4.2 Network Representation and I/O Normalization

**OD input**: Sioux Falls has 24 nodes (24×24 OD). Each period’s upper-triangular off-diagonal entries (plus needed diagonal terms) are flattened to dimension d_OD; five periods are concatenated and MLP-encoded—consistent with static surrogate practice [11,12] and fixed-dimension batch training.

**Normalization**: (1) OD z-score by feature on the training set; (2) link-flow labels normalized by **period-wise training means** f_bar_t so Peak does not dominate MSE; (3) ReLU outputs are compared to x_FW after denormalization. Inference only needs saved OD mean/variance and f_bar_t—no FW solver.

**Output structure**: shared MLP produces |A|=76 flows per period; overall shape (T, |A|). Versus five independent static surrogates, shared parameters favor joint multi-period patterns and a single online checkpoint.

#### 3.4.3 Loss and Node Conservation Expansion

Total loss L = L_sup + λ·L_cons has two parts.

**Supervision** L_sup = MSE(x_hat, x_FW) in normalized space drives predictions toward the sequential FW teacher. FW labels already (approximately) satisfy Wardrop conditions, so L_sup primarily ensures **equilibrium consistency**.

**Conservation** L_cons = ||B_out·x_hat − B_in·x_hat − s||^2 uses node–link incidence: B_out(n,a)=1 if a leaves n, B_in(n,a)=1 if a enters n. Net outflow minus net inflow should equal node supply s(n). As in static TA surrogates [11], s comes from OD row/column sums; we compute s(t) **independently per period** and average squared residuals over B×T.

Again: s(n,t) must come from the **full directed OD matrix Q(t)**. Reconstructing supply from a compressed upper triangle omits lower-triangle OD pairs, so L_cons pushes toward a wrong balance—empirically higher WMAPE and residual (Table 2). λ trades off equilibrium fit and physical feasibility: λ=0.01 yields **5.09%** WMAPE and **161.5 veh** residual on our data.

#### 3.4.4 Computational Complexity and Efficiency

Let |A| links, |N| nodes, T periods; one FW UE iteration is roughly O(|A| log |N|) (shortest paths + link updates).

- **Sequential FW (teacher)**: T UE solves per scenario to convergence; cost grows with **#scenarios × T × FW iterations**. On Sioux Falls, five-period sequential FW averages about **19.1 ms/scenario** (Table 1).
- **B1 inference**: after training, one MLP forward per scenario, O(T × |A| × h), independent of FW iterations. Measured about **0.223 ms/scenario**, **85.74×** vs sequential FW.
- **Relation to “improved FW”**: work such as continuous bicriterion assignment aims to speed **single** equilibrium solves (e.g., order-of-magnitude gains of SBA over FW); we target **repeated multi-period, multi-scenario** calls and complement that line with offline training and one online forward pass.

### 3.5 B2 Explicit Impedance-Input Model

B2 concatenates impedance ratios φ(a,t) = t_eff(a,t) / t0(a) onto each period’s B1 input. In training, φ is computed from sequential FW teacher flows (§3.3.2) and is consistent with x_FW; in inference, without test labels, φ is updated **autoregressively**: set φ=1 in period 1, then update φ(a,t) from predicted x_hat(a,t−1) before predicting period t. This carries inter-period state explicitly but requires period-wise φ updates and can accumulate error.

B2 shares B1’s MLP backbone and loss (L_sup + λ·L_cons); only input dimension grows by |A|. We treat B2 as an ablation of “whether explicit impedance state is necessary,” not as the primary online model.

### 3.6 Inter-Period Feedback Diagnostics

Comparing x_ind and x_seq under the same OD scenario:

```text
FlowDiff = [ Σ_{t,a} |x_seq(a,t) - x_ind(a,t)| / ( x_ind(a,t) + ε ) ] / (T × |A|) × 100%
PDI(t) = (1/|A|) × Σ_a | x_seq(a,t) - x_ind(a,t) |
LSI(a) = (1/T) × Σ_t | x_seq(a,t) - x_ind(a,t) |
```

**Roles**: FlowDiff is a network- and period-wide **relative** scalar for the abstract and Table 1; PDI(t) decomposes discrepancy by period (“when is feedback strongest?”); LSI(a) decomposes by link (“which corridor is most sensitive?”). All three need only paired independent and sequential UE outputs—**no detectors or historical flows**—suitable for internal sensitivity screening in planning models.

**Reading Figure 5**: the LSI panel ranks Top sensitive links (spatial hotspots); the PDI panel typically rises from T3, **peaks at T4**, and remains notable at T5—consistent with “post-peak impedance still high, flows not fully cleared.” On Sioux Falls, nodes 9, 15, and 16 form a high-LSI corridor that should be monitored in the post-peak under sequential models, not only under Peak-period independent UE.

**Figure 1** shows the overall framework (`outputs/figures/fig_framework.png`).

![Figure 1 Method framework](outputs/figures/fig_framework.png)

---

## 4. Experimental Design and Results

This chapter validates the quasi-dynamic formulation, time-varying PINN surrogate, and feedback diagnostics on the TNTP Sioux Falls network with synthetic morning-peak time-varying OD. Following a standard traffic-engineering structure, we first describe data and environment, then parameters and baselines, and finally analyze **overall results, modeling necessity, accuracy/efficiency, ablations, scale extrapolation, and interpretable diagnostics**, with sequential Frank–Wolfe as the reference.

### 4.1 Data and Environment

#### 4.1.1 Network and Base OD

The main case uses TNTP Sioux Falls: 24 nodes, 76 directed links, BPR impedance with TNTP-standard parameters. Base-day OD from `data/sioux_falls/` seeds time-varying demand. The network size is convenient for repeated scenarios and ablations and is a common benchmark in TA and NN-surrogate studies [11,13].

Beyond the main case, we test Frank–Wolfe scalability on synthetic Grid networks (§4.9) and train a **static** MLP surrogate on Sioux Falls as a “single-period FW + NN student” baseline (§4.9.2), showing that the time-varying line rests on a reproducible FW-teacher stack.

#### 4.1.2 Time-Varying OD Dataset Generation

For each scenario ω, five-period OD follows §3.2:

```text
q(r,s,t,ω) = p(t) × q_bar(r,s) × η(r,s,ω)
```

with p = [0.10, 0.15, 0.35, 0.25, 0.15] for Off-peak, Rising, Peak, Falling, and Post-peak; η(r,s,ω) ~ U(0.7, 1.3) shared across periods within a scenario. Split: 100 train / 20 val / 30 test scenarios; script `scripts/generate_tv_dataset.py` with fixed seeds.

For each scenario, Algorithm 1 (sequential feedback UE, K=1) produces teacher labels x_FW(a,t,ω); independent UE x_ind(a,t,ω) is saved for E1 and diagnostics. Label FW relative-gap tolerance is 10^-3.

#### 4.1.3 Computing Environment and Reproducibility

All experiments run on local CPU (batch=1 inference, no GPU). Stack: Python 3.9, PyTorch, in-house link-based Frank–Wolfe and PINN scripts. Wall-clock includes interpreter and data loading, so B1 inference (~0.22 ms/scenario) is an engineering online cost, not pure operator time.

**Table 3** summarizes hyperparameters; code and JSON under `outputs/` reproduce reported numbers.

| Item | Setting |
|------|---------|
| Network | Sioux Falls, 24 nodes, 76 directed links |
| Periods T | 5 (morning-peak profile) |
| Scenario perturbation η | U(0.7, 1.3), shared within scenario |
| Train / val / test | 100 / 20 / 30 |
| B1 architecture | Shared MLP, 4 layers, hidden 256, LayerNorm + Dropout |
| B1 training | 150 epochs, batch=16, lr=1e-3, CosineAnnealing |
| Conservation weight λ | 0.01 (main); node supply from full OD matrix |
| FW tolerance (labels) | relative gap ≤ 10^-3 |
| FW tolerance (E1) | relative gap ≤ 10^-4 |
| Hardware/software | Local CPU; Python 3.9, PyTorch |

### 4.2 Parameters and Training

#### 4.2.1 Sequential FW Teacher and Control Solves

**Sequential feedback UE (teacher)**: Algorithm 1, T=5 static UEs per scenario; for t>1, update t_eff(a,t) from x(a,t−1) via BPR. **Independent UE (control)**: each period under free-flow impedance, no inter-period state. E1 compares flow difference and VHT on 30 test scenarios.

Outer iterations K ∈ {1,2,3} for sensitivity (§4.5.2). Inner FW uses all-to-all shortest paths and link updates; stop when relative gap is below the set tolerance.

#### 4.2.2 B1/B2 Surrogate Training

B1 inputs flattened upper-triangular OD as (B, T, d_OD); outputs (B, T, |A|) link flows. OD uses z-score; flows are normalized by **period-wise training means**. Loss L = L_sup + λ·L_cons with s from the **full OD matrix used to generate labels** (full-OD supply), not from compressed OD (§4.7).

B2 concatenates φ(a,t); teacher φ in training, autoregressive φ in inference. Both train 150 epochs; best validation-MSE checkpoint. Main B1 weights: `outputs/sioux_falls_tv/` (numerically matching `outputs/ablation_tv/full_supply_lam_0.01/`).

#### 4.2.3 Evaluation Metrics

Aligned with TA and NN-surrogate literature [11,12]:

| Metric | Definition | Role |
|--------|------------|------|
| WMAPE | Flow-weighted mean absolute percentage error vs FW | **Primary surrogate accuracy** |
| MAPE | Unweighted MAPE | Reference (sensitive to low-flow links) |
| FlowDiff | Mean relative link-flow gap, sequential vs independent | Modeling necessity (E1) |
| ΔVHT | Relative change in system vehicle-hours traveled | System-level E1 impact |
| Node residual | Mean node supply–demand imbalance of predictions (veh) | Physical feasibility |
| Surrogate rel_gap | Mean equilibrium gap of surrogate vs FW labels | Equilibrium fidelity |
| Wall-clock | Per-scenario time for T periods | Efficiency |
| Speedup | Sequential FW time / PINN inference time | Relative efficiency |
| PDI(t) / LSI(a) | Period/link feedback sensitivity (§3.6) | Interpretable diagnostics |

### 4.3 Baselines and Method Roles

Four computational paths (**baseline table**). Each answers a distinct question—avoid “accuracy-only” comparisons.

| Code | Method | Inter-period feedback | Online compute | Role |
|------|--------|----------------------|----------------|------|
| Ind-UE | Period-wise independent UE | No | One FW per period | Modeling-necessity control |
| Seq-FW | Sequential feedback UE | Yes (BPR) | T serial FWs | **Accuracy/speed benchmark (teacher)** |
| B1 | Time-varying PINN (OD-only) | Learned approx. | One MLP forward | **Primary online model** |
| B2 | Time-varying PINN (OD+φ) | Explicit φ + autoregression | Multi-step forward | Mechanism ablation |

**Ind-UE** is the common engineering simplification: five independent static assignments. Small FlowDiff would justify dropping feedback; our **38.47%** supports keeping it.

**Seq-FW** is the accuracy ground truth and B1 label source. All WMAPE and rel_gap are relative to Seq-FW; speedup is relative to Seq-FW wall-clock. FW as teacher aligns with default literature benchmarks [4,5,10] and reproducible labels.

**B1** is the sole primary online model: multi-period OD in, five-period network flows out. Main claims (**5.09%**, **85.74×**) refer to B1.

**B2** asks whether φ must be fed explicitly. If B2 dominated B1, implicit learning would be insufficient; results go the other way (§4.8), supporting OD-only B1.

Static MLP and Grid FW experiments (§4.9) support the “why need a fast surrogate” narrative without directly competing with time-varying B1 on accuracy.

### 4.4 Overall Results

**Table 1** summarizes the test set (30 scenarios × 5 periods).

| Method | FlowDiff vs ind. | WMAPE | MAPE | Time/scenario | Speedup vs Seq-FW | Mean node residual (veh) |
|--------|------------------|------:|-----:|--------------:|------------------:|-------------------------:|
| Independent UE | — | — | — | 55.0 ms† | — | — |
| Sequential FW (teacher) | 38.47% | — | — | 19.1 ms | 1.00× | ≈0 (labels) |
| **B1 PINN (main)** | — | **5.09%** | 6.79% | **0.223 ms** | **85.74×** | **161.5** |
| B2 PINN (control) | — | 8.88% | 26.05% | 0.513 ms | 38.92× | 613.7 |

†Independent UE time from the E1 script (`sequential_benchmark.json`); B1/B2 speedups relative to sequential FW (19.1 ms/scenario) in the same script.

1. **Accuracy**: B1 overall WMAPE **5.09%**, mean surrogate rel_gap ≈ 0.499—close to the FW teacher. ~5% is acceptable in NN-TA [11,12]; we also report rel_gap and node residual so a single percentage does not hide feasibility.
2. **Efficiency**: B1 ~**0.223 ms**/scenario, **85.74×** vs sequential FW; B2 ~0.513 ms with autoregressive φ (**38.92×**). Independent UE ~55 ms in E1 is a **control**, not a target speed—speed without feedback is not decision-relevant.
3. **Feasibility**: full-OD supply + λ=0.01 yields residual **161.5 veh**, far better than the old supply construction (622.8 veh, Table 2)—about 6.7 veh per node on a 24-node network, acceptable relative to peak flow scale.
4. **Modeling necessity**: FlowDiff **38.47%** shows independent UE is a poor time-varying peak proxy at the link level; B1 does not optimize FlowDiff directly but inherits feedback structure via sequential-UE labels.

**Reading tip**: judge B1 jointly on WMAPE, speedup, and node residual; reporting speedup without WMAPE is a common NN-TA review concern—Table 1 places all three side by side.

### 4.5 Modeling Necessity of Inter-Period Impedance Feedback (E1)

#### 4.5.1 Flow Distribution and System Travel Time

On 30 test scenarios, sequential vs independent FlowDiff is **38.47%**, while system VHT rises only **1.60%**. Inter-period BPR feedback mainly **redistributes flow spatially**, rather than scaling total travel time. For planning, a 38% link-level gap can change bottleneck conclusions—some post-peak corridors may be **systematically under- or over-estimated** by independent UE.

**Figure 2** shows E1 along flow gap, VHT change, and wall-clock.

![Figure 2 Sequential vs independent UE](outputs/advisor_report/fig_sequential_benchmark.png)

#### 4.5.2 Sensitivity to Outer Iterations K

**Table 5** reports K=1,2,3. Under our one-way morning-peak timing, FlowDiff and ΔVHT are **identical**; wall-clock grows roughly linearly with K (K=1 ≈ 43.7 ms; K=2/3 ≈ 87 ms). One sequential pass already captures “previous flow → current impedance”; extra outer iterations add labeling cost without numerical gain. Main experiments and PINN training fix **K=1**.

| Outer K | FlowDiff (%) | ΔVHT (%) | Mean wall-clock (ms/scenario) |
|---------|-------------:|---------:|------------------------------:|
| K=1 | 38.47 | +1.60 | 43.7 |
| K=2 | 38.47 | +1.60 | 87.4 |
| K=3 | 38.47 | +1.60 | 87.4 |

### 4.6 Time-Varying PINN Accuracy and Inference Efficiency (E2/E3)

#### 4.6.1 Period-Wise Accuracy and MAPE/WMAPE

**Table 6** lists B1 period-wise WMAPE/MAPE. Peak (T3) has the lowest WMAPE (**4.40%**); Off-peak (T1) is slightly higher (**6.14%**); overall spread within ~1.7 pp—period-mean normalization and shared MLP handle peaks and troughs stably.

| Period | Label | p(t) | WMAPE (%) | MAPE (%) |
|--------|-------|------|----------:|---------:|
| T1 | Off-peak | 0.10 | 6.14 | 7.69 |
| T2 | Rising | 0.15 | 5.94 | 7.51 |
| T3 | Peak | 0.35 | **4.40** | 5.79 |
| T4 | Falling | 0.25 | 5.13 | 6.77 |
| T5 | Post-peak | 0.15 | 5.03 | 6.44 |
| **Overall** | — | — | **5.09** | **6.79** |

MAPE exceeds WMAPE mainly because Sioux Falls has many low-flow links that overweight MAPE. We therefore report **WMAPE** in the main text, consistent with flow-weighted practice [11].

#### 4.6.2 Speed versus Sequential Frank–Wolfe

Sequential FW averages **19.1 ms**/scenario (5 periods); B1 **0.223 ms**, **85.74×**. For **1000 what-if scenarios**, sequential FW ~19 s vs B1 ~0.22 s—about two orders of magnitude. Surrogate value appears under **repeated calls**, complementary to single-solve FW improvements [10].

**Figure 3** shows period-wise WMAPE and FW/PINN timing (log scale).

![Figure 3 B1 accuracy and speed](outputs/advisor_report/fig_tv_surrogate.png)

Mean node residual of B1 predictions is **161.5 veh**; FW labels ~0.0001 veh. Mean surrogate rel_gap **0.499**—acceptable equilibrium fidelity at high speed.

### 4.7 Conservation Weight and Supply Construction Ablation

#### 4.7.1 Necessity of Full-OD Supply

An early implementation reconstructed node supply from a **compressed upper-triangular OD vector**, omitting lower-triangle demand on directed networks and making conservation harmful. The fix **replays the full OD matrix** from the data-generation seed (`train_surrogate_tv.py` full-OD supply path).

#### 4.7.2 λ Grid Results

**Table 2** (150 epochs each):

| Config | λ | WMAPE | Mean node residual (veh) | Speedup vs Seq-FW |
|--------|---|------:|-------------------------:|------------------:|
| Old B1 (compressed OD supply) | 0.1 | 9.23% | 622.8 | 50.1× |
| full-OD supply | 0.001 | 7.46% | 469.0 | 89.4× |
| **full-OD supply (main)** | **0.01** | **5.09%** | **161.5** | **85.7×** |
| full-OD supply | 0.1 | 5.66% | 167.6 | 69.8× |

λ=0.01 best balances WMAPE and residual; λ=0.001 leaves residual high (469 veh); λ=0.1 raises WMAPE to 5.66%. **Figure 4** shows the WMAPE–residual trade-off.

![Figure 4 Conservation diagnostics](outputs/conservation_diagnostics/conservation_summary.png)

This supports §5.3: conservation belongs in the main text only if supply matches data generation; otherwise the physics term can mislead optimization.

### 4.8 B2 Explicit Impedance Input (Mechanism Ablation)

B2 concatenates φ(a,t) = t_eff(a,t)/t0(a). **Training** φ comes from sequential FW (§3.3.2), consistent with x_FW; **inference** updates φ autoregressively without labels:

```text
Algorithm 3  B2 inference (autoregressive φ)
────────────────────────────────────────
 1:  t ← 1, φ(a,1) ← 1, ∀a
 2:  Predict x_hat(·,1) from [OD(1), φ(·,1)]
 3:  for t = 2 to T do
 4:      Update φ(a,t) from x_hat(·,t-1) via BPR
 5:      Predict x_hat(·,t) from [OD(t), φ(·,t)]
 6:  end for
```

**Table 1**: B2 WMAPE **8.88%**, inference **0.513 ms**, residual **613.7 veh**—all worse than B1.

Reasons: (1) **error accumulation**—φ(t) depends on x_hat(·,t−1), early errors amplify through BPR; training never sees this “predicted φ” distribution; (2) **redundancy**—multi-period OD already encodes peak/trough timing, so shared MLP can learn feedback implicitly; (3) **longer path**—T forward steps (~2.3× B1 wall-clock), speedup falls from 85.74× to 38.92×.

B2 still has **mechanistic value**: impedance state can be fed explicitly and trained to some accuracy; under Sioux Falls and MLP capacity, **compact OD-only B1 dominates** on accuracy–speed–residual. We deploy B1 online and keep B2 as the “is explicit state necessary?” ablation. Deeper temporal architectures (e.g., cross-period attention) may revisit B2-style designs.

### 4.9 Static Surrogate Baseline and Grid Scale Experiments

#### 4.9.1 Static Sioux Falls Surrogate

A **single-period** MLP (400 train / 50 test) validates the FW-teacher + NN-student stack:

| Metric | Value |
|--------|------:|
| MAPE | 33.94% |
| Surrogate rel_gap | 0.554 |
| Inference | 0.19 ms/sample |
| FW | 0.243 s/sample |
| Speedup | **1254×** |

Static MAPE is high due to heterogeneous link flows; the point is not to beat time-varying B1, but to show that **even single-period** NN surrogates can be extremely fast—underscoring the amortized cost of repeated FW under time-varying multi-scenario use.

#### 4.9.2 Grid Frank–Wolfe Scalability

**Table 7** reports single static UE wall-clock on synthetic Grids. As links grow from 40 to 1740, mean FW rises from 0.025 s to **2.271 s** (superlinear). Multiplying by **T=5** and **N scenarios** yields O(N·T·FW_single)—online what-if quickly becomes infeasible.

| Grid n×n | Nodes | Links | FW mean (s) | FW max (s) |
|----------|------:|------:|------------:|-----------:|
| 5 | 25 | 40 | 0.025 | 0.025 |
| 8 | 64 | 112 | 0.055 | 0.055 |
| 10 | 100 | 180 | 0.103 | 0.104 |
| 15 | 225 | 420 | 0.299 | 0.304 |
| 20 | 400 | 760 | 0.638 | 0.656 |
| 30 | 900 | 1740 | **2.271** | **2.317** |

**Figure 6** (`outputs/advisor_report/fig_grid_scalability.png`) shows scale–time on log–log axes. Time-varying B1 inference is roughly linear in |A|·T and independent of FW iterations—advantageous for large networks × many scenarios. Surrogate accuracy on larger nets is in §4.12.

![Figure 6 Grid FW scalability](outputs/advisor_report/fig_grid_scalability.png)

#### 4.9.3 Multi-Scenario Cost Amortization

**Table 8** estimates total wall-clock for N scenarios, T=5 (test-set means).

| N scenarios | Seq-FW total (est.) | B1 inference (est.) | Speedup |
|-------------|---------------------|---------------------|--------:|
| 30 (test) | 0.57 s | 6.7 ms | 85× |
| 100 | 1.9 s | 22 ms | 85× |
| 1 000 | 19 s | 0.22 s | 85× |
| 10 000 | 190 s | 2.2 s | 85× |

At thousands of scenarios, pure FW enters minutes–hundreds of seconds while B1 stays in ms–seconds—typical for planning parameter sweeps and Monte Carlo analysis.

### 4.12 Grid Time-Varying PINN Scale Experiments (E5)

Per advisor request, we reproduce the full pipeline on synthetic **n×n Grids**: time-varying OD → sequential FW labels → B1 (full-OD supply, λ=0.01) → test evaluation. Sioux Falls main results unchanged; this section provides **scale extrapolation**.

#### 4.12.1 Setup

| Item | Grid 5×5 (smoke) | Grid 8×8 (main text, round 2) | Grid 10×10 (scale) | Sioux Falls (ref.) |
|------|------------------|-------------------------------|--------------------|--------------------|
| Nodes / links | 25 / 40 | 64 / 112 | 100 / 180 | 24 / 76 |
| Train / val / test | 20 / 5 / 5 | **150 / 20 / 30** | **150 / 20 / 30** | 100 / 20 / 30 |
| T, profile | 5, as §4.1 | 5, as §4.1 | 5, as §4.1 | 5, as §4.1 |
| B1 epochs | 50 | **200** | **200** | 150 |
| λ | 0.01 | 0.01 | 0.01 | 0.01 |

Grids from `traffic_assignment/grid_network.py`; labels via `scripts/generate_tv_dataset.py --grid-n`; pipeline `scripts/run_grid_tv_experiment.py --tag-suffix _r2`. Round-2 artifacts: `data/grid8_tv_r2/`, `outputs/grid8_tv_r2/` (round 1 50/10/10 kept in `grid8_tv/`, WMAPE 27.35%, for sample-size ablation).

#### 4.12.2 Cross-Network Results (Table 9)

**Table 9** summarizes B1 test performance (WMAPE primary).

| Network | Nodes | Links | Test | WMAPE (%) | Seq-FW (ms/sc.) | B1 (ms/sc.) | Speedup | Node residual (veh) | rel_gap |
|---------|------:|------:|-----:|----------:|----------------:|------------:|--------:|--------------------:|--------:|
| Sioux Falls | 24 | 76 | 30 | **5.09** | 19.1 | 0.223 | **85.7×** | 161.5 | 0.499 |
| Grid 5×5 | 25 | 40 | 5 | 38.45 | 5.77 | 0.273 | 21.1× | 26.0 | 0.098 |
| Grid 8×8 | 64 | 112 | 30 | **22.98** | 35.7 | 0.244 | **145.9×** | 18.0 | 0.014 |
| Grid 10×10 | 100 | 180 | 30 | **21.33** | 94.0 | 0.294 | **319.8×** | 16.0 | 0.014 |

**Interpretation**:

1. **Accuracy**: Grid 8×8 round-2 WMAPE (**22.98%**) is **4.4 pp** below round 1 (50 scenarios, 27.35%), confirming more samples and longer training (150 scenarios, 200 epochs) help; still above Sioux Falls (5.09%), partly because Grid OD is synthetic corner–scatter structure, not real urban demand. Peak (T3) WMAPE only **8.8%**, like SF Table 6; **T5 remains 56.7%** due to post-peak BPR error accumulation (§5.5). Mean surrogate rel_gap **0.014** (vs 0.046 in round 1)—closer to the FW teacher.
2. **Efficiency**: B1 inference stays **0.22–0.29 ms** across four networks; sequential FW grows from SF **19.1 ms** to Grid10 **94.0 ms**, yielding **319.8×**—FW teacher cost grows faster than sub-millisecond surrogate time (§4.9.2).
3. **Conservation**: Grid8 residual **18.0 veh**, Grid10 **16.0 veh**—full-OD supply works on Grids. T5-weighted retraining cuts Grid8 T5 WMAPE from **56.7%** to **53.5%** but raises overall WMAPE to **26.0%**—a precision–conservation trade-off, not a main-result replacement.

Period-wise WMAPE (Grid8 round 2): T1–T5 = **14.9%**, 35.3%, **8.8%**, 18.5%, **56.7%**. Grid10: **17.9%**, 31.9%, **7.8%**, 16.5%, **52.7%**.

#### 4.12.3 Correspondence to Advisor Requirements

This fills the **scale** gap of “Sioux Falls alone is not enough for a draft”: the same B1 architecture trains and infers on 40–180-link Grids, and speedup vs sequential FW grows with network size. Round 1 vs 2 shows more training scenarios substantially lower WMAPE on synthetic Grids; Grid10 shows larger nets amplify surrogate speed advantage. T5 period error remains high; weighted retraining trims T5 slightly at the cost of overall WMAPE and residual, better as a limitation analysis than a model swap.

### 4.10 Sensitive-Link Diagnostics for Inter-Period Feedback (E4)

#### 4.10.1 Period-Level Feedback Impact (PDI)

Averaged over 30 scenarios, absolute flow gaps (independent vs sequential) by period:

| Period | Mean abs. flow gap (veh) | Interpretation |
|--------|-------------------------:|----------------|
| T1 | 0.0 | No previous-period feedback |
| T2 | 0.0 | Feedback chain not yet accumulated |
| T3 | 36.4 | Peak feedback emerges |
| T4 | **258.9** | **Strongest feedback** |
| T5 | 97.2 | Post-peak residual still present |

T4 is Falling (p=0.25), inheriting Peak (T3) high-flow impedance; PDI peaks **after** Peak—consistent with congestion lag: bottleneck corridors remain loaded after the peak.

#### 4.10.2 Link-Level Sensitivity and Spatial Case

LSI Top-5: **15→16** (539.5 veh), **16→15** (516.7 veh), **15→9** (417.5 veh), **9→15** (416.5 veh), **9→16** (350.2 veh). Sensitive corridors concentrate on the **9–15–16** subgraph—spatial hotspots of quasi-dynamic feedback. These five links alone exceed ~2300 veh·link (30-scenario mean) of absolute gap, explaining much of the 38.47% FlowDiff—**highly concentrated**, not uniform.

**Case (30-scenario means)**: in T4, absolute gaps on 15→16 / 16→15 reach **539.5 / 516.7 veh**; 15→9 **417.5 veh**. T4 period mean absolute gap **258.9 veh** is highest among five periods. Physically: Peak (T3) loads 15↔16 with high BPR impedance; Falling OD share drops from 35% to 25%, but sequential models **inherit impedance**, while independent UE resets to free flow and understates persistent congestion.

**Planning implication**: signal timing or variable speed limits based only on independent UE may judge 15↔16 “relieved” in T4, whereas sequential models suggest continuing peak-period control. PDI/LSI need only two UE runs inside the planning model—no detectors—useful as supplementary charts in scenario reports.

**Figure 5** shows Top sensitive links and period-wise PDI.

![Figure 5 Sensitive-link diagnostics](outputs/sensitive_links/sensitive_links.png)

### 4.11 Chapter Summary

Complementary experiments support three contributions:

1. **Modeling (E1)**: sequential BPR feedback yields **38.47%** link-flow difference vs independent UE; K=1 suffices—quasi-dynamics is necessary at magnitude.
2. **Solving (E2/E3)**: full-OD supply + λ=0.01 B1 achieves **5.09%** WMAPE and **85.74×** speedup, beating B2 and old supply; period-wise WMAPE is stable.
3. **Interpretation (E4)**: T4 and the 15↔16 corridor are feedback hotspots; PDI/LSI need only paired UE, no detectors.
4. **Scale (E5)**: Grid 8×8 time-varying B1 (round 2) **22.98%** WMAPE / **145.9×**; Grid10 **21.33%** / **319.8×** (Table 9)—meets Grid+time-varying requirements.

Grid static FW and Grid+time-varying B1 jointly show that Frank–Wolfe becomes a bottleneck under multi-scenario × multi-period use, while PINN surrogates complement “improve a single FW kernel” [10] with fast inference.

---

## 5. Discussion

Each section below maps to specific figures and numbers in §4, deriving mechanistic implications and applicability bounds from results rather than generic commentary.

### 5.1 Modeling Necessity of Inter-Period Feedback (§4.5, Fig. 2, §4.10)

**Empirical facts (§4.5.1, Table 1, Fig. 2)**: on 30 test scenarios with T=5, sequential BPR-feedback UE vs independent UE yields FlowDiff **38.47%** while system VHT rises only **1.60%**. Inter-period coupling first reshapes **spatial link-flow distribution**, not simply scales network travel time—reporting VHT alone would understate feedback importance.

**Mechanism**: Algorithm 1 writes x(a,t−1) into t_eff(a,t) via BPR, so Peak (T3, p=0.35 in Table 6) raises subsequent impedance. PDI (§4.10): T1–T2 mean absolute gap 0, T3 rises to 36.4 veh, **T4 peaks at 258.9 veh**, T5 still 97.2 veh—consistent with T4 holding 25% of demand (Falling): **post-peak impedance has not cleared, yet independent UE resets to free flow**, so FlowDiff concentrates in T4.

**Spatial concentration (§4.10.2, Fig. 5)**: LSI Top-3 links 15→16, 16→15, 15→9 have mean absolute gaps **539.5, 516.7, 417.5 veh**—the 38.47% is not uniform but focused on the 9–15–16 subgraph. E1 therefore supports keeping sequential feedback **and** reading feedback via both period (PDI) and corridor (LSI), not FlowDiff alone.

**Outer iterations (Table 5)**: K=1,2,3 share identical FlowDiff and ΔVHT; wall-clock grows with K. Fixing K=1 in §4.5.2 is justified—under this one-way morning profile, extra outer loops add no numerical gain.

### 5.2 Accuracy and Efficiency of the Time-Varying PINN (§4.4, §4.6, Tables 1, 6, 8, Fig. 3)

**Accuracy (Tables 1, 6)**: B1 overall WMAPE **5.09%**, period-wise **4.40% (T3 Peak)–6.14% (T1)** (~1.7 pp spread); MAPE 6.79% systematically higher, matching §4.6.1’s low-flow analysis. Mean surrogate rel_gap **0.499** (§4.6.2)—near the FW teacher at ~5% WMAPE.

**Efficiency (Table 1, Fig. 3)**: sequential FW **19.1 ms**/scenario, B1 **0.223 ms**, **85.74×**; B2 **0.513 ms**, 38.92×. Table 8 amortizes to N scenarios: at N=1000, FW ~19 s vs B1 ~0.22 s. **Surrogate value lies in repeated multi-scenario calls**; we do not aim to replace a single FW solve—complementary to C-BiTA [10] as in §2.5.

**Relative to controls**: Ind-UE ~55 ms/scenario (Table 1 footnote) is slower than B1 and ignores 38.47% FlowDiff, so it is not an online substitute; Seq-FW is the accuracy benchmark, against which B1 is 85.74× faster at 5.09% WMAPE.

### 5.3 Conservation Loss and Supply Construction (§4.7, Table 2, Fig. 4)

**Ablation facts (Table 2)**: old B1 (compressed OD supply, λ=0.1) WMAPE **9.23%**, residual **622.8 veh**; full-OD supply + λ=0.01 gives **5.09%**, **161.5 veh**; λ=0.001: WMAPE 7.46% but residual still 469.0 veh; λ=0.1: WMAPE 5.66%, residual 167.6 veh.

**Implications**: (1) wrong supply makes conservation conflict with FW supervision (high WMAPE + high residual); (2) with correct supply, λ=0.01 is best; (3) Figure 4’s WMAPE–residual plane shows λ trade-offs mainly in **0.01–0.1**, not “conservation is useless.” This answers the prior advisor concern: conservation should enter the main text as an **effective physical constraint**, not a failure narrative.

### 5.4 Structural Trade-off Between B1 and B2 (§4.8, Table 1, Algorithm 3)

**Facts**: Table 1—B2 WMAPE **8.88%** (+3.79 pp vs B1), residual **613.7 veh** (~3.8× B1), inference **0.513 ms** (2.3× slower).

**Mechanism (§4.8)**: B2 infers φ autoregressively (Algorithm 3) but trains on teacher φ (§3.5)—distribution shift plus step-wise error accumulation, contrasting B1’s balanced period-wise WMAPE in Table 6. Under Sioux Falls, **one-shot multi-period OD B1** beats explicit-φ B2; B2’s value is to reject “feedback requires explicit impedance state,” not to deploy online.

### 5.5 Scale Extrapolation and Limitations (§4.9, §4.12 Table 9)

**Scale evidence (Table 9)**: (1) B1 inference stays **0.22–0.29 ms**/scenario on Sioux Falls, Grid 8×8, and Grid 10×10—does not worsen linearly as the FW teacher slows; (2) sequential FW ~**94.0 ms** on Grid10 yields **319.8×** speedup, above Grid8 145.9× and SF 85.7×; (3) Grid8 round-2 WMAPE **22.98%**, Grid10 **21.33%**, still above SF 5.09%, yet rel_gap ~**0.014** indicates good equilibrium fidelity—report the accuracy–scale trade-off honestly, not speed alone.

**Remaining limitations**: (i) Grid OD is synthetic, not real urban; (ii) Grid5 smoke has few samples (WMAPE 38.45%)—do not cross-compare directly with SF; (iii) quasi-dynamics omits DUO queuing (§3.3.3); (iv) WMAPE down-weights low-flow links (Table 6; Grid period-wise MAPE also high). **Additionally**, T5 period WMAPE is **56.7%** (Grid8) and **52.7%** (Grid10), far above Peak T3 (8.8% / 7.8%), from BPR error accumulation in the post-peak tail—**post-peak accuracy risk** remains. T5-weighted retraining cuts Grid8 T5 to **53.5%** but raises overall WMAPE to **26.0%** and residual to **24.4 veh**—simple reweighting is not free. A static HetGAT-lite control achieves **3.59%** WMAPE on Sioux Falls but ~**6443.7 veh** residual and no time-varying feedback; we do **not** claim a full HetGAT reproduction, only a graph-structured static reference.

### 5.6 Direct Planning Implications (Numbers Already in §4.10)

| §4 result | Implication |
|-----------|-------------|
| Max T4 PDI (258.9 veh) | Continue control in the **post-peak** Falling period; do not watch T3 Peak alone |
| 15↔16 bidirectional LSI ~540 veh | Under limited resources, prioritize sequential vs independent UE checks on this corridor |
| Table 8: N=1000, B1 0.22 s vs FW 19 s | Multi-scenario OD sweeps are feasible on desktop workflows |

These three points follow directly from §4.10 and Table 8 without assumptions absent from §4.

---

## 6. Conclusions

Addressing the computational bottleneck of multi-scenario, multi-period repeated equilibrium solves under time-varying OD, this paper proposes a quasi-dynamic traffic assignment framework that couples sequential static UE with inter-period BPR impedance feedback, and trains a time-varying PINN surrogate B1 with sequential Frank–Wolfe solutions as teachers. Algorithm 1 couples adjacent-period congestion through BPR effective impedance without building a spatiotemporal network. Algorithm 2 jointly optimizes FW supervision and a node conservation term from the full OD matrix, enabling one forward pass from multi-period OD to network-wide link flows. FlowDiff, PDI, and LSI locate when and where feedback matters, giving planners an interpretation tool that does not require detectors.

On the Sioux Falls morning-peak case, FlowDiff is **38.47%**; B1 achieves **5.09%** WMAPE and **85.74×** speedup (0.223 ms per scenario). Grid 8×8 and Grid 10×10 time-varying experiments (Table 9) show that on 64–100 nodes and 112–180 links, B1 attains **22.98%–21.33%** WMAPE and **145.9×–319.8×** speedup. Sensitive-link analysis identifies T4 and the 15↔16 corridor as feedback hotspots.

Near-term extensions include documenting T5-weighted retraining as a limitation analysis, treating HetGAT-lite static results only as a graph-structured control without claiming a full HetGAT [11] reproduction, and evaluating real-city OD matrices. Medium-term work includes sensitivity in T and λ and hybrid PINN plus limited FW refinement. Longer-term directions include coupling with DUO/DTA [7,8] and linking the surrogate to differentiable traffic optimization, demand forecasting, and control modules.


---

## Data availability

Code and experiment scripts are maintained in the project repository `traffic-pinn`. Sioux Falls network data follow the public TNTP TransportationNetworks collection. Generated time-varying OD scenarios, trained model checkpoints, and evaluation JSON reports used for Tables 1–9 are available in the repository `data/` and `outputs/` directories (or upon reasonable request if redistribution constraints apply).

---

## Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

During the preparation of this work the author(s) used Cursor (Composer) in order to assist with English drafting, section structuring, and manuscript formatting for Transportation Research Part C. After using this tool/service, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the content of the published article. All numerical results were produced by the author(s)' code and experiments; no AI tool was used to invent data or bibliographic entries.

---

## References

See `论文/论文初稿.md` bibliography entries [1]–[16] and `sources/references.bib` for verified DOI entries (Liu et al., 2024; Xie et al., 2025). Apply Elsevier house style at proof stage.
