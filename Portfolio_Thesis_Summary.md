# Scheduling Optimizations for Distributed LLM Training
### A simulation-based study of how pipeline schedules, communication and memory interact

> **In one sentence:** I extended a graph-based simulation framework for distributed LLM training and used it to compare pipeline schedules (GPipe, 1F1B, Chimera, Hanayo) and Mixture-of-Experts parallelism across a controlled grid of system regimes — and found that schedule rankings are *not* abstraction-invariant but are governed by the communication-to-computation balance of the target system.

*A note on confidentiality: the simulation framework used in this work ("Graphculon") is a proprietary, unreleased internal research framework. This summary describes it only at the level of abstraction documented in the submitted thesis and contains no internal implementation details.*

---

## The problem

Modern large language models can no longer be trained on a single device. Once training is spread across thousands of accelerators, total training time stops being a function of local compute throughput and memory bandwidth alone. Instead it becomes dominated by a different class of effects: cross-device communication overhead, synchronization, and the idle periods that a pipeline schedule introduces — the so-called pipeline bubbles. A fourth, easily overlooked factor is activation retention, meaning how long the activations produced during a forward pass must be kept in memory before the corresponding backward pass finally consumes them.

What makes distributed training genuinely hard to reason about is that these effects do not act independently. Communication overlaps with compute in ways that depend on the schedule; activation lifetimes depend on the order in which microbatch phases execute; and the relative cost of communication versus compute shifts the balance between all of them. The combined behaviour is difficult to predict from closed-form analysis, yet the obvious alternative — running large-scale experiments on real hardware — is expensive, slow to iterate, and hard to keep controlled when the goal is to compare many configurations under identical assumptions.

Simulation and execution modelling occupy the useful middle ground between these two extremes. They allow controlled design-space exploration while still representing compute, communication and data dependencies explicitly. This thesis builds on exactly that idea, using a graph-based modelling framework that constructs execution representations of distributed training and estimates quantities such as timing and memory usage from configurable system parameters.

The work is organised around three research questions. First, how can such a framework be extended to model modern training scenarios more faithfully — in particular flexible pipeline schedules and sparse Mixture-of-Experts architectures? Second, how do prominent pipeline schedules actually compare once they are evaluated across multiple abstraction levels and across different system regimes? And third, can a deliberately *asymmetric* stage distribution improve a Chimera-style bidirectional pipeline, either by relieving memory pressure or by reducing runtime?

---

## What I built

Before any meaningful comparison was possible, the framework itself needed two extensions.

### A generalized schedule abstraction

In its original form the framework tied schedule logic tightly to execution-graph construction, so that every new schedule effectively required reimplementing the graph-building machinery from scratch. I refactored this into a uniform **tabular abstraction** in which rows correspond to workers, columns correspond to discrete time steps, and each cell encodes the microbatch phase executed at that point — forward, activation-gradient, weight-gradient, optimizer step, or optional recomputation. An empty cell is simply idle time, which means the abstraction makes pipeline bubbles structurally explicit rather than hiding them.

A deliberate design choice was to split the backward pass into separate activation-gradient (`agrad`) and weight-gradient (`wgrad`) phases. This separation does real work: it lets the model express overlap between gradient communication and weight-gradient computation, and it naturally accommodates the common assumption that a backward pass costs roughly twice a forward pass. The deeper benefit of the whole abstraction, though, is that it cleanly separates *policy* from *mechanism*. The schedule policy lives entirely in the placement of tokens in the table, while the mechanism that turns a table into an execution graph is shared across all schedule families. Introducing a new schedule therefore no longer means rewriting graph construction — it means writing down a table and, at most, a few schedule-specific rules that cannot be inferred from the table alone, such as the parameter duplication that Chimera requires. Legacy schedules remain usable through an adapter layer that translates them into the new representation, so old and new schedule families run through one common evaluation workflow.

One detail matters more than it first appears. A "worker" in this abstraction is not necessarily a single accelerator; it is an abstract execution unit that may itself contain further parallelism dimensions. Tensor parallelism and expert parallelism are modelled *inside* the worker rather than as additional scheduling dimensions above it. This keeps schedules structurally comparable even when the internal execution of a worker becomes considerably more complex, and it is what makes reasoning about composite parallelism tractable at all. As a side effect, the table becomes the single source of truth for execution-graph construction and makes activation lifetimes directly traceable — the prerequisite for ever talking sensibly about peak memory per schedule.

### Mixture-of-Experts and expert parallelism

The second extension brings sparse MoE structure to the graph level. An MoE layer is represented as a router subgraph together with an expert subgraph that is replicated once per expert, with explicit communication nodes surrounding the expert computation. Because the framework does not model individual tokens, exact token-level routing is out of reach; instead I model routing as a *structured workload assumption*. A top-K load approximation maps experts onto an expert-parallel group, identifies a representative bottleneck device, and activates an effective number of experts there according to the chosen routing regime. A "focused" regime concentrates load on a single bottleneck device and represents the worst case, while a "balanced" regime spreads load as evenly as possible and represents the best case. Inactive experts are kept structurally present in the graph — so that parameter memory accounting stays honest — but their FLOPs are set to zero. This is an intentional trade-off: it captures the systems intuition that expert-parallel execution is constrained by the busiest part of the group, without pretending to a token-level fidelity the framework cannot honestly claim.

---

## The most interesting findings

### Abstraction level changes the answer

The evaluation deliberately looks at each schedule through three progressively richer lenses: a closed-form formula taken from the literature, the instantiated schedule table, and finally a communication-aware trace simulation. The point of doing this is to discover where these views agree and, more importantly, where they diverge.

For GPipe and 1F1B they agree perfectly — the published formulas coincide exactly with the instantiated tables across the whole microbatch range, so the formulas are reliable structural summaries for those families. For Chimera they do not. The bubble-ratio formula reported in Chimera's own paper turns out to be systematically too optimistic once the schedule is instantiated as a concrete table.

| Configuration $(S,B)$ | Bubble ratio from formula | Bubble ratio from instantiated table |
|---|---|---|
| $(8,16)$ | 15.789 % | **26.154 %** |
| $(4,16)$ | 5.882 % | **12.727 %** |

The gap cannot be explained away by a different bidirectional pattern or a different cost normalization, because the instantiation preserves both. The practical consequence is that the published closed form overstates Chimera's structural advantage, and any fair comparison has to take the instantiated table — not the formula — as the communication-free baseline.

What this really illustrates is the danger of trusting a structural number on its own. A low bubble ratio on paper is not a performance guarantee. The step that exposes this is the move from pure structure to simulated execution, and it is worth seeing visually. The first figure shows the structural schedule table for 1F1B together with the activations held live on two representative workers; the second shows exactly the same configuration after it has been refined into a trace, with compute events on the worker lanes and inter-worker communication made explicit between them.

![1F1B schedule table and activation distribution](figures/1f1b_pp4_ub8_midmid_theoSchedule.svg)

![1F1B simulation trace with explicit communication](figures/1f1b_pp4_ub8_midmid_timeline.svg)

The difference between these two pictures is precisely what the rest of the study exploits. The table isolates structural schedule effects; the trace reveals what happens to those effects once communication actually has to be paid for.

### Two structurally different schedules, one critical path

A result that is initially surprising but turns out to be perfectly consistent with the model is that GPipe and 1F1B are indistinguishable in both idle ratio and iteration time across the entire set of measurements. The reason is that they share the same critical path. Iteration time is determined by the time until the first microbatch reaches the last stage, the fully utilized execution window of that last stage, and the time until the final gradient returns to the first stage. GPipe and 1F1B differ only in the *order* in which forward and backward microbatches flow through the pipeline, not in this overall meta-pattern, so with balanced stages their modelled runtime and idle ratio coincide exactly.

This does not make the choice between them irrelevant — it relocates it. Since runtime is identical, the reason to prefer 1F1B is entirely a memory argument, which leads directly to the memory results below. The broader lesson is a familiar one in performance work: when two designs share a bottleneck, optimizing within that bottleneck is wasted effort, and the real decision has to be made on a different axis.

### The communication-to-computation crossover

This is the heart of the thesis. Chimera's bidirectional structure gives it a genuine advantage at low microbatch counts, but that advantage is fragile and disappears — or reverses — once communication begins to dominate. On the baseline system at $(S,B)=(8,8)$ the difference is striking:

| Schedule | Simulated idle ratio | Iteration time |
|---|---|---|
| 1F1B | 46.886 % | 73.14 s |
| **Chimera** | **34.512 %** | **59.32 s** |

By $B=64$ on the same system the ranking has flipped: Chimera now sits at 16.322 % idle and 51.65 s, while 1F1B reaches 10.211 % and 48.13 s. The point at which this crossover happens is not a fixed property of the schedule — it is set by the system regime. On a communication-unfriendly system (slow network, fast compute) the crossover arrives as early as $B=16$, and at $(8,256)$ on that system Chimera reaches 16.010 % idle against just 7.888 % for 1F1B. The residual communication overhead that simulation exposes beyond the structural baseline, which the study tracks as a dedicated metric, is 12.980 percentage points for Chimera versus only 5.226 for 1F1B. The mechanism behind this is concrete: Chimera's two opposing pipelines produce colliding communication phases between the central stages, and those collisions have to be processed sequentially, throttling one pipeline direction whenever communication is expensive.

Pulling the full grid together, the crossover — the smallest microbatch count at which Chimera stops winning — moves in a clear and interpretable way:

| $S$ | Network tier | Fast compute | Baseline compute | Slow compute |
|---|---|---|---|---|
| 4 | any | 16 | 32 | 256 |
| 8 | fast / baseline | 16 | 64 | 64 |
| 8 | slow network | 16 | 32 | 64 |

Notably, idle ratio and runtime rank the two schedules identically across all nine systems — the crossover always lands at the same microbatch count whichever metric you read it from. The conclusions that survive across the whole grid are the robust ones: Chimera is fastest at $B=8$ on every system tested, the unidirectional schedules are fastest once $B \geq 64$ on every system, and the region in between ($B \in \{16, 32\}$) is genuinely regime-dependent rather than universal. The honest way to state the result is therefore not "schedule X is best" but "schedule X wins below a microbatch threshold, and that threshold shifts with the cluster's communication-to-compute ratio."

### Memory tells a different story

Memory often disagrees with runtime, and looking at it separately is what makes the trade-off legible. On the baseline system at $S=8$:

| $(S,B)$ | Schedule | Parameter memory [GiB] | Peak activation memory [TiB] |
|---|---|---|---|
| $(8,8)$ | GPipe | 10.253 | 9.406 |
| | 1F1B | 10.253 | 9.406 |
| | **Chimera** | **20.506** | **4.703** |
| $(8,256)$ | GPipe | 10.253 | 9.406 |
| | 1F1B | 10.253 | 0.551 |
| | Chimera | 20.506 | 0.478 |

GPipe shows the expected flat profile: as the microbatch count rises each microbatch's activations shrink, but proportionally more of them are held simultaneously, so the peak stays constant. Both 1F1B and Chimera reduce activation retention by starting backward work earlier, and Chimera is the most activation-efficient of the three — at $B=8$ it halves the peak relative to GPipe and 1F1B. It pays for this with parameter duplication, doubling per-device parameter memory. At large $B$ the picture compresses: 1F1B and Chimera both drive activations down to roughly five to six percent of GPipe's, at which point the remaining gap between them is small next to Chimera's fixed parameter cost. The upshot is that Chimera's memory advantage is most persuasive in exactly the same low-$B$ regime where its runtime advantage also survives simulation — the two arguments reinforce each other rather than competing.

It is worth being explicit about the absolute numbers. The terabyte-scale activation figures are modelled upper bounds under one consistent accounting rule; they deliberately ignore implementation-specific savings such as kernel fusion or allocator reuse, and they are meaningful as *comparative* quantities rather than as literal claims about HBM occupancy.

### A negative result worth having: asymmetric stage distribution

Every standard schedule assumes a symmetric stage distribution, where each worker in a directional pipeline holds the same number of blocks. I wanted to test that assumption rather than inherit it. Since early workers tend to retain activations for the longest interval, it seemed plausible that giving them *fewer* blocks would relieve their local memory pressure without changing how many parameters each device stores.

The concrete intervention was a 1:2 asymmetry within each directional pipeline of Chimera — the early half of a pipeline receives one third of the blocks and the late half receives two thirds, mirrored in the opposite direction so that every physical device still stores the same total number of blocks. At $S=4$, for instance, the balanced placement of $[30,30,30,30]$ becomes $[20,20,40,40]$ together with its mirror. The two traces below show standard Chimera on top and the asymmetric variant below it, for $(S,B)=(4,8)$: the asymmetric placement visibly shortens the early stages and lengthens the later ones while keeping the per-device block count fixed.

![Standard Chimera trace](figures/chimera_pp4_ub8_midmid_simTrace.svg)

![Asymmetric Chimera trace](figures/unbchimera_pp4_ub8_midmid_simTrace.svg)

For memory the answer was a clear no. The asymmetry does lower the minimum activation-holding burden across workers — some stages genuinely hold fewer activations — but it never lowers the *global maximum*, which is the only quantity that matters for feasibility on a homogeneous training system. The bottleneck either stays put or, when it does move, moves to a heavier late stage and gets worse:

| $(S,B)$ | Schedule | $H_{\min}$ | $H_{\max}$ | Total peak [TiB] |
|---|---|---|---|---|
| $(4,8)$ | Chimera | 90 | 120 | 8.99 |
| | Unbalanced | 120 | **180** | **13.40** (+49.1 %) |
| $(4,16)$ | Chimera | 150 | 180 | 6.77 |
| | Unbalanced | 140 | 180 | 6.77 (unchanged) |
| $(8,128)$ | Chimera | 195 | 210 | 1.04 |
| | Unbalanced | 140 | 210 | 1.04 (unchanged) |

This is, to me, the most valuable single result in the study, precisely because it is negative. A placement rule can look entirely sensible when you watch it relieve individual workers, and still fail under the one criterion that governs whether the job fits in memory at all — the global maximum over workers. Local relief is not global improvement. Any load-balancing or placement strategy has to optimize the bottleneck worker explicitly rather than trust an average or a local heuristic.

Runtime, however, told a more encouraging and more nuanced story. At $(S,B)=(4,16)$ the asymmetric variant is faster on all three systems, and the size of the gain depends on how communication-bound the system is:

| System | Runtime improvement at $(4,16)$ |
|---|---|
| fast network / slow compute | **5.26 %** |
| baseline | **3.75 %** |
| slow network / fast compute | **1.38 %** |

The window is narrow, and the traces explain why. When communication is cheap the unbalanced pipeline fills faster — shrinking the bubbles at the start of execution — and drains faster, which makes the bubbles at the end relatively smaller too. When communication is expensive, the upstream and downstream pipelines fail to interleave cleanly and the resulting idle time eats the structural gain. The pair of figures below makes this visible, contrasting Chimera (top) with the asymmetric variant (bottom) on a compute-bound system where the asymmetry pays off.

![Chimera, fast network / slow compute](figures/ch6_chimera_fastslow.svg)

![Asymmetric Chimera, fast network / slow compute](figures/ch6_unb_fastslow.svg)

So the asymmetric placement is best understood not as a generally improved Chimera but as a candidate for limited runtime gains in shallow pipelines with low microbatch counts — and the fact that a better structural bubble ratio only *sometimes* survives simulation is itself one of the recurring lessons of the work.

### Expert parallelism: residency drives memory, active experts drive compute

A focused single-layer validation — hidden size 4096, feed-forward size 4×4096, 25 experts, batch 16, sequence length 2048 — confirmed that the MoE extension behaves sensibly under the parameters it is meant to control. Memory on the bottleneck worker is almost entirely determined by the number of experts resident there, independent of routing, because inactive experts still hold their parameters. Raising the expert-parallel degree from one to eight drops the bottleneck worker's residency from 25 experts to 4 and its expert-block memory from 244.15 GiB to 39.06 GiB. Compute, measured in GFLOPs, instead follows the number of *executed* experts — the active routed experts plus the always-active shared experts — and does so almost exactly linearly. The two routing regimes therefore differ not in per-expert cost but in how many experts land on the bottleneck worker. The clean separation between parameter residency, which sets memory, and active load, which sets compute, is exactly the accounting one needs to reason about expert placement and load balance.

---

## What the work establishes — and what it does not

Stepping back, the contributions fall into three layers. There is an implementation contribution: a framework that now represents schedule structure explicitly and supports MoE and expert-parallel execution, making it usable for modern sparse architectures. There is a methodological contribution: the demonstration that schedules must be compared across several abstraction levels *and* several system regimes, because structural bubble ratio on its own is misleading and communication-aware simulation is necessary to interpret structural claims responsibly. And there is an empirical contribution: no schedule is universally best. 1F1B emerges as the robust unidirectional baseline, matching GPipe's runtime while improving its memory behaviour; Chimera is attractive in a narrow low-microbatch regime; Hanayo is strong within its intended $B=S$ configuration — beating Chimera on eight of nine systems at $(8,8)$ — yet remains vulnerable to communication-bound systems in the same way Chimera does. Layered on top of all this is the asymmetric-Chimera case study, an honest evaluation of an original idea that yielded no memory benefit but a precisely characterized runtime one.

I have tried to be equally clear about the limits. The results are comparative statements within the model, not calibrated predictions for a specific production cluster. Data and tensor parallelism are deliberately fixed to one so that pipeline effects can be isolated, and the embedding layer is excluded from placement; the activation-memory figures are modelled upper bounds rather than measured HBM usage; and MoE routing is captured as a structured workload assumption rather than a token-accurate simulation. None of these caveats undermine the comparative trends, but they do constrain how literally the absolute numbers should be read, and stating them plainly is part of what makes the trends trustworthy.

The directions I consider most worthwhile follow naturally. The cost model would benefit most from calibration against real kernel shapes and a more realistic communication model — precisely the areas where the present work has to remain cautious. The schedule conclusions should be revalidated with data, tensor, pipeline and expert parallelism combined rather than isolated, since real training almost never uses any one of them alone. And in the longer term, the tabular schedule abstraction is exactly the kind of structured representation that an automatic schedule search could optimize over, with objectives defined directly in terms of simulated runtime and global peak memory. The negative memory result is genuinely useful there, because it says such a search must optimize the bottleneck worker explicitly rather than rely on local balancing heuristics.

If there is one idea the thesis is built to demonstrate, it is that schedule intuition is only trustworthy once it has survived communication-aware simulation — and that even a negative result becomes useful design knowledge the moment the bottleneck is defined correctly.

---

*This summary distills the most interesting results of my master's thesis, "Scheduling Optimizations for Distributed LLM Training." The full thesis, including all derivations, datasets and figures, is available on request.*
