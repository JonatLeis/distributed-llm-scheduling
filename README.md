# Scheduling Optimizations for Distributed LLM Training

**A note on authorship and tooling.** The contributions presented here are my own work: the tabular schedule abstraction, the Mixture-of-Experts modelling, and the analysis and results were designed and carried out by me, built on top of an existing simulation framework rather than the framework itself. The ideas and techniques come from my coursework and my own research. The README and figures were prepared for publication with AI assistance, under my review and correction. The substance is mine, and AI helped me present it clearly.

> A simulation-based study of how pipeline schedules, communication and memory interact when training large language models across many devices.

Training a modern LLM means spreading the work across thousands of accelerators, and at that scale runtime is no longer set by local compute alone — it is set by communication overhead, schedule-induced idle time (pipeline bubbles) and how long activations have to be held in memory. These effects interact in ways that are hard to predict on paper and expensive to measure on real hardware. This work sits in the middle ground: I extended a graph-based **simulation framework** for distributed training and used it to compare four pipeline schedules and Mixture-of-Experts parallelism under controlled, explicitly stated assumptions.

The central result is that **there is no universally best schedule.** A schedule's ranking depends on the communication-to-computation balance of the target system, and a structural advantage that looks decisive on paper can vanish — or reverse — once communication is actually simulated.

![Bidirectional Chimera schedule, S = 8](figures/chimera_pp8_ub8_midmid_theoSchedule.svg)

---

## Highlights

- **Built a generalized, tabular schedule abstraction** that separates schedule *policy* from execution-graph *mechanism*, so a new schedule is a table rather than a rewrite — and that makes activation lifetimes explicitly traceable for the first time in the framework.
- **Added Mixture-of-Experts and expert-parallel modelling**, capturing expert placement and routing load as a structured workload assumption (`focused` worst case vs. `balanced` best case) without needing token-level simulation.
- **Found that schedule rankings are not abstraction-invariant.** Published bubble-ratio formulas are accurate for GPipe and 1F1B but systematically too optimistic for Chimera (e.g. 15.8 % predicted vs. 26.2 % measured at `S=8, B=16`).
- **Mapped the communication-to-computation crossover** for Chimera vs. 1F1B across a 3×3 grid of compute and network regimes — Chimera wins at low microbatch counts but loses once communication dominates, and the exact crossover point shifts predictably with the system.
- **Tested an original idea — asymmetric stage placement — and reported the honest result:** no improvement to the global per-device memory peak (the only bottleneck that matters), but a narrow, well-characterized runtime gain (up to 5.3 %) in shallow pipelines with cheap communication.

---

## A few of the numbers

At `(S, B) = (8, 8)` on the baseline system, Chimera's bidirectional structure cuts the simulated idle ratio from **46.9 % to 34.5 %** and iteration time from **73.1 s to 59.3 s** — but by `B = 64` the ranking has flipped and the unidirectional 1F1B is faster. On a communication-bound system the flip happens as early as `B = 16`.

Chimera also halves peak activation memory at low `B` (**9.41 → 4.70 TiB**), at the cost of doubling per-device parameter memory through block duplication — which is why its advantage is most convincing precisely in the low-`B` regime where its runtime benefit also survives.

The full reasoning, all tables and the trace figures are in the detailed writeup.

📄 **[Read the full writeup → `Portfolio_Thesis_Summary.md`](Portfolio_Thesis_Summary.md)**

---

## Repository contents

| Path | What it is |
|---|---|
| [`Portfolio_Thesis_Summary.md`](Portfolio_Thesis_Summary.md) | The detailed engineering writeup — problem, framework extensions, six findings, scope and limitations |
| `figures/` | Schedule tables and simulation traces referenced throughout the writeup |
| `README.md` | This page |

---

## Schedules and concepts covered

**Pipeline schedules:** GPipe · 1F1B · Chimera (bidirectional) · Hanayo (wave-based)
**Parallelism dimensions:** pipeline, data, tensor and expert parallelism, and how they compose inside an abstract worker
**Metrics:** structural bubble ratio · simulated compute-idle ratio · iteration time · per-device parameter and peak-activation memory · a residual communication-overhead indicator

---

## Scope and honest limitations

The conclusions are **comparative statements within the model**, not calibrated predictions for one specific production cluster. To keep pipeline effects interpretable, data and tensor parallelism are fixed to one and the embedding layer is excluded from placement. Activation-memory figures are modelled upper bounds under a single consistent accounting rule rather than measured HBM occupancy, and MoE routing is captured as a structured workload assumption rather than a token-accurate process. These caveats constrain how literally the absolute numbers should be read, but not the comparative trends — and stating them plainly is part of what makes those trends trustworthy.

> **Confidentiality:** the simulation framework used in this work ("Graphculon") is a proprietary, unreleased internal research framework. This repository describes it only at the level of abstraction documented in the submitted thesis and contains no internal implementation details. The full thesis PDF is available on request.
