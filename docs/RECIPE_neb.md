# Recipe — locate the true the test system transition state with a 0 K saddle search (CI-NEB)

**Why this instead of a committor.** The min0→min4 barrier is real and large (~0.5–0.9 eV, see
`analysis_outputs/INTERPRETATION.md`). A barrier that high is uncrossable in a short unbiased shot at
any accessible temperature (10 K → frozen/deterministic; 300 K → the cluster is fluxional and wanders),
so the committor never gives a clean 50/50 — you'd have to start within ~meV of the col. A **climbing-
image NEB (CI-NEB)** finds the saddle directly, temperature-free, and handles the asymmetry natively.
This is *advisory* guidance for you to run in your own CP2K/DeePMD setup — we don't author or run your
inputs; send us the result and we'll analyze it.

## Inputs
- **Endpoints:** geometry-optimize the two minima first (own `RUN_TYPE GEO_OPT` with the DeePMD
  FIST force-eval), starting from the fes2xyz extractions
  `analysis_outputs/structures_pathway/wp0_min0_rank0.xyz` (min0) and `wp1_min4_rank0.xyz` (min4).
  Use the *optimized* geometries as the band endpoints (NEB endpoints must be relaxed minima).
- **Potential:** the same `graph.pb` DeePMD model + `&FORCE_EVAL METHOD FIST / &MM &FORCEFIELD
  &NONBONDED &DEEPMD` block you already use, and the same non-periodic 30 Å cell.

## CP2K BAND (CI-NEB) — the sections that matter (not a drop-in input)
```
&GLOBAL
  RUN_TYPE  BAND
&END
&MOTION
  &BAND
    BAND_TYPE           CI-NEB      # climbing image finds the saddle exactly
    NUMBER_OF_REPLICA   10          # ~8–12; endpoints + intermediates
    K_SPRING            0.05        # a.u.; tune if the path is kinky/stiff
    ALIGN_FRAMES        T           # remove rigid rotation/translation between images (free cluster!)
    ROTATE_FRAMES       T
    &CI_NEB
      NSTEPS_IT         5
    &END
    &OPTIMIZE_BAND
      OPT_TYPE          DIIS        # or MD; converge the band
      &DIIS
        MAX_STEPS       500
      &END
    &END
    &REPLICA               # ... one &COORD or COORD_FILE_NAME per replica ...
    &END
    # endpoint replicas = optimized min0 and min4; CP2K interpolates the rest if you give just the ends
  &END BAND
  &PRINT &RESTART &END &END
&END MOTION
```
Key points:
- **`ALIGN_FRAMES`/`ROTATE_FRAMES` = T** — essential for a free cluster, or global rotation/translation
  contaminates the path (the same reason committor shots need COM linear+angular-momentum removal).
- Converge tightly; CI-NEB drives the highest image to the saddle (force → 0 there).

## Read-out (what to send us)
1. The **energy of each replica** → the barrier = max(image energy) − min0 energy (the true PES
   barrier, to compare against the FES ~0.47 eV and settle the ~1.8× gap).
2. The **saddle (climbing-image) structure** as `.xyz`.
3. (Optional but ideal) a **vibrational analysis** (`RUN_TYPE VIBRATIONAL_ANALYSIS`) at the saddle —
   a genuine first-order TS has **exactly one imaginary frequency**; that confirms it's a real saddle.

## Then, on our side
- We project the saddle onto (ln_surf_space, lnlq6) and compare to the fes2xyz CV-saddle — if they
  differ a lot, the 2 CVs don't capture the reaction coordinate.
- We reconcile the barrier with the FES and record the honest number.
- If you also want a committor sanity check, hand us the NEB saddle + a few shot trajectories launched
  from it and `scripts/analyze_committor.py` will classify them and propose bisection candidates.

## Alternative (single-ended): dimer / min-mode
If NEB is awkward, a **dimer** (min-mode following) search started from `path_s1_rank0.xyz` will walk
uphill to the nearest saddle. CP2K exposes this via `&BAND BAND_TYPE ...`/transition-state tools or you
can use ASE's `MinModeAtoms` with the DeePMD ASE calculator. NEB between the two minima is more robust
because it guarantees the saddle connects min0 and min4.
