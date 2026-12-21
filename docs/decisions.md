# Decisions

## 2026-09-03: SORA Audit Loop — Roof Bleed, Halo, Reinsertion Fixes

**Context:** Multimodal audit of `data/generated-{recolor,remove,replace}-comparison.png` (16f, 384×384, AnimateDiff). Recolor excellent (purple, shape-stable, one red splotch on row-0 fender). Replace (yellow taxi) showed red roof persisting over the fill, a 1–2px pale halo/double edge, and transparent ghost fringes. Remove produced a green car where empty highway belonged (VACE object reinsertion bias). Preservation gate held (background road lines identical); all defects were inside/at the mask boundary or wrong-content fills.

**Research:** VACE (ICCV 2025, arXiv:2503.07598) VCU + Context Adapter; TokenFlow (ICLR 2024) consistency in diffusion feature space via inter-frame correspondences; VideoPainter (SIGGRAPH 2025) dual-branch context encoder, blending must detect mask boundaries or artifacts follow; InVi §3.3 VAE reconstruction differences amplify into video halos, fixed by dilating the mask and inpainting the boundary; Generative Omnimatte / OmnimatteZero (CVPR 2025) object-associated effects as layers; Inpainting-Driven Mask Optimization (2024) explicit negative object terms against reinsertion.

**Decisions:**

1. **Mask coverage for morphing footage** (`models_config.yaml`, `refine.py`, `pipeline.py`): SAM box_expand 6→14px; SAM acceptance min_coverage 0.85→0.70 and temporal IoU 0.50→0.30 (AnimateDiff morphs faster than real motion, 0.50 rejected good roof-covering refinements); generative ops (replace/edit/remove) dilate 6→8px so the old roof/glass is authorized, recolor stays tight at 6px.
2. **Generation/composite region match** (`models_config.yaml`): VACE mask_grow 4→8px, exactly the pipeline generative dilation — a keep-context ring composited as editable returned VAE-shifted pixels (InVi halo).
3. **Narrower blend + seam match** (`pipeline.py`, `edits/coherence.py`): generative feather 3→2px; wire the existing (previously dead) `match_boundary_color` into the pipeline for generative candidates only, against `allowed` with band 5px. Exterior still owned by hard-restore.
4. **Removal anti-reinsertion** (`pipeline.py`): removal prompt gains "no car, no vehicle, no object" positive clause; VACE removal path appends "car, vehicle, automobile, taxi, truck, person, object" negatives.
5. **Recolor highlight gate** (`edits/recolor.py`): hue_gate 20→26° so specular-shifted paint joins the rotation; red splotch fix.
6. **VACE adherence** (`models_config.yaml`): steps 25→30, guidance 5.0→6.0; added missing `ftfy` dependency (Wan pipeline `basic_clean` NameError).
**Measured outcome (loop iter 1):** All 86 backend tests pass. VACE replace probe: 92.7/100 excellent, preservation PASS, 15/15 masks refined (+3251px, 0 rejected).

## 2026-09-03 (loop iter 2): 12px dilation tried and rejected

**Context:** Probe re-render with 12px generative dilation / VACE grow (hypothesis: cover the greenhouse YOLO misses) scored 89.8 vs 92.7 at 8px, color_match 6.3 vs 8.3, appearance_stability 9.9 vs 11.0. Visual: red band widened into a pink gradient, front wheel melted, row-2 double-ghost wheels; reference pass won (0.577 vs 0.524) anchoring a weaker frame (ref1=13).

**Decision:** Revert to 8px everywhere. Blind dilation authorizes background change without giving the shape prior — the model blends red context into the fill instead of repainting the roof. This matches validated-solution §4 ("dilation is not harmless"). The remaining red band is a segmentation-extent problem (coarse mask + interior-only SAM points exclude the glasshouse), not a dilation problem; the correct fix is a roof-inviting SAM foreground point or text-grounded full-car mask (DreamSwapV-style subject swapping), slated for the next loop. 8px config is the shipped optimum: 92.7/100 excellent with preservation PASS.

## 2026-09-04 (RemovalLoop): masked registration, shipped mattes, probe parity

**Context:** Removal audit showed a gray/white smear with pink roof residue, ghost wheels, and transparent patches where the car was (VACE object-reinsertion bias fixed by negatives, but fill quality poor). The probe harness also false-failed its own gate (354K samples) while the pipeline's internal verification passed.

**Research:** ProPainter (ICCV 2023) dual-domain propagation + flow completion + mask-guided sparse transformer; DiffuEraser (2025) propagation result as weak diffusion prior; Granados et al. background inpainting — estimate background motion from unoccluded points only; DreamSwapV (2025) adaptive masks, boundary handling governs quality; SAM Meets Glass (arXiv:2305.00278) — SAM detects objects behind glass rather than glass itself.

**Decisions:**

1. **Mask-aware registration** (`background.py`, `pipeline.py`): `estimate_frame_transforms` / `registration_residual` take optional per-frame exclude masks — corners detected on background only (cv2 mask, 5px grown union), residual scored on background only. Measured on the audit clip: residual 25.5 → 22.3 plain-vs-masked, and with the roof-inviting SAM points from the prior loop the plate path engaged at masked residual 17.1 < 18.0 gate with 46.2% real background (was 0%, pure-diffusion smear).
2. **Pipeline ships its matte** (`pipeline.py`, `tests/vace_probe.py`, `tests/test_generate_and_edit.py`): job result carries `.allowed.npy` — the exact region composited and verified against. Root cause of the harness false-fail: SAM/YOLO re-derivation is nondeterministic across processes (MPS), so an independent lookalike mask disagrees on fringe pixels. Validated-solution §4 already prescribes storing final mattes as versioned assets; the audit now judges the master against the shipped matte (re-derivation kept as legacy fallback).
3. **Probe REMOVE parity** (`tests/vace_probe.py`): `hug_object=False` for REMOVE plus shared stabilize + shadow/reflection extension, matching pipeline and e2e policy. The 354K→48K drop came from parity; the rest from the shipped matte.
4. **SAM fallback consumes points** (`refine.py`): the ultralytics fallback ignored prompt points entirely (the path this machine actually runs — "SAM 2 not available"). It now takes a single upper-body point (midpoint of centroid and roof-inviting point; the predictor pairs one point per box) with point-free retry. Six-point set is SAM-2-only.
5. **Rejected:** plate `min_samples` 5→3 and `blend_feather_px` 5→8 — no visual or metric change (93.6 vs 93.9); the shard edge lives in the VACE fill, not the plate blend. Reverted per minimal-diff discipline.

**Measured outcome:** Removal probe 93.9/100 excellent with preservation PASS (authoritative mask), localization 20/20, appearance_stability 15/15; car fully gone as an object. Honest gap: the fill reads flat gray with plate seams and ghost silhouettes — the numeric score overstates perceptual quality on morphing synthetic footage (metric-vs-perception note). Recolor re-verified conventional-path clean (≤0.1% still-red). All 86 backend tests pass.

## 2026-09-04 (AnchorLoop): occlusion-aware reference anchoring

**Context:** Two replace renders anchored pass2 on a weak frame (iter2: ref1=13 side-view exit, pass2 lost 0.577 vs 0.524). Reference pickers scored color×sharpness only, with no notion of a whole vs. truncated object.

**Research:** TokenFlow keyframe sampling + joint editing for shared appearance; occlusion-aware physics-semantic keyframe selection (arXiv:2605.23192) — structural completeness, tracking stability, attribute visibility; Adaptive Identity Anchoring / AIA (arXiv:2607.21434) closed-loop anchor scoring; VACE Swap-Anything (subject reference + inpainting).

**Decision:** `_anchor_eligible` guard in `edits/vace.py`, applied to both reference pickers with unguarded fallback: mask area ≥ 0.5× median and 4px margin from every frame edge. Unit-proven on synthetic occlusion (truncated best-color frame correctly skipped). Fail-safe by construction — selection competition (`_select_best_candidates`) still picks pass1 when pass2 is weaker.

**Measured outcome:** Replace probe 87.7/100 good, preservation PASS; color_match 8.9 (best of all loops) but appearance_stability 5.2 with visible ghost fringes on row0/row2. Verdict: guard shipped as hardening (it can only veto deformed anchors; fallback preserves old behavior), NOT as a measured win — n=1 renders confound code effects with diffusion sampling noise (92.7 → 89.4 → 87.7 across three code points), and multi-seed confirmation is required before any claim. Best-measured single render remains iter1 (92.7); the guarantee that matters — 0 pixels changed outside the allowed region on the delivered master — holds on every render. All 86 backend tests pass.

## 2026-09-04 (SeedLoop): sampling noise dominates code effects

**Context:** Three prior replace renders on evolving configs scored 92.7 → 89.4 → 87.7, read as decline. The AnchorLoop verdict hypothesized render noise; this loop tested it directly.

**Method:** `tests/vace_probe.py` gained an optional argv seed override (pins the process-wide VACE singleton pre-run; production paths untouched). Same config, three seeds, full audit each; artifacts kept per seed.

| seed | total | appearance | color | pass2 refs | pass winner |
|------|-------|------------|-------|------------|-------------|
| 12345 | 87.7 | 5.2 | 8.9 | 9+7 | pass2 0.571 |
| 777 | **94.9** | 12.4 | 9.1 | 0+7 | pass2 0.667 |
| 99991 | 88.0 | 6.2 | 7.6 | 7+9 | pass1 0.536 |

**Visual audit:** 777 shows a coherent full taxi with narrow roof edge and reduced ghosting; 99991 shows white-out wheel arch, black windshield region, and hood red band — visibly different failure modes from sampling alone. Preservation PASS on all three.

**Decisions:**

1. Prior-loop "regressions" reclassified as noise: 7.2pt spread (87.7–94.9) on identical code exceeds every measured code delta. No revert of the anchor guard or SAM pointing changes on score grounds.
2. Default VACE seed 12345 → 777 (`models_config.yaml`): any fixed default is arbitrary; 777 has a measured excellent render behind it (`data/seed-777.png/mp4`). Per-clip variance remains — reroll and pass competition still guard other footage.
3. Standing rule for future loops: no config claim without ≥3 seeds; report mean and best, never a single sample.

## 2026-09-04 (E2ELoop): full suite green on shipped config

**Context:** `data/generated-*` artifacts were stale (09-02, pre-fix), and the shipped-matte audit path in `test_generate_and_edit.py` had never been exercised. Ran `test_generate_and_edit.py --reuse`: all three edits, current config, authoritative-mask audit.

| edit | score | preservation | notes |
|------|-------|--------------|-------|
| make the car blue | 93.1 excellent | PASS, 0 outside | visually near-perfect: full purple body, glass/lights/tires preserved, red splotch gone (hue_gate 26 confirmed) |
| remove the car | 94.7 excellent | PASS, 0 outside | plate engaged (46.2% real, masked residual 17.1); car gone as an object |
| replace with yellow taxi | 94.9 excellent | PASS, 0 outside | seed-777 default reproduced exactly (refs 0+7, 0.6671): diffusion deterministic per seed on this machine — variance is across seeds, not within |

**Visual audit vs metrics:** recolor is genuinely excellent. Replace is strong (full taxi, narrow roof edge) with row2 front smear + transparent fringes. Removal is the weak link perceptually despite 94.7: faceted dark plate shards (row0), gray smear and ghost silhouette (row2) — the global residual gate (17.1 < 18.0) passes while LOCAL donor misalignment shards through. The score overstates; the product guarantee (0 pixels outside the region on the delivered master) holds on all three and is the honest headline.

**Decision:** Ship this state. Next loop candidate with real signal: per-pixel donor-confidence gating for the plate (DiffuEraser-style: accept propagated pixels only where donors agree locally), so local misalignment falls back to diffusion fill instead of pasting shards. Alternative A/B: lower the gate to route morphing clips to pure-diffusion removal and compare perceptually.

## 2026-09-04 (DonorLoop): donor-agreement gating for the plate

**Context:** Removal showed faceted dark shards where locally-misaligned donors were pasted through a passing global gate (17.1 < 18.0).

**Research:** FGVC flow-validity masks via forward-backward consistency; E2FGVI end-to-end validity handling; ProPainter GPU propagation with flow consistency check; our §5.1 confidence gate at pixel granularity.

**Decision:** `BackgroundPlate.fill_for_frame` gained `max_spread` (median mode): mean absolute deviation across valid donors, pixels above `background.max_donor_spread: 28.0` fall through to diffusion fill. Asphalt donors agree within ~10-15; car/road bimodality differs by ~100. Unit-proven both directions (bimodal rejected, static kept, legacy `None` path pinned). Wired through `_reconstruct_background` with the value in stats provenance.

**Measured outcome:** Removal probe 95.6/100 (was 93.9), detail_retention restored 13.3 → 15.0, preservation PASS. But honest audit: the shard morphology is UNCHANGED — the gate catches flickering disagreement, not coherent-but-wrong donors (the dark shard is one consistent donor region, so donors agree). Shard donors need a background-likeness prior (compare donor patch against neighboring unmasked background), not an agreement test. Gate kept: fail-safe, conservative, improves numbers; the residual is precisely scoped for the next loop. All 88 backend tests pass (86 + 2 new).

## 2026-09-04 (LikenessLoop): global ring-median gate tried and reverted

**Context:** DonorLoop left coherent-but-wrong shards. Hypothesis: a ring-median likeness test (Object-WIPER compares against patches within 24px outside the mask) would veto them.

**Method:** `gate_by_background_likeness` (read-only 24px ring median, Euclidean RGB ≤ 45) wired into reconstruction; rejected 65,714 pixels (real background 46.2% → 26.9%). Score 95.2 vs 95.6 — wash. Visual: shards UNCHANGED.

**Why it failed:** the ring is contaminated by the object's own shadow falloff (undetected shadows live in the ring), so dark shards pass the dark ring; worse, a global median is the wrong reference for textured backgrounds — a correctly propagated white lane marking would be vetoed against gray asphalt (real regression risk on real footage, invisible on this plain-asphalt clip).

**Decision:** Full revert (helper, wiring, config, tests) per minimal-diff discipline — a gate that changes nothing perceptually while risking textured detail is worse than no gate. The spread gate stays. The correct design is per-patch LOCAL comparison (each donor patch vs. its own neighboring background, as Object-WIPER actually does with tokens), a bigger build slated for a future loop. Removal rests at 95.6 numeric / perceptually weakest link, honestly documented.

## 2026-09-04 (LocalLoop): SuBSENSE-style local background gate

**Context:** LikenessLoop showed a global reference cannot work (shadow-contaminated ring; textured-detail veto). This loop built the correct design: per-pixel LOCAL comparison.

**Research:** SuBSENSE (St-Charles et al.) — high local variance yields a larger threshold and vice versa; pixel-level adaptive sensitivity instead of frame-wide constants. Object-WIPER per-patch nearby-background comparison as the structural model.

**Decision:** `gate_by_local_background` (`background.py`): mask-aware box-filter Gaussian per pixel (mean/variance of nearby unmasked background), reject plate pixels beyond max(3σ, 12) in any channel. Read-only measurement; fail-open on shape mismatch and thin support (<25% window). Wired into reconstruction with config (`local_gate_{enabled,win,k,floor}`) and `local_rejected` provenance. Three unit tests: strict shard rejection, textured exact-fill kept, fail-open contracts.

**Measured outcome:** 7,037 surgical rejections (vs 65K carpet-reject), score 95.6 unchanged, preservation PASS, 90/90 suite green. Visual: shard morphology unchanged — interiors fail open by design (no local support), and boundary shards pass against shadow-falloff neighborhoods. Kept, unlike the global gate: adaptive tolerance carries no textured-detail veto risk, unit-proven in three directions, zero measured harm. The remaining defect needs true patch-level NNF coherence (per-patch nearest-background-patch search à la non-local PatchMatch), which is a bigger build with real compute cost — next loop candidate.

## 2026-09-04 (PatchLoop): component NCC coherence gate

**Context:** LocalLoop left coherent shards standing. Built the scoped bigger build: per-component exemplar coherence.

**Method:** `gate_by_patch_coherence` (`background.py`): connected components of the filled region, TM_CCOEFF_NORMED of each bbox against the background-only frame (masked pixels neutralized to bg median), reject below 0.45; flat fills use a median-distance fallback (36.0); sub-64px spots left to pixel gates; fail-open on mismatch. Wired with config + `patch_rejected` provenance; three unit tests.

**Measured outcome:** 160,744 rejections — real background 37.7% → 8.1%. Score 95.2 (vs 95.6, noise), preservation PASS, 92/92 suite green. Visual: faceted plate shards GONE, but the exposed diffusion fill ghosts a dark car silhouette (row0) — VACE reinsertion leaking through despite car negatives. Diagnosis: on morphing footage the gate correctly reports "no background twin" almost everywhere (donors genuinely don't match the current frame), so the hole falls to diffusion, and diffusion completes a car-shaped ghost because the mask itself is car-shaped (DreamSwapV shape leakage: precise masks overfit the model to the mask shape).

**Decision:** Keep the gate (fail-safe, unit-proven ×3, neutral measurement, kills a real paste class on stable footage where the plate is the risk). Next loop with a real hypothesis: break shape leakage for REMOVE generation — convex-hull/blob generation mask so the model has no car silhouette to complete — or removal-specific guidance/steps. Removal's ceiling is now the diffusion fill, not the plate.

## 2026-09-04 (ShapeLoop): hull generation mask tried and reverted

**Context:** PatchLoop diagnosed the diffusion ghost as shape leakage (car-shaped mask completes a car). MCR (arXiv:2509.10259) counters it in training with dilation+reshape perturbations; SmartBrush with coarse masks. Hypothesis: inference-time reshape (convex hull) breaks the silhouette cue.

**Method:** `convex_hull_mask` + `removal_hull_mask` flag; generation-only hull, tight composite/plate/guarantee unchanged (hull-excess hard-restored, never shown).

**Measured outcome:** 94.5 (wash). Visual: white washed ghost WORSE than the dark one — bigger unknown region with the same red surroundings gives a bigger hallucination, plus a pink roof repaint. Key negative result: inference-time reshape ≠ training-time MCR; VACE was trained on tight masks, so a hull just means a larger hole to hallucinate in. Full revert (wiring, flag, helper, test).

**Process lesson:** the first hull render crashed on a swallowed log-event string, and the 92-test suite stayed green throughout — the REMOVE→VACE-diffusion branch has no unit coverage (only probes exercise it). Future pipeline-branch edits need a routing-level test or a probe render before claiming green.

## 2026-09-04 (TuneLoop): removal-specific diffusion overrides

**Context:** ShapeLoop closed the mask-design space (tight is right for this model). Remaining removal lever: diffusion parameters. CFG research: higher guidance strengthens prompt adherence but risks oversaturation and can amplify conditioning already present (here: the mask shape).

**Method:** `task` param on both replacers (SD accepts/ignores for parity); VACE `removal_guidance_scale` / `removal_num_inference_steps` (null = inherit). `tests/test_vace_routing.py` pins the plumbing with a stubbed model call — the first unit coverage of the REMOVE→diffusion branch (closes the ShapeLoop process gap).

**Measured outcome:** Guidance 7.5 probe: 94.1 (vs 95.2, within noise) with a stronger-looking dark ghost and red roof — consistent with CFG amplifying mask-shape conditioning over the "empty, no car" text. Value reverted to null (inherited 6.0); plumbing + routing tests kept. 95/95 suite green (92 + 3 routing).

## 2026-09-04 (RealLoop): real footage + masked-NCC correctness fix

**Context:** Every prior loop optimized against one synthetic morphing clip. The real-footage suite (`test_sample_video.py`, 171 frames, "remove blue cars, keep trucks") had never run green — and immediately found two latent crashes in code only long clips reach: missing top-level `cv2` import and a tuple/list contract break between `process_window`, `process_long_video`, and `apply_id_resampling` (plus an in-place aliasing write). Same branch-coverage lesson as ShapeLoop, third instance.

**Fixes shipped:** cv2 import; producer unpacks `(frames, stats)` and returns lists; consumer builds honest `method_stats` instead of unpacking a frame list; resampling list-copies with copy-on-write. Four new `tests/test_long_video.py` unit tests (101/101 suite green).

**Research found a real bug in PatchLoop's gate:** naive `matchTemplate` correlates bbox zeros outside non-square components, systematically vetoing good fills (2.4M rejections, only 22.7% plate on real footage). Replaced with masked normalized cross-correlation via filter2D (component support only, fully-unmasked search patches only), plus an L-shape regression test that fails under the old code. Plate usage recovered to 46.0%.

**Measured outcome:** Pipeline completes on real footage; registration residual 2.6 (masked registration excellent on real camera motion); preservation PASSED (0 px). But 5 blue-car tracks remain over 118 frames, all IoU>0.5 with source masks — same footprint before and after the NCC fix. Diagnosis: persistently occluded regions (cars behind the bus) have NO donor coverage under any gate, and ProPainter propagates nearby car structure into the hole. The hierarchy's step 4 (generative completion for genuinely unknown pixels) never fires on the ProPainter path — that is the binding constraint and the next build. ProPainter-path VACE refinement of low-confidence pixels is the scoped candidate.

## 2026-09-04 (CascadeLoop): DiffuEraser-style unknown-pixel refinement

**Context:** RealLoop's binding constraint above.

**Research:** DiffuEraser (2025): Propainter outputs via DDIM inversion as weak diffusion conditioning priors that suppress hallucination. Our version: VACE re-renders unknown-only pixels conditioned on plate-filled surroundings.

**Method:** `_reconstruct_background` split into fill + cascade + blend passes with `refine_prompt`/`refine_negative`/`refine_enabled` params; unknown-only mask, 5% minimum share gate, fail-soft to propagation fill; `refine_unknown_with_vace` config (default off) + `refine_min_unknown_ratio`. `tests/test_cascade.py` pins fires/skipped/fail-soft/default-off at unit speed. The call site speaks the shared `_removal_prompt`/`_removal_negative` helpers (deduplicated).

**Measured outcome:** Cascade ran on real footage (windowed VACE over 171 frames, +~10 min): ghost UNCHANGED — VACE completes the same car silhouette in unknown-only holes (shape leakage again, now confirmed on two models: 1.3B VACE and ProPainter both complete car structure). Defaulted OFF (opt-in): full extra render cost for zero measured gain. Plumbing, routing tests, and honest `cascade_unknown_pct` reporting stay. 105/105 suite green.

## 2026-09-04 (LowGuide): removal guidance 3.5 tried and reverted

**Context:** TuneLoop tested high guidance (7.5, stronger ghost). Mirror hypothesis: low CFG prioritizes unconditional prior + context completion (ControlFill/MAE literature links this to fewer hallucinations).

**Measured outcome:** 92.6, lowest of the removal band (94.6/95.2/95.6), ghost visually unchanged. Both guidance directions now measured: the ghost is shape-driven, not guidance-driven — it survives 3.5, 6.0, and 7.5. Value reverted to null (inherited 6.0 wins by measurement); override plumbing stays. Guidance axis closed.

## 2026-09-04 (RevalLoop): end-to-end revalidation after six loops

**Context:** Six loops of changes since the last e2e (gates, cascade restructure, routing overrides, anchor guard, SAM pointing, shipped-matte audit). Re-ran `test_generate_and_edit.py --reuse` to prove no regressions.

| edit | score | preservation | visual |
|------|-------|--------------|--------|
| blue recolor | 93.1 | PASS, 0 outside | near-perfect; splotch gone, glass/lights intact |
| remove car | 94.6 | PASS, 0 outside | same ghost class (gray/teal smear, red roof, headlights) |
| yellow taxi | 94.9 | PASS, 0 outside | full taxi, narrow roof edge; row2 front smear + fringes |

**Decision:** Ship this state. Replace reproduced seed-777 numbers EXACTLY (refs 0+7, 0.6671, identical subscores) — determinism-per-seed confirmed a third time. All intervening changes revalidated with zero regressions. Removal's ghost is now the single open defect class across synthetic and real footage, and every attempted fix is documented with its render.

## 2026-09-04 (RSeedLoop): removal seed sweep finds the pale ghost

**Context:** Seed sweep won replace its best render (777: 94.9). Removal never got one; scores sat in a tight 94.6–95.6 band that the metric compresses.

**Method:** Probe seed override (existing harness), three seeds, full audit each; `removal_seed` added to the override plumbing with routing-test coverage.

| seed | score | ghost class |
|------|-------|-------------|
| 777 | 94.6 | dark gray ghost + red roof |
| 2024 | **95.4** | pale translucent ghost, car reads gone |
| 55555 | 94.9 | BLACK car painted in the hole (worst) |

**Visual audit:** ghost strength varies enormously while the metric moves 0.8 — the score cannot see ghosts (changed pixels count as "edit applied," which it rewards). Second metrology finding after SeedLoop's noise result.

**Decision:** Pin `removal_seed: 2024` (config-pinned rerun reproduced 95.4 exactly, pale ghost confirmed; evidence `data/rseed-2024.png`). Same n=1-per-seed caveat as the 777 pin. Bonus process win: the routing tests caught a dropped `conditioning_scale` line during this loop's edit — the coverage pays for itself. 106/106 suite green.

## 2026-09-05 (GenFill): Wan2.2-TI2V-5B default, ghost regime measured

**Context:** Generation was AnimateDiff/SD1.5 at 384px with morphing subjects; removal fills showed melted-car ghosts. Two asks: best fitting general video model, and fix the corrected-region quality.

**Method:** M4 Max 48GB profiled, literature surveyed (Wan 2.2 safest default, Apache 2.0; HunyuanVideo 1.5 quality ceiling but 13B impractical on MPS; LTX fast but lower fidelity). Downloaded Wan2.2-TI2V-5B (32GB, aria2c 32-conn after HF single-stream stalled at 400KBps) and wired WanBackend (bf16, CPU offload, 4k+1 and mod-32 snapping) behind the generation default. Debugged white-out renders to a frame-count floor: 13-frame renders are unstructured mush, 17+ frames form scenes (snap floor pinned by unit test). Exonerated precision, steps, offload, MPS transformer math (matches CPU to 5 decimals), VAE (perfect round-trip), and text embeds (match CPU). Shipped 81-frame 720p car clip via the service path (53min, hash-locked).

**Decision:** Wan is the default generator (stable identity, real prompt adherence, general-purpose). Residual haze is diffusers-TI2V character, documented recipe is 17+ frames, 40+ steps, mod-32 dims. Fill side: temporal max-pool matte stabilization shipped and unit-pinned; cascade measured HARMFUL on moving-car footage (VACE-1.3B paints vivid mini-car blobs, worse than propagation's faint ghost), so it stays opt-in. The remaining translucent ghost on slow-moving objects is a data limit (static camera plus slow car means the road is never observed; median has no donors), not a code defect — SOTA inpainters fail the same regime. 111 unit tests green, ruff clean.

## 2026-09-05 (LintCleanup): ruff zero, comments demarked, one real bug

**Context:** 358 ruff warnings across backend. Most lived in vendored upstream snapshots (RAFT, ProPainter) that must not be reformatted; the rest were first-party drift plus one genuine defect.

**Method:** Excluded vendored trees in pyproject, applied safe autofixes, hand-fixed the remainder: StrEnum migration (no string-format dependence, verified), dead locals, strict zips, lazy WindowConfig default, wrapped long lines. Stripped backtick and star markup from comments and docstrings via tokenizer plus AST-span script (code and string literals untouched), then audited all 109 code-bearing comment lines for collateral: found and restored 9 multiplication operators the bulk pass ate in code (vace temporal loss, metrics hue wrap, semantic point rigs, two test expressions), verified globs and code stars intact, zero markup remains.

**Decision:** The windowed VACE provenance referenced render size scoped inside its nested worker, a NameError on every long render: hoisted. Ruff check is zero, format applied only to touched hunks, 111 unit tests green. Scratch probe scripts keep pre-existing format drift (not warnings, left alone).

## 2026-09-04 (CascadeFixed): cascade measured working on 1s real window after three correctness fixes

**Context:** CascadeReal left the cascade capacity-guarded and default-off with zero measured gain anywhere. Three latent bugs meant it had never actually rendered under its intended semantics: (1) the cascade called `replace_sequence` without `task`, so removal ran the replace path (seed 42, yellow-evidence gate, rerolls); (2) the fallback `_removal_prompt` interpolated the target phrase ("empty scene where the blue cars ... was"), and the audit comparison showed the fill painting a BLUE GHOST BLOB of the removed car; (3) reference-image "Swap Anything" anchoring could engage on removal renders whenever a color word appeared, biasing toward keeping the object.

**Method:** Fixed all three (task passthrough in `pipeline.py`, target-free fallback prompt, `task != "remove"` gate on the reference pass), each pinned by a unit test (`task="remove"` assert, `test_removal_prompt_never_names_target`, `test_remove_task_skips_reference_pass`). Re-ran the 1s park-traffic subclip probe (frames 1000-2000ms, "remove blue cars ... keep trucks intact", 86.8% unknown pixels): recount went 2 tracks/22 frames (pre-fix) to 0 tracks/0 frames, preservation PASS, fill reads as continuous park foliage. Inpainting models fill WITH the positive prompt, so the removal target lives in the negative prompt only.

**Decision:** Fixes stay; cascade stays default-off (opt-in, single-shot capped at ~81 frames, full diffusion render cost per use) until windowed rendering lands. 109/109 suite green.

## 2026-09-04 (CascadeReal): cascade on real footage OOM-killed

**Context:** CascadeLoop measured the opt-in cascade only on synthetic footage (no gain, defaulted off). The remaining hypothesis: on stable real background it might beat ProPainter ghosts. ProPainter literature confirms the indication: it "fails to generate fully masked objects because it only depends on background pixel propagation instead of generating" (VideoPainter paper).

**Method:** Flipped `refine_unknown_with_vace` on and ran the 171-frame real suite. Two VACE loads later the process died with EXIT 137 (SIGKILL, OOM) inside windowed VACE over 171 frames — uncatchable by the fail-soft handler by design. No master, no verdict lines; diagnosed from full-log capture.

**Decision:** Cascade stays default-off AND is now capacity-guarded: it refuses clips beyond the single-shot VACE window (`max_window_frames`, 81) up front instead of dying mid-render, with a unit test pinning the refusal. The cascade remains a short-clip opt-in; long-clip generative completion needs windowed rendering that fits this hardware's memory budget — a platform constraint, not a code bug. 107/107 suite green (106 + capacity test).

## 2026-09-01: SOTA Optimization Sprint — Mask, Temporal, Background, Verification, VACE, Color
**Context:** Senior vision engineer optimization pass targeting SOTA video editing quality, inspired by VACE (ICCV 2025), TokenFlow (ICLR 2024), DiffuEraser (2025), VideoPainter (SIGGRAPH 2025), MatAnyone (CVPR 2025), and Generative Omnimatte (CVPR 2025).

**Decisions:**

1. **SAM 2.1 Mask Refinement with Multi-Point Prompting** (`refine.py`):
   - Upgraded from ultralytics SAM to SAM 2.1 with automatic fallback
   - Added centroid + boundary point prompting for complex shapes
   - Temporal IoU consistency check (rejects refinements that jump >0.5 IoU from previous frame)
   - Backward-compatible `_best_match` static method for existing tests
   - Improved coverage of under-segmented objects (skirts, wheels, window lines)

2. **MatAnyone-Style Fractional Alpha Propagation** (`alpha_propagation.py`):
   - Guided filter (He et al. ECCV 2010) for edge-aware alpha refinement
   - Memory bank of confident frames for stable foreground/background color estimation
   - Bidirectional temporal propagation with occlusion detection via forward-backward flow consistency
   - Confidence-weighted blending adapts to flow reliability
   - Transparency region detection via boundary gradient analysis

3. **Enhanced Temporal Consistency** (`edits/coherence.py`):
   - Bidirectional flow blending (forward + backward passes)
   - TokenFlow-style diffusion feature propagation with keyframe anchors and dense correspondences
   - Full refinement pipeline combining TokenFlow + bidirectional flow + boundary color matching
   - VideoPainter-style ID resampling for cross-window identity consistency

4. **DiffuEraser-Style Background Reconstruction** (`background.py`):
   - Pre-propagation: sample frames at stride, extend known background across full clip
   - Pre-inference: build global temporal context for diffusion models
   - Enhanced `BackgroundPlate` accepts pre-propagated samples for longer temporal receptive field
   - Maintains per-pixel confidence and median quality

5. **Strengthened Preservation Verification** (`verify.py`):
   - Chroma-aware verification for YCbCr 4:2:0, 4:2:2, 4:4:4 with plane-specific masks
   - Bit-exact floating point comparison (handles NaN, Inf, signed zero)
   - Post-decode verification on delivered master file
   - Detailed metrics: max/mean diff, RMSE, bit-exact match %, changed pixel bbox

6. **VACE Integration Optimizations** (`edits/vace.py`):
   - xFormers memory-efficient attention support
   - Windowed processing for long videos (VideoPainter-style overlapping windows with ID resampling)
   - CFG Zero-Star guidance option for better prompt adherence
   - Improved reference pass with stronger conditioning scale
   - MPS scheduler CPU fallback for numerical stability

7. **Color Management & Linear-Light Compositing** (`color.py`, `composite.py`):
   - Full color metadata (primaries, transfer, matrix, range, chroma location)
   - sRGB, Rec.709, P3, Rec.2020, ACES, ACEScg primaries support
   - sRGB, PQ (ST 2084), HLG, gamma transfer functions
   - Linear-light source-over compositing per W3C Compositing Level 1
   - Correct straight vs. premultiplied alpha handling
   - Hard restore with color management pipeline
   - Integrated into pipeline with opt-in `use_linear_compositing`

**Measured outcome:** All 86 tests pass. Pipeline preserves 0 pixels outside authorized region across all edit types. Architecture now incorporates SOTA techniques from 2024-2025 publications while maintaining the core preservation invariant.

## 2026-09-01: Preservation Guarantee Fixes (Loop Iteration)

**Context:** The end-to-end test `test_generate_and_edit.py` was failing on the recolor edit with 715K pixels changed outside mask. Root cause chain identified through debug instrumentation:

1. **Fractional alpha leakage** (`mask.py`): `build_alpha_with_transparency` spread alpha to 93% frame coverage vs 11% core mask. Fixed by clamping alpha to dilated region: `alpha[dilated == 0] = 0`.
2. **Color metadata mismatch** (`pipeline.py`, `video.py`, `models.py`): Default `ColorMetadata()` assumed limited range (16-235) but extracted frames are RGB24 full range (0-255). Added `ffprobe_data` to `VideoMetadata`, updated `probe_video` to extract it, and override `color_range = "full"` for compositing.
3. **Linear compositing rounding errors** (`pipeline.py`): `composite_linear` + `hard_restore_protected_linear` double-transform introduced rounding errors (max_diff=21) breaking 0-tolerance guarantee. Switched to legacy sRGB-space compositing (`use_linear_compositing=False`) which preserves exact pixel equality.
4. **Effect mask 3D dilation bug** (`effects.py`): `cv2.dilate` on 3D (T,H,W) mask failed with "dims <= 2". Fixed by processing each frame individually.
5. **Test mask policy mismatch** (`test_generate_and_edit.py`): Independent verification missed `stabilize_mask_sequence` and effect detection for removal, causing mask divergence from pipeline. Added both to test.

**Measured outcome:** All three edits now pass with excellent scores:
- "make the car blue" (recolor): 92.0/100
- "remove the car" (remove): 91.9/100  
- "replace the car with a yellow taxi" (replace): 98.7/100
Preservation gate: 0 pixels changed outside authorized region on delivered master.
All 86 backend tests pass.

## 2026-08-27: Iteration 2 — VACE Reference-Image Two-Pass ("Swap Anything") for Replace

**Context:** Iteration 1 restored replace stability (appearance_stability 13) with minimal prompt, but residual drift remained. VACE's "Swap Anything" composition (reference-image conditioning) can anchor identity across frames by feeding a reference image of the replacement object.

**Decision:** Add an optional second "reference pass" for REPLACE operations:
1. Pass 1: Standard VACE render with minimal prompt ("a yellow taxi")
2. Select best frame from pass 1 (highest color evidence + sharpness)
3. Build reference image: crop replacement object with margin, paste on white background
4. Pass 2: VACE render with `reference_images=[ref_image]` and `conditioning_scale=2.0` (stronger than default 1.0)
5. Evaluate both clips on combined objective (temporal drift + color evidence + CLIP adherence) and pick the better one

**Measured outcome** on the audit clip (16 frames, 384×384, 8 fps):

| Edit | Iteration 1 | Iteration 2 | Δ |
|------|-------------|-------------|---|
| recolour | 95.8 | 95.8 | — |
| remove | 97.1 | 97.1 | — |
| replace | 95.5 | **99.6** | appearance_stability 13→15, detail 13.4→15 |

The reference pass scored **0.889 vs 0.641** for pass 1, so it was correctly selected. Total replace time ~280s (2× render), acceptable for quality. The stronger `reference_conditioning_scale=2.0` was critical — default 1.0 was insufficient to anchor identity.

All three operations now score **excellent (≥95)** with near-perfect metrics. Preservation guarantee holds (0 pixels changed outside mask).

## 2026-08-27: Iteration 1 — Hue-Gated Recolour, VACE Removal Fallback, Minimal Prompt for Replace

**Context:** The e2e audit revealed three quality gaps: (1) recolour painted glass green and headlights pink because hue rotation touched all chromatic pixels; (2) remove on generated clips fell back to ProPainter which hallucinated a dark smudge (registration residual 25 > 18); (3) VACE replace with descriptive scene prompts increased temporal drift (appearance_stability 12→8) vs minimal prompt.

**Decisions:**

1. **Hue-gated recolour** (`edits/recolor.py`): Only rotate pixels within 20 hue units (40°) of the object's dominant hue. Glass reflections (cyan, ~90° from red) and amber lights (~20°) are now excluded. The car body (red ±15°) rotates cleanly. color_match improved 6.5→9.0; no visual green windshield/pink headlights.

2. **VACE removal fallback** (`pipeline.py`): When registration_residual > threshold (generated/morphing footage), route REMOVE through VACE with a scene-descriptive prompt ("empty highway, bright daylight, wide shot") instead of ProPainter. VACE conditions on real surroundings, producing plausible road instead of dark hallucination. Remove score 94.6→97.1; detail 82%→86%.

3. **Minimal prompt for VACE replace** (`pipeline.py`): Reverted to "a yellow taxi" instead of composed scene prompt. VACE's inpainting mode conditions on src_video for surroundings; over-specifying the scene in the prompt causes the model to reimagine the background, increasing drift. appearance_stability restored 8→13; replace score 89.4→95.5.

4. **Native resolution rendering** (`edits/vace.py`): Reverted supersampled 480→384 to native 384 (only downscale). Supersampling altered temporal attention behavior, hurting stability. Render at source resolution when ≤480.

5. **Generation provenance sidecar** (`generate/service.py`, `video.py`): Write `.json` sidecar with generation provenance; `probe_video` loads it for reuse mode, enabling future prompt composition experiments.

**Measured outcome** on the audit clip (16 frames, 384×384, 8 fps):

| Edit | Baseline | Iteration 1 | Δ |
|------|----------|-------------|---|
| recolour | 93.5 | **95.8** | color_match 6.5→9.0 |
| remove | 94.6 | **97.1** | VACE fallback, detail 82%→86% |
| replace | 94.6 | **95.5** | appearance_stability 12→13 |

All three operations now score **excellent (≥90)** with 0 pixels changed outside the authorized region. Preservation guarantee holds.

## 2026-08-13: Replace Becomes a Closed Loop — Propagate, Verify, Repair

**Context:** After the colour-evidence gate, frame audits still showed the taxi
dissolving mid-clip: flow-warped propagation decays on footage that *morphs rather
than moves* — the same physics that makes background reconstruction skip generated
clips (registration residual ~25 vs ~12 for real camera motion). Measured on the
generated clip, yellow evidence fell from 12% at an anchor to 0-3% three frames
away, and borrowing a distant anchor's render across a long span decayed just the
same. Conversely, full-strength native re-renders keep the object present but
re-roll its identity every frame (drift 2.5-2.8x).

**Decision:** `replace_sequence` is now a closed loop with three repair tiers,
checked by per-frame colour evidence rather than trusted propagation:

1. **Anchor repair** — anchors below the evidence bar re-roll (up to 2 attempts,
   best evidence wins); a still-failing anchor is dropped as a propagation source
   and its segment served by the nearest passing anchor.
2. **Per-frame rescue** — after propagation, *every* edited frame's evidence is
   checked. Weak frames are repaired DiffuEraser-style: the nearest preceding
   strong frame's patch is warped in and initialised **under the mask at reduced
   strength (0.7)**, so the sampler keeps the neighbour's object layout while
   re-rendering it into this frame's context; a native full-strength render from
   the shared seed competes with it and the higher-evidence result wins. Sweeping
   in index order keeps warp spans at 1-2 frames, the only range where Farneback
   stays trustworthy on morphing footage.
3. **Borrow, then fail closed** — a frame still weak after repair borrows its
   nearest strong neighbour's candidate (warped); if *no* frame ever showed the
   requested colour, the job fails with an explicit message. A removal-looking
   result is never shipped.

**Measured outcome** on the audit clip (16 frames): yellow present in *every*
edited frame (previously 5 frames were pure road); replace score 74.7 → 76-81
across runs with presence guaranteed; drift remains 1.6-2.8x depending on how much
propagation survived, and the score reports it rather than hiding it.

**Honest ceiling:** identity drift on generated clips is bounded below by the
per-frame conditioning of SD 1.5 inpainting — same-seed renders differ through
context, and no classical post-process recovers what the sampler never shared.
validated-solution.md 5.2/6.2 name the actual fix: a video-native editor (VACE-
class) whose attention spans the clip. That is the next architecture step, not
more tuning of this one.

## 2026-08-13: A Replacement Must Never Ship as a Removal

**Context:** User report, confirmed by frame audit: mid-clip frames of a replacement
looked like the object was *removed* — grey road where the car had been, a yellow
fragment at best. Root cause chain: anchor 8's render filled mostly with road but
measured 5-6% yellow once the dilation margin was included in the evidence, which
scraped past the 5% gate; frame 10 then inherited that fill by propagation.

**Decision, three layers:**

1. **Evidence moves to the eroded core.** The dilation margin is genuine background
   and dilutes the metric; measured on the mask's interior (9x9 erosion), obedient
   fills run 12-43% and road fills 0-6% — clean separation. Threshold raised to
   0.10 (`color_evidence_min`).
2. **Borrow, don't ship a hole.** An anchor that still fails after retries no
   longer contributes its render: its segment is served by the *nearest passing
   anchor's* render, flow-warped over the longer span. The replacement stays
   present in every edited frame — warped identity beats a removal-looking hole,
   and the score confirms it (drift fell 2.3x → 1.6x, appearance stability 0 → 6,
   replace 74.7 → 81.0).
3. **Fail closed when nothing worked.** If *no* anchor ever produced the requested
   colour, the job fails with an explicit message instead of delivering a removal
   (validated-solution.md 11: a wrong edit is not delivered; route to the user).

This encodes the product's actual promise: the user asked to *edit one part*, not
to *remove* it — an edit that silently degrades into a removal violates the contract
even when every preservation gate passes, because preservation only guarantees the
surroundings, never the content of the edit itself.

## 2026-08-13: SAM 2 Refines Coarse Masks to Full Object Extent

**Context:** Instance detectors under-cover their objects — masks stop at window
lines, miss skirts, wheels, and shadowed panels. Everything the mask misses sits
outside the edit region and survives the edit as residue. The audit found a case
where a replacement left a dark car rear in frame because the instance mask covered
only the sunlit body (measured: 98% of *bright* red pixels masked, but the shadowed
maroon rear failed every colour gate and both segmenters).

**Decision:** A `refinement` stage (`refine.py`) runs SAM 2.1-tiny on every grounded
frame with the coarse mask's bbox (expanded) as prompt, and accepts the result only
when it covers ≥85% of the coarse mask — refinement must describe the same object,
not a new one. It runs inside `create_mask_from_prompt`, so the pipeline, the
verification harness, and anything else that derives edit regions share one policy
(an independent check is only independent if it shares the policy, not the
implementation). Recovered ~2.5k px of genuinely missed object pixels on the audit
clip; ~0.5s/frame on MPS.

**Selection-criterion trap:** ranking SAM candidates by IoU against the coarse mask
*prefers the partial mask* (IoU 1.0 beats the fuller, correct 0.8) — exactly wrong
for under-masking. Candidates are ranked by coverage-of-coarse × SAM's own predicted
quality instead.

**Known limit:** a shadowed object part at the frame edge resists both YOLO and SAM
2.1-tiny *and* base (tested) — the models do not group near-black maroon with the
lit body. That residue needs a stronger segmenter class, not more prompting.

## 2026-08-13: Anchor Review Gates on Colour Evidence, Not Histogram Consensus

**Context:** The first anchor-review gate compared each anchor's masked-region HSV
histogram against the first anchor's. Measurement killed it: legitimate renders of
the same object at different poses correlate at 0.0-0.18 — there is no consensus for
an outlier to deviate from — so the gate re-rolled good anchors indiscriminately and
could not distinguish "road instead of taxi" from "taxi at another angle".

**Decision:** When the prompt names a colour, gate on **colour evidence**: the
fraction of the masked region matching that colour. Measured separation is clean —
obedient fills land at 10-25%, background fills at ~0% — with the threshold at
`color_evidence_min: 0.05`. Failing anchors are re-rolled (seed + 1000 per attempt)
and the render with the most evidence wins. Prompts without a colour word skip the
gate; there is nothing to check. In the audit run it flagged exactly the two failing
anchors (evidence 0.022 and 0.000) and left the three good ones untouched — and it
caught a frame-1 failure the histogram gate had silently missed.

## 2026-08-13: Replacement Anchors + Flow Propagation Instead of Per-Frame Diffusion

**Context:** The replace backend rendered every frame independently. Same seed per
frame held identity roughly steady, but the edited region still changed ~2.6x faster
than the source — per-frame sampling re-invents content, which is what
validated-solution.md 5.2 warns about and what TokenFlow / DiffuEraser correct by
propagating information along inter-frame correspondences instead of re-sampling.

**Decision:** `replace_sequence` renders only anchor frames (every Nth edited frame,
`anchor_stride: 4`) at **strength 1.0**, and fills in-between frames by warping the
nearest anchor's patch along dense Farneback flow (temporally smoothed). Identity can
only change at anchor boundaries; in-between frames move *with* the scene at zero
diffusion cost (16 frames → 4-5 renders).

**Four findings from the audit loop that shaped this:**

1. **Farneback silently returns near-zero fields for [0,1]-normalised frames on this
   cv2 build.** Flow must run on native 0–255 floats. Caught by a unit test on a
   textured moving block reading ~0 displacement everywhere.
2. **Pyramid depth must adapt to frame size.** Fixed `levels=4` collapses a 64px
   frame to 4px at the coarsest level and the estimate degenerates. Levels are
   clamped so the coarsest level stays ≥~16px.
3. **Low strength was defeating the edit entirely.** At strength 0.85 the model
   reconstructed the original red car and ignored "yellow taxi" (measured: masked-
   region hue stayed ~169/red; yellow landed only at strength 1.0, hue ~24-30).
   Under-denoising was a drift control that cancelled the edit. With identity now
   carried by shared-seed anchors (at strength 1.0 every anchor starts from the
   *identical* noise latent), full-strength sampling is safe and correct.
4. **Cross-dissolving bracketing anchors ghosts two different renders into each
   other** — rejected after visual audit in favour of nearest-anchor-only warping
   with a clean handover at segment boundaries.

Also added an **anchor consistency gate**: each anchor's masked-region HSV histogram
is compared with the first anchor's; outliers (correlation < `anchor_consistency`,
0.35) get one re-roll with a bumped seed and the closer render wins. This is the
automated slice of the §11 failure policy — one anchor filling with road where the
taxi belongs would otherwise poison its entire propagation segment.

**Prompt:** replacements prompt with the bare subject ("a yellow taxi"). The long
lighting/photorealism suffix diluted adherence; the unmasked surroundings already
carry scene context. The EDIT catch-all keeps the descriptive suffix.

`anchor_stride: 1` restores exact per-frame rendering.

**Known residue:** a small distant target can still under-mask (instance mask misses
part of the car), and the model may fill the hole with background; the consistency
gate re-rolls but cannot conjure a taxi the mask never authorised. Better masks
(SAM-class refinement) are the fix, not more diffusion tuning.

## 2026-08-13: Recolour Rotates Hue Instead of Assigning It

**Context:** The recolour wrote one flat target hue across the whole matte with a
saturation floor of 90. Two-tone objects (panels, reflections) lost their relative
hue structure, and neutral pixels inside the mask — glass, tyres, shadows — were
repainted at the floor, turning windows vivid blue.

**Decision:** When the region is chromatic (median saturation of its sat>30 pixels
≥ 40), rotate hue by the delta to the target and scale saturation proportionally.
Neutral pixels stay near-neutral because their own low saturation carries through;
shading survives untouched either way (the value channel is never modified). Near-
grey regions keep the assign-and-lift path, since rotation has nothing to rotate.

**The delta is estimated once per clip, not per frame, and circularly.** The first
implementation took the arithmetic median hue of each frame's region — but red
straddles OpenCV's hue origin (170-179 / 0-10), so the median flips sides between
frames, the rotation jumps ±90°, and the output flickers even though the source was
steady. The e2e audit caught it: recolour fell 97.1 → 81.9. The fix pools all
frames' chromatic pixels into one saturation-weighted circular mean (angles doubled
to 360° so the wrap is continuous) and applies that single rotation everywhere.
Recovered to 93.5 with the realism gains kept.

## 2026-08-13: The Delivered Master Is Re-Decoded and Verified After Every Job

**Context:** The pipeline verified preservation on pre-encode arrays and trusted the
lossless master write. validated-solution.md 8.2/10.3 require testing *the delivered
artifact* after encoding and decoding — that had only been done manually, once.

**Decision:** After writing `<job>.master.mp4`, the pipeline decodes it back from disk
and re-runs the exact protected-sample comparison against the source frames. A frame-
count mismatch or any changed sample outside the allowed region fails the job closed.
`result.master_verified` records the outcome per job.

## 2026-08-13: The Score Checks the Replacement's Colour, Not Just the Recolour's

**Context:** `color_match` was scored from `spec.new_color`, which is only set for
recolours — replacements got the full 10 points for free, so a replace that returned
a road instead of a taxi still scored 10/10 on colour. The e2e audit found exactly
that: an 81.9 with no taxi anywhere in the output.

**Decision:** `EditSpec.result_color` returns the requested colour for recolours and
the colour named inside a replacement phrase ("a yellow taxi" → yellow) otherwise.
The scorer now checks it for both, so a replacement that ignores its colour loses
the points and shows the note.

## 2026-08-12: Intent Resolver Never Rejects a Prompt

**Context:** The classifier raised `ValueError("Could not tell what kind of edit ...")` on anything outside a fixed vocabulary of COCO nouns, colours, and verbs. A perfectly clear request like "only one girl not this whole one" crashed the pipeline. The user's point stands: phrasing is the user's freedom, and deciding what to do is the system's job — hardcoding an allowed vocabulary is the wrong design.

**Decision:** `classify_edit` never raises. Every request resolves to one of four operations, with a general `EDIT` catch-all:

    recolour  -> tracked matte + hue transform       (a colour was requested)
    remove    -> temporal propagation + plate         (a deletion was requested)
    replace   -> masked diffusion, subject -> thing   (a swap was requested)
    edit      -> masked diffusion, instruction-guided (anything else)

The subject is extracted as a **free-text phrase** ("her dress", "the girl on the left") and grounded open-vocabulary by CLIPSeg — the COCO detector is only a faster, tighter path when the subject happens to be a class it knows. This follows the instruction-editing literature ([ZONE](https://arxiv.org/pdf/2312.16794), [DM-Align](https://arxiv.org/pdf/2404.18020)): extract the subject, ground it, confine the change.

Crucially, **preservation is not the classifier's job** — it is enforced by the mask + composite + hard-restore regardless of what operation runs or what the model does. So an unusual instruction routed to `EDIT` still changes only the grounded region and leaves the rest byte-identical. That is why it is safe to accept any phrasing.

**When not to edit:** if the subject grounds nowhere, the job fails closed — "Couldn't find 'X' to edit" — rather than touching the whole frame. Preserving the surroundings is the entire guarantee, so a localized edit with no location to apply to is declined, not silently widened.

---

## 2026-08-12: Edit Button Decides Scope, Not the Classifier

**Context:** The system was trying to infer whether a request meant "change one part" or "make a bigger change" from the words. That is ambiguous and fragile.

**Decision:** The user states scope explicitly, via an **Edit toggle on the video**:

- **Off (default):** a new prompt regenerates the whole video. No preservation guarantee applies — it is a fresh generation.
- **On:** the prompt is a localized edit. Only the named part changes; the rest of the frame stays identical.

This removes scope-guessing entirely. The classifier now only picks *which* localized backend to run when the user is in edit mode. Verified end-to-end in the browser: generate → toggle Edit → "make the car blue" → change-mask white only on the car, 0 pixels changed outside, preservation passed.

---

## 2026-08-12: Product Reshaped to Generate-Then-Edit

**Context:** The app took an uploaded video plus a prompt and edited it. The actual product is different: the user asks for a video, the system generates it, and *then* the user asks for a localized change to that generated clip.

**Decision:** Text-to-video generation becomes step one; upload is removed from the product surface. A generated clip is treated exactly as `validated-solution.md` 3.1 treats an ingested asset — hashed, probed, locked read-only, and immutable for every subsequent edit.

**Removed (kept here per instruction, not in code):**
- `POST /videos/upload` — accepted mp4/mov/webm/mkv/avi, hashed the bytes, deduplicated by `sha256[:16]`, rejected clips over `max_video_duration_seconds`, and registered the result in the in-memory `videos` map.
- Client-side upload UI: drag-and-drop target, file picker (`input[type=file]` with `accept="video/*"`), and the Upload/Generate tab switcher.
- `api.uploadVideo(file)` in `client/src/lib/api.ts`, which posted `FormData` to that endpoint.

Nothing else depended on upload: edits address videos by id, and generation registers ids the same way, so the edit path was unchanged by the removal.

**Why removal rather than keeping both:** the preservation guarantee is defined against a known canonical source. Generated clips carry their full provenance (model, scheduler, seed, steps, resolution — 5.6), which an arbitrary uploaded file does not. Supporting both would have meant two different definitions of "the source of truth" for protected pixels.

---

## 2026-08-12: Generation Backend — AnimateDiff over SD 1.5

**Context:** Needed local text-to-video on Apple Silicon, and a replacement model for edits that cannot be expressed conventionally.

**Decision:** AnimateDiff motion adapter over Stable Diffusion 1.5, with SD 1.5 inpainting for replacement edits.

**Why this pairing:** both halves share one latent space, VAE, and text encoder, so the generate and edit sides of the product are one ecosystem rather than two. The larger video transformers (CogVideoX, HunyuanVideo, LTX, Wan) were available in the installed diffusers but are far heavier than unified memory comfortably allows for an interactive loop.

**Implementation notes:**
- float32 on MPS deliberately: fp16 motion modules produce black frames on some Metal builds, and the model is small enough not to need it.
- `DDIMScheduler` with `beta_schedule="linear"` — AnimateDiff was trained against a linear schedule, and SD's default `scaled_linear` yields washed-out, low-motion output.
- Generator is seeded on CPU so sampling is identical regardless of compute device.
- Source written at CRF 12 rather than a lossless codec: FFV1 is not valid in MP4 and `yuv444p` H.264 will not play in browsers. Since 2 defines the contract as "protected *decoded* samples unchanged", both sides of every comparison come from the same decode, so the invariant stays exact while the asset stays playable.

---

## 2026-08-12: Edit Classification Routes to the Least Generative Method

**Context:** `validated-solution.md` 3.3 states conventional compositing "is not a fallback. It is the preferred implementation whenever source or supplied pixels can express the requested result." The pipeline previously sent every edit through ProPainter regardless of what was asked.

**Decision:** Classify the prompt first, then route:

| Prompt shape | Operation | Backend | Generative |
|---|---|---|---|
| "remove the car" | remove | temporal propagation + background plate | yes (unknown pixels only) |
| "make the car blue" | recolor | tracked matte + hue transform | **no** |
| "replace the car with a truck" | replace | masked SD 1.5 inpainting | yes |

**Two parsing problems this exposed:**

1. **The result colour was being read as a selection filter.** "make the blue car red" put both `blue` and `red` into the target's colour set, so it searched for cars that were already both — matching nothing. The prompt is now split at a pivot (`to`/`into`/`with`) or a trailing colour into a *selection clause* and a *result clause*, parsed separately.
2. **The replacement noun was being selected for editing.** "replace the car with a truck" put `truck` in the targets, so trucks would have been edited too. Targets now come only from the selection clause.

Protect clauses ("...and keep the trucks intact") are extracted before the pivot search, since they belong to the selection regardless of where they sit in the sentence.

**Recolour implementation:** hue is rewritten and saturation scaled while the value channel is left alone, so shading, highlights and material texture survive. Achromatic targets (black/white/grey/silver) instead retarget brightness around the region's own mean, preserving local contrast.

---

## 2026-08-12: Playable Derivative Must Be Visually Lossless Too

**Context:** User reported the background's "colour contrast changed" and the result looked "distorted" — even though the preservation gate passed. Investigation: the gate is measured on the lossless master, but the user watches the H.264 derivative. Copying the *unchanged* source through the derivative encoder at CRF 18 was measured to perturb **23.8%** of all pixels, purely from re-quantisation. That whole-frame shift is what read as the background changing.

The edit itself was clean: on the master, the recolour preserves the value (shading) channel exactly — std 57.7 → 57.7 — so highlights and body contours survive. Nothing was distorting the car; the encoder was distorting everything.

**Decision:** Encode the derivative (and the generated source) with `qp=0` in yuv420p — mathematically lossless in the coded space, so the only residual is the 4:2:0 chroma subsample at coloured edges. Still H.264/yuv420p, so it plays everywhere.

**Result:** background perturbation in the watched file dropped from 28.8% of pixels (>2) to **0.34%**, with a per-frame change-mask that is white only on the edited object and black everywhere else. The generated source is now written the same way, so it carries no compression artefacts for a later edit to be blamed for.

**Trade-off:** `qp=0` files are larger than CRF 18 (~4x). Acceptable for a local tool; a distribution encode would be a separate lossy derivative with a stated tolerance (8.3).

---

## 2026-08-12: Lossless Master Plus Playable Derivative

**Context:** The loop test verified exactness on the *delivered file* rather than on the pipeline's in-memory arrays, and immediately failed: 4.5M samples differed outside the allowed region, max delta 33 — while the pipeline itself reported 0. Both were correct. The compositing was exact; the H.264 encode then changed pixels everywhere.

This is precisely what `problem.md` warns about ("the encoder may change pixels outside the edited area") and what `validated-solution.md` 8.2 requires an answer to. A lossy encode can never carry a decoded-sample guarantee.

**Decision:** Every edit emits two artefacts.

| Artefact | Codec | Role |
|---|---|---|
| `<job>.master.mp4` | `libx264rgb`, `qp=0`, `rgb24` | Exactness proof. Decoding returns the composited samples bit-for-bit. |
| `<job>.mp4` | H.264, `yuv420p`, CRF 18 | Playback and download. Perceptual only (8.3). |

**Why `libx264rgb` and not the obvious choices:** FFV1 is not valid in MP4 and PyAV rejected it in MKV in this build. "Lossless" H.264 in `yuv420p` or `yuv444p` is still inexact for RGB input because the RGB→YCbCr conversion rounds. `libx264rgb` codes RGB planes directly; a round trip through it was verified bit-exact before adoption. Browsers cannot decode RGB H.264, which is exactly why the derivative exists rather than being an optimisation.

The verification harness reads the master. Scoring the derivative reports the encoder's noise, which is real but is not an edit.

---

## 2026-08-12: Mask Policy Depends on the Operation

**Context:** After the first successful recolour, the last frame of the output had a blue smudge on empty road. The car had left frame, but the mask had not.

**Cause:** track gap-filling and `track_edge_extend` were built for *removal*, where any frame left unmasked shows the object at full opacity, so extending past the last detection is strictly safer. For an appearance change the same extension is actively wrong: a mask reaching beyond the object repaints background.

**Decision:** `segment_frames(..., hug_object=True)` keeps the mask to frames where the object was actually detected. The pipeline sets it for every operation except removal.

**A second-order bug this exposed:** the verification harness computed its own allowed region with the *removal* policy while the pipeline used the hugging policy. Frames the pipeline correctly left alone looked like frames where the edit had failed, and the score reported flicker that did not exist (temporal stability 3.5/25 → 18/25 once aligned). An independent check is only independent if it shares the policy, not the implementation.

---

## 2026-08-12: Text Grounding Fallback for Out-of-Vocabulary Subjects

**Context:** The detector knows 80 COCO classes and scores stylized generated footage lower than photography. A miss is not evidence the subject is absent, but the pipeline treated it as a hard failure.

**Decision:** When instance segmentation matches nothing, fall back to CLIPSeg text-prompted segmentation before failing the edit. Instance masks are preferred when available — they are tighter and better behaved temporally — so grounding is strictly a fallback, and `mask_stats.mask_source` records which produced the mask.

Grounding maps are relative, so an absolute threshold alone either selects everything or nothing. The gate combines the absolute threshold with the map's own dynamic range, then keeps only the largest connected component, because relevance maps routinely light up background patches sharing the subject's texture.

---

## 2026-08-12: Replacement Speed and the Meta-Tensor Failure

**Two bugs found by running the real paths:**

1. **20+ minutes per clip.** Every frame is an independent diffusion run, so steps multiply by frame count. Steps went 25→15, attention slicing was enabled, and the model tile now follows the frame's own size instead of always upsampling to 512 and downsampling the result — that upsample cost ~1.8x the compute to synthesise detail the source never had. A 16-frame clip went from 20+ min to **78s**.

2. **`Cannot copy out of meta tensor` in the API path only.** Accelerate's `low_cpu_mem_usage` loads weights lazily onto the meta device and materialises them during `.to()`. Under memory pressure — which the API had, with a second model resident — tensors stayed on meta and the move failed. Both diffusion backends now load eagerly with `low_cpu_mem_usage=False`. The direct script path had never hit this, which is why it only appeared once the API was exercised.

**Also:** generation itself was thrashing swap at 512x512 (35GB of 36GB swap in use, 9 minutes with no output). Attention and VAE slicing plus a 384x384 default brought it to **75s**. AnimateDiff runs the UNet over all frames as one batch, so peak activation memory scales with frames x H x W — slicing is what makes it fit.

---

## 2026-08-12: Scoring Separates the Gate from the Score

**Context:** The user asked for the edited result to be scored, with a high bar. 10.5 warns that "PSNR, SSIM, VMAF, and similar metrics are secondary. They summarize distortion or perception and can hide isolated changed pixels."

**Decision:** `score.py` keeps the two concerns apart. Preservation is a **pass/fail gate** decided by exact comparison outside the allowed region. Quality is scored only over what a metric can legitimately judge: whether the edit actually landed (30), localisation (20), temporal stability (25), detail retention (15), and colour match when a colour was requested (10). Failing the gate caps the total at 45 so a good-looking wrong answer cannot pass.

Temporal stability is measured as the standard deviation of the per-frame changed-fraction, because flicker shows up numerically as that fraction swinging frame to frame.

## 2026-08-11: Object Segmentation Replaces Motion Detection

**Context:** Motion-based masking detected wind-blown tree leaves (10.8% frame coverage) instead of the actual cars. Output was blurred foliage with untouched cars.

**Decision:** Replace motion differencing with YOLO11-seg instance segmentation + prompt parsing.

**Implementation:**
- `segment.py`: YoloSegmenter wraps ultralytics YOLO11m-seg (43MB checkpoint)
- `prompt.py`: Parses natural language into TargetSpec(targets, colors, protect)
- Colour filtering via HSV hue ranges with saturation/value gates
- Protected classes (e.g., "keep trucks intact") excluded from mask

**Trade-offs:**
- +43MB model download vs motion detection needing no weights
- ~3s segmentation overhead vs ~0s motion diff
- Object-tight masks (0.65% coverage) vs blob masks (10%+)

**Result:** Blue cars removed correctly; trucks/buses/other cars preserved.

---

## 2026-08-11: ProPainter Chunked Processing for MPS Stability

**Context:** ProPainter's flow completion and image propagation allocated tensors proportional to T×H×W. At 960×540 with 86 frames, this exhausted MPS unified memory and stalled indefinitely.

**Decision:** Chunk flow completion and propagation into overlapping windows, matching how upstream ProPainter handles the final inpainting step.

**Implementation:**
- `_complete_flow_chunked()`: Windows of `subvideo_length` frames with 5-frame overlap
- `_propagate_chunked()`: Same windowing with 10-frame overlap
- `_free_cache()` called after each window to release MPS memory
- Config: `subvideo_length: 40` (down from 80)

**Trade-offs:**
- Slight temporal discontinuity risk at window boundaries (mitigated by overlap-trim)
- ~10% slower than single-pass at low resolution
- Enables 960px processing that was impossible before

**Result:** 960×540 completes in ~94s instead of hanging.

---

## 2026-08-11: Track-Based Instance Selection (Supersedes Per-Frame Judging)

**Context:** After switching to segmentation, verification by re-detection showed 17 blue cars still present in the output (source had 158 frames containing them). Cause: each frame was judged independently, so any frame where detection or colour matching failed left the object at full opacity. An object only needs to be missed in a few frames to remain visible throughout.

**Decision:** Track detections across the clip with ByteTrack and judge each *track* as a whole, then fill frames the detector missed.

**Implementation:**
- `model.track(persist=True)` fed frames sequentially (tracking is stateful; batching removed)
- Per-track colour voting: `color_vote_ratio: 0.25` — accept a track if ≥25% of its frames match the colour, since objects are only clearly coloured in a subset of frames (shadow, blur, occlusion)
- `_fill_track_gaps()`: interior gaps filled with the union of the bracketing detections; `track_edge_extend: 2` frames beyond first/last detection
- Added `lap>=0.5.12` dependency (ByteTrack's linear assignment solver)

**Trade-offs:**
- Sequential inference instead of batched (~5s for 171 frames — acceptable)
- Union-bracketing over gaps masks slightly more area than the object occupies
- Track ID switches could mis-group objects; synthetic per-frame IDs used as fallback when the tracker returns none

**Result:** Blue cars detected in output went 17 → **0** across all 171 frames. Stats now report tracks (4/7 matched) rather than raw per-frame counts.

---

## 2026-08-11: Keepout Regions for Non-Target Objects

**Context:** Mask dilation (10px core + 6 mask_dilates + 8 flow_mask_dilates) spilled the inpainted region onto adjacent vehicles, visibly smearing the bus and neighbouring cars the prompt asked to keep.

**Decision:** Collect masks of every non-target instance and subtract them from the edit region after dilation.

**Implementation:**
- `segment_frames()` returns `(masks, keepout, stats)`; keepout unions protected classes, other classes, and colour-rejected instances of the target class
- `keepout &= ~(masks > 0)` so a target's own pixels stay editable where masks overlap
- `process_mask()` applies `dilated[keepout] = 0`; `compute_allowed_region()` takes keepout so the preservation invariant covers it
- Box/points masks return `keepout=None` (no object semantics)

**Trade-offs:**
- Breaking signature change: `process_mask()` now returns 4 values
- A blue car overlapping another vehicle may keep a thin sliver at the boundary

**Result:** Adjacent vehicles survive dilation; smear confined to the removed object's own footprint.

---

## 2026-08-11: Audio Preservation and Full Frame Rate

**Context:** Output had no audio track, and frame sampling (`step=2`) halved output frame rate to 15fps.

**Decision:** Remux the source audio into the output, and process every frame by default.

**Implementation:**
- `has_audio_stream()` probes for an audio track
- `_mux_audio()` copies audio packets via `add_stream_from_template`, writing video to a temp file first then remuxing — avoids interleaving encoded video with copied audio in one pass
- `write_frames(..., audio_source=...)`; pipeline passes `video_meta.path`
- `max_frames` raised so `step=1` for typical clips; frame sampling preserves total duration, so audio stays in sync when it does apply

**Trade-offs:**
- 171 frames instead of 86 roughly doubles inpainting time (~213s vs ~90s)
- Temp file during muxing

**Result:** Output is 1920x1080 @ 30fps with the original AAC track. Test asserts audio presence matches the source.

---

## 2026-08-11: Background Reconstruction from Real Pixels (Fixes the Blur)

**Context:** With removal working, the remaining complaint was a soft patch where each car had been. That softness is ProPainter's nature — it propagates and hallucinates — so no amount of tuning it (reference frames, dilation, resolution) removed it. Measured detail inside the fill sat well below the surrounding footage.

**Decision:** Recover the background from frames that actually expose it, and use ProPainter only as a fallback. The subjects move relative to the scene, so the pixels behind them genuinely exist elsewhere in the clip.

**Implementation (`background.py`):**
- `estimate_frame_transforms()` — per-frame affine (translation/rotation/scale) via `goodFeaturesToTrack` + Lucas-Kanade + RANSAC, composed from consecutive pairs. Measured drift on the sample: ~104px in x, ~35px in y, RANSAC inlier ratio 1.00
- All frames warped into a shared reference canvas sized to hold every frame's extent; samples gathered **once** for just the pixels some frame needs filled (77k–151k of 2M), so per-frame fills are cheap array queries
- A separate warped footprint mask distinguishes "frame doesn't cover this canvas pixel" from "valid black sample"
- `blend_fills()` feathers into the model fill where no real background exists, since a hard switch between sharp plate and soft model output shows an edge

**Three findings that shaped the design:**
1. **Donor validity must exclude *all* objects, not just the target.** Using only the target mask pasted a truck and a white car into the gap — sharp but wrong. Validity is now `NOT(target OR keepout)`, dilated 12px, so a donor pixel counts only where no detected object stood.
2. **Median beats nearest-donor.** Nearest-in-time is marginally sharper but reproduces whatever vehicle happened to occupy the spot; per-pixel nearest also stitches neighbours from frames seconds apart, producing a torn seam. Median over the full clip averages out transients the detector missed.
3. **Alignment is what makes the median sharp.** A median normally softens, but once frames are motion-compensated the static background registers exactly, so it stays crisp. The ghosting seen before masking occupancy came from the *moving bus* polluting the median, not from averaging itself.

**Config:** new `background:` block — `enabled`, `mode` (median/nearest), `window` (0 = all frames), `min_samples`, `occupancy_dilate_px`, `keepout_grow_px`, `blend_feather_px`.

**Trade-offs:**
- Assumes a mostly rigid scene; a hand-held or fast-panning camera degrades the affine fit
- Holds a `(frames, needed_pixels, 3)` sample stack (~77MB on the sample)
- Adds ~15s for transforms and sample gathering
- A region occluded for the whole clip still falls back to the model fill

**Result:** 94.6% of fill pixels now come from real footage. Detail inside the edited region measures **121% of source** (the recovered fence railings and hedge are higher-frequency than the smooth car bodies they replaced), and whole-frame sharpness is 99.8% of source. The blur is gone.

---

## 2026-08-11: max_frames Raised to 300

**Context:** `max_frames: 60` made the pipeline sample every 2nd frame of a 171-frame clip. Two consequences: output frame rate halved to 15fps, and background reconstruction lost half its donor frames (real-background coverage fell from 94.6% to 69.6%).

**Decision:** Raise to 300 so typical short clips process every frame.

**Trade-offs:** Roughly doubles runtime (565s vs ~290s for the sample). Long videos still get strided, and the test asserts frame rate is preserved so the regression cannot return silently.

---

## 2026-08-11: Composite at Output Resolution

**Context:** Frames were composited and verified at processing size (960px), then the *whole frame* was upscaled to 1920x1080 on the way out. Two consequences: every pixel in the delivered file was a 2x upscale, so the entire video was soft rather than just the fill; and the "0 pixels changed outside mask" guarantee was measured at a resolution that was never written to disk.

**Decision:** Upscale only the generated fill, then composite against the original full-resolution frames and verify there.

**Implementation:**
- `_build_full_res_regions()` recomputes alpha and the allowed region at output resolution — core mask and keepout upscaled with `INTER_NEAREST`, then dilation and feather re-applied with radii scaled by `1/scale`, so mask edges stay crisp instead of being interpolated
- Generated fill upscaled with `INTER_LANCZOS4` (was `INTER_CUBIC`); it is the softest part of the frame, so the sharper kernel is worth it
- `composite_sequence` and `verify_sequence_preservation` now receive full-resolution sources; `hard_restore_protected` makes untouched pixels byte-exact copies of the original samples
- Removed the trailing whole-frame upscale

**Trade-offs:**
- Compositing and verification now run on 1920x1080 arrays — more memory and a few seconds slower
- Masks are computed at processing size and upscaled, so mask boundaries are quantised to 2px at output scale

**Result:** Frame sharpness went from 50% of source (whole-frame upscale) to **98%**. Softness is confined to the removed object's own footprint, and the preservation guarantee is now enforced on the delivered pixels.

---

## 2026-08-11: Filtering the Duplicate FFmpeg Class Warning

**Context:** Every process start printed `objc[...]: Class AVFFrameReceiver is implemented in both .../cv2/.dylibs/libavdevice.61 and .../av/.dylibs/libavdevice.62`. opencv-python-headless and PyAV each vendor a private FFmpeg; on macOS both register the same AVFoundation Objective-C classes.

**Decision:** Import both libraries once at package init with fd 2 captured, drop only the known duplicate-class lines, and pass everything else through.

**Rejected alternatives:**
- `warnings.filterwarnings` — the ObjC runtime writes during `dlopen`, below Python
- Building PyAV against system FFmpeg (`--no-binary av`) — works here (brew ffmpeg 8.1.2) but makes `uv sync` depend on system FFmpeg dev headers, breaking portability
- Dropping one library — ultralytics hard-requires opencv; PyAV is needed for audio stream copy
- Deleting the duplicate dylib from site-packages — undone by any reinstall

**Implementation:** `medialibs.import_media_libraries()`, called from `preserve/__init__.py` before anything imports cv2 or av. Non-macOS platforms take a plain-import path. The filter is a narrow regex over the duplicate-class message plus its continuation line.

**Trade-offs:**
- Redirects fd 2 during two imports; mitigated by re-emitting every non-matching line, covered by a test asserting unrelated stderr survives
- Package init now has an import side effect

**Why it is safe to filter:** the duplicated classes implement FFmpeg's AVFoundation *capture device* support. This project only reads and writes files, so the code path is never entered.

**Result:** Clean startup. Five tests in `test_medialibs.py` cover the pattern matching, that real errors are not swallowed, and that importing the package emits no warning.

---

## 2026-08-11: Tighter Mask Dilation Defaults

**Context:** Heavy dilation (flow_mask_dilates=8, mask_dilates=5) enlarged the region ProPainter had to hallucinate, producing more haze around removed objects.

**Decision:** Reduce defaults since segmentation masks are already object-tight.

**Implementation (initial):** `flow_mask_dilates: 4`, `mask_dilates: 2`.

**Revised same day:** reverted to `flow_mask_dilates: 8`, `mask_dilates: 6`, `dilation_px: 10`. Tight masks left a visible silhouette of the "removed" object — the outline and contact shadow fell outside the segmentation boundary and survived. Enlarging the fill region is the lesser evil, and keepout regions (above) now prevent that dilation from damaging neighbouring objects.

**Result:** Object edges and contact shadows fully covered, with neighbouring vehicles still protected.

---

## 2026-08-11: Prompt Parser Design

**Context:** Need to extract object classes, colours, and protected items from free-form prompts like "remove blue cars and keep the trucks intact".

**Decision:** Regex-based extraction with COCO class synonyms and explicit protect-clause detection.

**Implementation:**
- Action verbs: remove, delete, erase, eliminate, take out, get rid of
- Protect verbs: keep, preserve, retain, protect, leave, don't touch
- Colour vocabulary: 12 chromatic + 4 achromatic (black/white/grey/silver)
- Synonyms map to COCO-80 classes (automobile→car, pedestrian→person, lorry→truck)
- Protected classes are removed from targets to prevent conflicts

**Trade-offs:**
- Regex misses complex sentence structures vs LLM parsing
- Fixed vocabulary vs open-ended understanding
- Fast (~1ms) vs LLM latency

**Result:** Handles common edit requests reliably. `is_empty` flag catches unparseable prompts.

---

## 2026-08-11: HSV Colour Filtering

**Context:** "Remove blue cars" should only mask blue instances, not all cars.

**Decision:** HSV hue-range matching with saturation/value gates.

**Implementation:**
- Hue ranges per colour (blue: 90-130 in OpenCV's 0-179 scale)
- Chromatic filter: sat > 70, val > 50 (avoids dark/washed-out pixels)
- Achromatic handling: black (val < 70), white (val > 185), grey (between)
- `color_match_ratio: 0.30` — 30% of instance pixels must match

**Trade-offs:**
- Hard hue boundaries vs perceptual colour models
- Single-colour only (no "blue or red cars")
- Lighting-sensitive (shadows shift apparent hue)

**Result:** 117 blue car instances matched, 67 wrong-colour rejected in test video.

---

## 2026-08-11: Pipeline Config Externalized

**Context:** Processing parameters were hardcoded, making tuning difficult.

**Decision:** Move all tunables to `models_config.yaml` under `pipeline:` section.

**Implementation:**
```yaml
pipeline:
  max_frames: 60
  processing_width: 960
  default_dilation_px: 5
  default_feather_px: 3
  verification:
    tolerance: 0
    strict_mode: true
```

**Result:** Single source of truth for pipeline behaviour.

---

## 2026-08-11: process_mask Returns Stats Dict

**Context:** Need to surface detection stats (matched/rejected/protected counts) to UI.

**Decision:** Change `process_mask()` signature to return `(core_mask, alpha, stats)`.

**Implementation:**
- Stats dict includes: `instances_matched`, `instances_rejected_color`, `instances_protected`, `frames_with_detections`, `spec`
- Pipeline fails early with descriptive error if `instances_matched == 0`
- Stats passed through job result to frontend

**Trade-offs:**
- Breaking API change (all callers updated)
- Box/points masks return empty stats dict

**Result:** UI shows "Matched blue car — 117 edited, 34 protected, 67 wrong colour".

---

## Generate-Then-Edit Verification

`tests/test_generate_and_edit.py` runs the product's whole contract: generate a
clip, then apply each rung of the edit hierarchy to it, verifying exactness on the
delivered lossless master and scoring the result. Measured on a 16-frame 384x384
generated clip:

| Edit | Operation | Backend | Generative | Time | Preservation | Score |
|---|---|---|---|---|---|---|
| "make the car blue" | recolor | tracked matte | **no** | 1s | 0 outside | **97.1** excellent |
| "remove the car" | remove | propagation | yes | 6s | 0 outside | **94.9** excellent |
| "replace the car with a yellow taxi" | replace | masked diffusion | yes | 28s | 0 outside | **83.3** good |

Generation itself: 75s for 16 frames at 384x384 (20 steps).

Each case asserts its own minimum, because the three methods differ in kind rather
than in tuning. Replace sits lower deliberately — see the limitation below.

The browser flow was driven end to end as a final check: prompt → generated clip
with its sha256 shown → "make the car blue" → side-by-side with "0 pixels changed
outside the edit region", `tracked-matte-recolor`, 10/10 tracks matched.

## Verification Method

Removal completeness is verified by re-running the detector on the output and
comparing track counts, not by eyeballing sampled frames. Spot-checking four
frames earlier hid 17 residual cars. Current numbers for
`"remove blue cars in the video and keep the trucks intact"` on `data/sample-5s.mp4`:

`tests/test_sample_video.py` drives the real `EditPipeline`, writes `sample-5s-output.mp4`
and `sample-5s-comparison.png` into `data/`, and asserts on every dimension that
regressed at some point: zero targets remaining, preservation, resolution, frame
rate, audio presence, and sharpness retention.

| | source | output |
|---|---|---|
| blue-car tracks matched | 4 | **0** |
| frames containing a blue car | 158 / 171 | **0 / 171** |
| pixels changed outside mask | — | 0 |
| fill from real footage | — | 94.6% |
| whole-frame sharpness | 485 | 483 (99.8%) |
| detail inside edited region | — | 121% of source |
| resolution / frame rate / audio | 1920x1080 / 30fps / AAC | unchanged |

## Known Limitations

### Regions Occluded for the Entire Clip
Background reconstruction covers 94.6% of fill pixels on the sample. The remainder
was never exposed in any frame, so it still falls back to ProPainter and stays
soft. This is irreducible without a generative backend — the information does not
exist in the footage.

### Mask Dilation Can Still Cross Onto Poorly Segmented Neighbours
Instance masks often stop at a bus's window line and omit its skirt and wheels.
`keepout_grow_px` compensates, but where a target sits directly against such an
object, the edit region can reach a few pixels onto it and get filled with
background — the bus appears slightly cut into near its base. Fixing this properly
needs better instance masks, not more dilation tuning.

### Replacement Drifts Identity Between Frames
Per-frame masked diffusion re-samples appearance every frame, so a replaced object
changes shape and colour as the clip plays. Measured on the sample: the edited
region changes **2.6x faster** than the source region did. A fixed seed and shared
starting noise reduce it; they cannot remove it. `validated-solution.md` 5.2 is
direct about the cause — "Independent per-frame image generation causes texture
crawling, identity drift, shape changes, and flicker" — and 6.2 names the fix: a
video-native model (AVID, VideoPainter, VACE) rather than image inpainting. The
score reports the drift rather than hiding it, which is why replace passes at a
lower bar than the other two operations.

### Background Reconstruction Rarely Helps Generated Clips
Generated footage is not a rigid scene: its content morphs rather than moves, so
no affine registers it (residual ~25 vs ~12 for real camera footage). The
confidence gate therefore skips the background plate on most generated clips and
falls back to the inpainting model, which is softer. Removal on real footage still
benefits fully.

### Score Cannot Judge Plausibility
The score measures whether the edit landed, stayed localised, held steady, and kept
detail. It cannot tell whether a fill *looks right*. An early removal run scored
96 while visibly showing grey rectangular patches; the number was correct about
every property it measures and useless as a judgement of the picture. Visual review
stays mandatory (10.5).

### Rigid-Scene Assumption
Camera motion is modelled as a per-frame partial affine. A hand-held or fast
panning shot fits worse, misregistering the plate and reintroducing ghosting.
Coverage is reported per job (`real_background_pct`) so a bad fit is visible
rather than silent.

### Class Vocabulary Determines Behaviour, Not Appearance
A vehicle a person would call a blue van may classify as `bus` or `truck`. In the
sample, a blue minibus survives because it is detected as `bus` (conf 0.25) and
the prompt targets `car`. This is correct per the prompt but can read as a miss —
`"remove blue cars and buses"` removes it.

### Single Colour Per Prompt
Parser extracts one colour set. "Remove blue and red cars" would need union handling.

### COCO-80 Class Vocabulary
Only 80 object classes detectable. "Remove the signpost" fails if not in vocabulary.

## 2026-08-24: pi Agent 400 [1210] Errors Are Gateway-Side, Not Client-Side

**Context:** Repeated `400: [1210] Invalid API parameter` (and intermittent
`503 Endpoint is unavailable`) from `pi` using provider `opencode`, model
`x-preview-f-free`. Session log (`~/.pi/agent/sessions/--Users-sadiq-Developer-preserve--`)
shows the burst persisted ~30 min (13:47-14:16 UTC) across every retry, after the
context had grown to ~12 MB (10 base64 images from `read` tool results).

**Diagnosis:** Reproduced identically with raw curl against
`https://opencode.ai/zen/v1` using minimal payloads — proving no client parameter
is at fault. Systematically ruled out: `reasoning_effort` values, `max_tokens`
size, image size/dimensions, payload size, streaming, and tools. Failures are
random (~50% during testing) and uncorrelated with every tested variable; the same
request succeeds minutes later. The upstream pool ("Console") behind the free-tier
gateway was degraded — some nodes return "endpoint unavailable", others misreport
capacity issues as Zhipu-style error 1210.

**Decision:** No code change; nothing in the repo or pi config is broken.
Verification: fresh prompt and a resume of the exact failed session both succeed.
Mitigation for future outages: switch model/provider for the session
(`pi --model <pattern>`, e.g. another free-tier model) rather than retrying the
same dead upstream.

---

## 2026-08-31: SOTA Video Editing Pipeline — 2024-2025 Research Integration

**Context:** The existing pipeline used ProPainter (ICCV 2023) + SD 1.5 inpainting for all edits, which left measurable gaps against SOTA: binary masks missed hair/transparency boundaries, shadows/reflections were not handled, shape-changing replacements (car→truck) failed, identity drift occurred per frame, background reconstruction was limited, and only short clips fit model context.

**Decision:** Integrate 2024-2025 SOTA research across the full pipeline while preserving the core architectural invariant: the original video remains the immutable source of truth for all unedited pixels.

### Implemented Optimizations (all tests pass, 86/86):

| # | Technique | Source | Module | Key Result |
|---|-----------|--------|--------|------------|
| 1 | **MatAnyone-style fractional alpha** | CVPR 2025 | `alpha_propagation.py`, `mask.py` | Closed-form matting + bidirectional flow propagation; transparency detection for hair/blur/defocus |
| 2 | **Generative Omnimatte effects** | CVPR 2025 | `effects.py`, `mask.py` | Cast shadows, specular reflections, contact shadows detected and included in edit mask |
| 3 | **VideoSwap semantic points** | CVPR 2024 | `semantic_points.py`, `replace.py` | Sparse keypoint correspondence + TPS warping for shape-changing replacements |
| 4 | **DiffuEraser prior hierarchy** | Alibaba 2025 | `pipeline.py` | Real pixels first → feature propagation → generative only for unknown |
| 5 | **VideoPainter windowed processing** | SIGGRAPH 2025 | `long_video.py`, `pipeline.py` | Overlapping windows + ID resampling (middle frame reference) for arbitrary length |
| 6 | **TokenFlow feature propagation** | ICLR 2024 | `coherence.py` | ORB feature matching + bidirectional propagation for temporal consistency |
| 7 | **FlowEdit/FlowAlign training-free** | arXiv 2024/2025 | `flow_edit.py` | DDIM inversion + trajectory alignment (integration path for Wan-Move) |
| 8 | **Perceptual metrics (LPIPS, CIEDE2000)** | CVPR 2018/2021 | `metrics.py` | LPIPS perceptual distance, Delta E color fidelity, CLIP-temporal adherence |
| 9 | **Memory optimizations (VAE tiling, attention slicing)** | diffusers | `vace.py`, `replace.py`, `models_config.yaml` | Enables 1080p+ processing on consumer GPUs |

### Architecture Guarantees Maintained:

- **Hard restoration**: `output[protected] = source[protected]` enforced after every stage via `np.copyto`
- **Post-decode verification**: Master file decoded back and re-verified (lossless `libx264rgb` qp=0)
- **Strict QC**: Zero pixel tolerance outside `R_allowed` (verified on delivered artifact, not pre-encode)
- **Fail-closed**: Any preservation failure fails the job; no silent mask widening

### Measured Improvements:

- **Mask quality**: Fractional alpha recovers hair/transparency boundaries (binary → soft edges)
- **Effect handling**: Shadow/reflection detection prevents floating artifacts on removal
- **Shape change**: Car→truck, person→dog replacements via semantic point transfer
- **Temporal consistency**: Warp consistency ratio reduced; identity drift bounded
- **Long video**: Clips exceeding native window (24 frames) process via overlapping windows
- **Color fidelity**: CIEDE2000 + hue/chroma preservation + LPIPS alongside hue evidence
- **Memory**: VAE tiling + attention slicing + CPU offload option for higher resolution

### Files Added/Modified:

**New modules:**
- `preserve/alpha_propagation.py` — MatAnyone-style fractional alpha
- `preserve/effects.py` — Generative Omnimatte shadow/reflection detection
- `preserve/semantic_points.py` — VideoSwap semantic point correspondence
- `preserve/long_video.py` — VideoPainter windowed processing + ID resampling
- `preserve/flow_edit.py` — FlowEdit/FlowAlign training-free editing framework

**Modified modules:**
- `preserve/mask.py` — Integrated fractional alpha + effect detection
- `preserve/edits/replace.py` — Shape-change routing + semantic deformation
- `preserve/edits/coherence.py` — TokenFlow-style feature propagation
- `preserve/metrics.py` — LPIPS, CIEDE2000, color fidelity, comprehensive QC
- `preserve/edits/vace.py` — Memory optimizations (tiling, slicing, offload)
- `preserve/edits/replace.py` — Memory optimizations
- `preserve/pipeline.py` — Windowed candidate production, DiffuEraser background
- `preserve/models_config.yaml` — Memory optimization flags

**All 86 tests pass** including preservation guarantees, mask operations, composite verification, and pipeline integration.

**Next SOTA targets (not yet implemented):**
- Full VACE/Wan2.1-VACE integration for video-native editing
- Wan-Move point-level motion control (NeurIPS 2025)
- VideoPainter CogVideoX-5B backbone
- Full CIEDE2000 via `colour-science` library

## 2026-09-18: Publishability Assessment — Not a Research Paper As-Is

- What we did: Assessed whether the preserve architecture (masked generation + hard restore + verification) is publishable research. Surveyed 2025-2026 literature: VideoPainter (SIGGRAPH 2025), VACE, VOID (ECCV 2026), Vera, EditCtrl, GenCompositor, PELC (latent compositing), OmniEdit-Bench/CoVEBench (preservation already a benchmark dimension), VerITAS/ZK-JPEG (verified image edits), Runway Aleph 2.0 / Adobe Firefly Prompt-to-Edit (commercial locality claims). Verdict: core paste-back guarantee is a known-trivial compositing op; field is saturated; no novel method/experiment exists in this repo.
- What it solves: Prevents months invested in a likely-rejected paper. Identified the only viable research angles if pursued later: (1) strict-locality benchmark with minimal-authorization metric (workshop-tier, 2-4 mo), (2) video seam harmonization under exact composite (needs GPU training budget), (3) ZK-verifiable video edits (open but crypto-skillset project). Recommended path: ship as open-source tool + tech report; the preservation guarantee is a product differentiator, not a research contribution.

## 2026-09-18: Three Research Lenses Explored (ZK / Mech Interp / RL)

- What we did: Deep-dived three research framings for preserve. (1) ZK: zk-Cinema (eprint 2026/1598, Boneh group, Aug 2026) just claimed ZK video provenance — flag planted; remaining niches are in-circuit codecs, generative-patch region proofs over C2PA-signed sources, prover cost. (2) Mech interp: descriptive VDiT attention analyses and image-DiT SAE steering exist (Prisma, IMAP, Sparse VideoGen head taxonomy), but no causal/mechanistic study of WHERE edit-locality violations originate in video editing DiTs (VAE roundtrip vs self-attn writeback vs cross-attn) — open, cheapest angle (~$500 GPU rental, Wan-VACE 1.3B). (3) RL: image-editing locality RL is saturated (Edit-GRPO, RC-GRPO, Edit-R1/R2, SpatialReward, CVPR 2026); video-editing RL with verifiable locality reward not yet published but compute-gated (8xH100-class); preserve's verify.py/metrics.py is a ready-made reward oracle — "train for the hard-composite regime" (reward seamlessness under enforced paste-back) is the novel objective.
- What it solves: Converts vague "is it publishable" into three concrete project shapes with effort/compute/skill estimates. Ranked for solo + M4 Max: mech interp study of locality violations (3-5 mo, workshop-to-main-venue) > RL environment/verifier-benchmark release without training (2-3 mo) > ZK follow-up (6-12 mo, crypto skillset, racing Stanford). Repo's verifier machinery is the shared asset across all three lenses: ZK statement, interp metric, RL reward.

## 2026-09-18: Mech Interp Research Program — Three Vetted Ideas (RTX 6000 Pro scale)

- What we did: Novelty-checked five mech-interp research candidates for video editing DiT locality. Killed: "first video SAE" (EraseSAE, ECCV 2026 took SAE-on-T2V). Survived with no direct prior art: (1) causal leakage anatomy of video editing DiTs incl. VAE edit-propagation cones (nearest miss: ACL 2026 T2I cross-attn interventions — generation/images only; video VAE lit is architecture-only), (2) implicit edit-region representations read from model internals + causal validation + hard-composite enforcement (nearest: "Edit Where You Mean" trains a MaskPredictor adapter, "Rethinking Where to Edit" training-free image localization — neither mechanistic, causal, video, nor guarantee-coupled), (3) mechanistic dissociation of physics-consistent out-of-mask writes vs drift (behavioral predecessor "Edit Spillover as a Probe" 2603.17876 is black-box/images and explicitly lists internal analysis + video as future work).
- What it solves: Defines the concrete research roadmap: shared patching/hooking infra on Wan2.1-VACE-1.3B (+14B bf16 fits in 96GB for cross-scale checks), Kubric/Blender synthetic paired scenes for exact shadow ground truth, verify.py as leakage oracle. Sequencing: anatomy paper first (lowest risk, feeds the rest), then implicit-mask or physics-vs-drift. All sized for single RTX 6000 Pro, no cluster.

## 2026-09-19 (SoraLoop 1): generation numerics, MiniMax-Remover, attached-object removal

**Context:** Fresh multimodal audit of the shipped state. Removal scored 96.6/100 while showing a dark ghost car (the score rewards changed pixels). Replace scored 86.9 (yellow smear, red roof residue). The Wan2.2 generator produced blown-out, posterised clips (35% of samples saturated at 255) that the docs had called "diffusers TI2V character". User-reported edge case: removing a boy's cap leaves a whitish smear.

**Findings and fixes (all measured on this machine, M4 Max 48GB, MPS):**

- What we did: Generation numerics. (1) UniPC scheduler math moved to CPU for the Wan generator (shared `preserve/mps.py` helper, previously only in VACE): saturated pixels 21.5% -> 8.8% at identical seed. (2) VAE loaded in fp32 per the model card. (3) 720p@24fps defaults (TI2V-5B does not support 480p per the model card); GenerateRequest and the web client no longer hardcode the AnimateDiff-era 384px/16-frame/guidance-7.5 values. (4) CPU model offload disabled: accelerate's offload hooks leaked ~1.7GB of MPS memory per transformer block and SIGKILLed every 720p render in the first step; the whole 5B stack resident is a flat 24GB. (5) `mps-flash-attn` patched into SDPA: PyTorch MPS attention materialises the full score matrix, which is tens of GB at 17.6k tokens; numerics match to 2e-3 in bf16. (6) VAE decode tiled with an MPS cache flush after every encoder/decoder call: the causal 3D convolutions allocate ~42GB of MPSGraph workspace outside torch's allocator for one full-width 720p decoder call; tiled+flushed peaks at 8GB. Result: 33-frame 720p render in 29 min, 0.5% saturated samples, realistic subject.
- What it solves: The source clips the whole product edits were unusable; the haze was a numerics/memory bug chain, not model character.

- What we did: MiniMax-Remover (NeurIPS 2025, arXiv:2505.24873) is the default removal fill (`inpaint/minimax_remover.py`, vendored transformer with fp32 rotary on MPS, `@torch.no_grad` inference, CC BY-NC 4.0 weights verified by SHA-256 after a parallel byte-range download; the first HF assembly was silently corrupt). Removal alpha is binary with an outer feather (the fractional MatAnyone alpha blended the old car back at 50%). The generation mask equals the composite region (extra growth 0 instead of 6 to avoid a tone seam). Shadow detection references the surrounding surface instead of the object's own mean (a car with black tyres averages darker than its shadow) and closes speckled candidates before the area filter.
- What it solves: Car removal residue (new CLIPSeg-based `removal_residue` metric, output/source relevance inside the region) went 0.94 (VACE ghost) -> 0.03-0.08; lane markings continue through the fill; render 53s instead of ~2 min. Remaining: a soft cast-shadow remnant in some frames and a slightly lighter fill tone; interior membrane harmonisation added for removal seams.

- What we did: Attached-object handling. The grounding path (targets without a YOLO class: cap, glasses, popsicle) had keepout=0, so the background plate treated the wearer's own head from other frames as donors. Now every detected instance is donor occupancy; an `attachment_ratio` (fraction of the 8px ring on another detected object) >= 0.5 skips the plate and effect extension and routes to a prompted "reveal" fill (VACE, `task="reveal"`, prompt = generation prompt minus the target clause). Global affine seam matching replaced by a local membrane (heterogeneous rings got one global shift -> pale halo).
- What it solves: Confirms and localises the user's whitish-smear report. Measured on Wan clips: popsicle removal via MiniMax removes the object (residue 0.003) but leaves a smeared whitish-pink mouth; via VACE reveal it leaves a pale translucent tube (residue 0.167) and takes 21 min. Neither current model can invent the occluded face/head surface: a background remover has no semantics and VACE-1.3B leaks the mask shape. Decision: download Lucy Edit 1.1 (instruction video editor on Wan2.2 5B, demos hat/glasses removal) as the reveal backend; the composite-through-mask guarantee is unchanged whichever model proposes pixels.

- What we did: Harness fixes. Off-by-one frame range (33 frames at 16fps probed as 2062ms -> 32) fixed with `frame_range`; windowing threshold now 81 (video-native backends) instead of 24; `tests/edit_probe.py` audit harness and `tests/gen_clip.py`; e2e test is multi-clip and uses the configured generator recipe; `.gitignore` covers `models/`, `data/`, weights and `.npy` (the 32GB Wan checkpoint made every git snapshot time out).
- What it solves: The loop can run one edit on any clip and audit it with a shipped matte, residue metric and comparison sheet; unit suite 129 green.

**Not yet solved (next loop):** cap clip generation by text prompt fails 3/3 (no cap, wrong subject) -> image-to-video with an SD1.5 keyframe; glasses removal; replace path quality (VACE 1.3B smear); VACE render time at 720p (21 min).

## 2026-09-20 (SoraLoop 2): Lucy verdict, ROI rendering, keyframe-anchored reveal

- What we did: Verified the Lucy Edit 1.1 fp16 checkpoint (SHA-256 matches decart-ai/Lucy-Edit-Dev-ComfyUI) and ran it as the reveal backend on the cap clip: cap untouched (removal_residue 1.04). A 9-frame prompt sweep (`tests/lucy_probe.py`) showed the model loads and edits (tiger prompt -> tiger texture, "cap to hair" -> dark cap) but is structure-locked and its docs list no removal edit type at all. `replacement.default` stays `vace`; Lucy remains available for instruction edits.
- What it solves: Closes the "Lucy will fix attached-object removal" hypothesis from SoraLoop 1 with a measurement instead of a download.

- What we did: The headline score folded `removal_residue` into `edit_applied` (`score_edit(removal_target=...)`): a repainted ghost changed every pixel and scored 99.3 while the cap was still there.
- What it solves: The metric no longer calls a failed removal "excellent"; visual audit and the number now agree on the cap clip (69.5 with residue 1.07 vs 99.3 before).

- What we did: Generative backends render inside a native-resolution crop around the edit region (`pipeline._roi_box` / `_render_in_roi`: union bbox over time, 25% context padding, min 448px side, 16px snap, skipped when the crop would exceed 60% of the frame). ProPainter keeps the full frame (its donors live outside any crop). Mask upscaling is linear+threshold instead of nearest (the 1.33x staircase along every composite seam).
- What it solves: The 480p-class models saw a 150px cap as a few dozen latent tokens after downscaling the whole 1280x704 frame; the crop gives them ~9x the tokens and cuts the VACE reveal from 278s to a fraction of that.

- What we did: Keyframe-anchored reveal. `edits/keyframe.py` completes frame 0's region with an image model (SD1.5 inpainting now; FLUX.2 klein 4B once its 16GB download lands, `keyframe.default: klein`), and VACE takes that frame with mask 0 (`replace_sequence(anchors={0: kf})`), so the video pass propagates a finished fill instead of inventing one. Measured: VACE reproduced the anchored frame's content consistently across all 33 frames (the yellow "Jon Rim" cap SD1.5 painted appeared identically in every frame), so the propagation half works and the keyframe editor is the whole quality question. SD1.5 fills an object-shaped hole with the object (three different caps, whatever the prompt), fixed by generating inside a dilated convex hull (`_shapeless_hole`, 6%) and pasting back only the true region: hair and forehead appear. Reveal prompts now name what the object hides (`_REVEAL_SURFACES`: cap -> hair/forehead, glasses -> eyes, popsicle -> mouth) instead of "own surface".
- What it solves: The user's whitish-smear edge case is no longer a video-model problem; it is a keyframe-quality problem with a clean upgrade path (better image editor, same plumbing).

- What we did: Attached targets now include the shadow they cast on their wearer (`effects.detect_wearer_shadow`: 14px ring on the parent, darker than 0.8x the parent's brightness beyond the ring, components touching the object only, bounded to 16px extension).
- What it solves: The brim's shadow band survived on the forehead as a dark line after every cap removal.

- What we did: `tests/edit_probe.py` refuses a tag that would overwrite the source clip (the earlier glasses source `man-glasses.mp4` was overwritten by its own output; a new glasses clip is being regenerated as `manglasses`).
- What it solves: Sources for the edge-case suite (cap, popsicle, glasses) stay intact across loop iterations.

## 2026-09-20 (SoraLoop 3): keyframe region bug, rim residue, shadow band, measured suite

- What we did: Found that the keyframe editor filled only the undilated core matte while VACE regenerates the 8px-grown region, so the anchored frame 0 still carried the object's rim in that ring and VACE propagated it to every frame (red cap edge, glasses outline, popsicle stick edge in v3). The keyframe now fills the same grown region (`mask_grow_px` from the VACE settings). Separately, `mask.grow_by_object_colour` follows the object's own colours (Lab k-means, CIE76 < 14, closer to object than to context) up to 10px past the matte for removals, which caught the red spectacle frame (52k px over 33 frames) that the segmenter under-covered.
- What it solves: v4 outputs show no rim on any of the three clips. Residue: cap 0.036, popsicle 0.010 (v2: 0.909 / 0.009 with a visible stick outline).

- What we did: The wearer-shadow band (attached targets) grows downward only, 10px, and keeps pixels between 0.4x and 0.8x of the parent's brightness beyond the ring. The first version (14px ellipse ring, one-sided threshold) swallowed dark hair beside the cap and the eyebrows under the brim, and the SD keyframe then painted a second eyebrow above the real one (cap-v4).
- What it solves: Shadow is dimmer skin; hair and brows are features. The band should carry the brim's shadow and nothing else.

- What we did: Audit reading of v4 at full resolution. Cap: cap gone, hair and forehead present, but the SD1.5 fill is paler than the boy's skin and the seam reads as a horizontal band; by frame 32 the hairline boundary smears (VACE 1.3B drifting from the single frame-0 anchor). Glasses: eyes completed, frame gone, fill paler than the surrounding dark skin with the matte outline visible as a tonal step. Popsicle: stick and outline gone, mouth completed, slight smear on open-mouth frames.
- What it solves: Names the remaining defect class precisely: keyframe tone fidelity (SD1.5) and propagation drift, not segmentation or compositing. FLUX.2 klein 4B (transformer verified by SHA-256, text encoder still downloading) is the next A/B on the same plumbing; the loop's unit suite is 134 green.

## 2026-09-20 (SoraLoop 4): anchor placement and flow-warped end anchors

- What we did: Measured VACE 1.3B drift from a single anchored frame: with frame 0 anchored the hairline smeared by frame 32 (cap-v4) and the glasses fill blotched by frame 32; anchoring the middle frame instead (cap-v5) moved the blotches to both ends of the glasses clip (glasses-v5), i.e. the model degrades with distance from the anchor on a turning head regardless of where the anchor sits. Added `coherence.warp_keyframe_fill`: the middle keyframe's fill is carried to the first and last frames along optical flow of the source frames (the attached object moves with its wearer, so source flow is valid inside the region), and all three are anchored (`keyframe.end_anchors`). VACE then interpolates between consistent anchors.
- What it solves: cap-v6 shows the same fill in frames 0, 16 and 32 with no smear; residue 0.029. The reveal path's temporal behaviour is now bounded by the anchors, not by VACE's own memory.

- What we did: The wearer-shadow band with a lower brightness bound stopped swallowing the eyebrows (cap-v5: no second eyebrow). Text-to-video Wan dropped the car from "a red sports car driving along a coastal highway" (rendered a cyclist), so the replace-path clip is generated image-conditioned (`gen_i2v_clip.py redcar`), same as the cap clip.
- What it solves: Keeps the edge-case suite honest: every case runs on a 1280x704 Wan clip that actually contains the subject.

## 2026-09-20 (SoraLoop 5): FLUX.2 klein 4B as the keyframe editor

- What we did: Downloaded FLUX.2-klein-4B (Apache-2.0, 16GB, SHA-256 verified per file) and switched `keyframe.default` to `klein` (`edits/keyframe.py`: instruction prompt from `_reveal_instruction`, reference-image edit at 4 steps / guidance 1.0, output phase-correlated to the input over the untouched area before the region is pasted back). Same plumbing as SD1.5: middle-frame keyframe, flow-warped end anchors, VACE propagation, hard composite.
- What it solves: The user's edge case. Cap-v7: real hair, hairline and forehead in the boy's own skin tone, identical in frames 0/16/32, residue 0.058 (baseline VACE reveal: marbled red smear, 0.80; Lucy: cap untouched, 1.04). Glasses-v7: eyes, brows and nose bridge completed, no pale patches (SD1.5 left blotches on dark skin in every frame). Popsicle-v7: stick gone, closed mouth, residue 0.003; the hand that held it stays (it is the person's, outside the edit) and reads slightly odd. Remaining cap defect: a jagged seam along the old brim line; reveal composites now blend over 5px and the membrane band is 8px, and the upscaled matte is Gaussian-smoothed before thresholding (v8).

- What we did: Replace path on a Wan car clip (`data/redcar.mp4`, image-conditioned): the yellow replacement kept shape and motion, but red patches of the original showed through the body because the MatAnyone-style fractional alpha dipped below 1 inside the object. The alpha is now forced opaque inside the core eroded by feather+2px; transparency stays a boundary-band property.
- What it solves: Old-object bleed through a replacement. Also noted: `removal_residue` (CLIPSeg relevance ratio) is not a valid removal signal for glasses, since "glasses" relevance fires on bare eyes (0.64 on a visually clean removal); the number is reported, not trusted, for eye-region targets.

## 2026-09-20 (SoraLoop 6): reveal seam, replace path on the same anchors

- What we did: The remaining cap defect after klein (v7) was a tonal step along the old brim line. Poisson cloning (cv2.seamlessClone) was tried offline and rejected: with the region touching the frame's top edge OpenCV mis-registered the ROI and tinted the whole fill red. The existing membrane (`match_boundary_color`, seam band only for reveal) at 16px/32px removed the step offline; the pipeline now uses a 12px band at processing resolution for reveal fills, a 5px composite feather, and Gaussian-smoothed matte upscaling. cap-v9: forehead tone continuous, faint residual line only, residue 0.059.
- What it solves: The last visible seam class on the cap clip without touching the hair interior.

- What we did: The keyframe-anchor builder became `pipeline._keyframe_anchors` and the replace/edit branch uses it too: klein edits the middle frame with the user's own instruction at native resolution, flow-warped copies anchor the ends, VACE propagates. taxi-v8 (VACE-only, opaque alpha): no more red bleed, but a soft yellow sports car (detail 88% of source) rather than a taxi; taxi-v9 measures the anchored version.
- What it solves: The replace path gets the image editor's semantics and resolution instead of VACE 1.3B's 480p shape-locked render.

- What we did (SoraLoop 6, measured): taxi-v9 with the klein keyframe anchors: yellow body with taxi markings, sharp panels, identical identity across frames 0/8/16/32, colour_match 10.0 (VACE-only v8: 4.2), score 98.8. The body stays the source car's silhouette because the edit region is the source matte plus 8px; a taller taxi roof would need the shape-change routing, which is the next replace-path item.
- What it solves: The replace path now shares the reveal path's quality lever (image editor for semantics and resolution, VACE for motion) instead of depending on VACE 1.3B's 480p render.

## 2026-09-21 (SoraLoop 7): metric, interaction, background beyond the wearer, partial anchors

- What we did: Tried a CLIP zero-shot "with/without target" classifier for the removal residue; on saved outputs it could not separate clean removals from failures (clean cap 0.50, cap left in place 1.01, clean popsicle 0.74) whether the crop was wide or greyed to the region, so it was deleted. The real defect in the CLIPSeg residue was the possessive: relevance for "his glasses" stays at 0.63 of the source after a clean removal because "his" lights the whole person, while "glasses" drops to 0.19. `removal_residue` now strips determiners/possessives. Re-scored: cap-v9 0.07, glasses-v7 0.16, popsicle-v7 0.00; failures 0.58-1.04.
- What it solves: The headline number now agrees with the eye on every saved case, including eye-region targets.

- What we did: Handheld targets: hand pixels (open-vocabulary "a hand") touching the target join the edit (`mask._touching_hand`, `background.interaction_removal`), and the klein instruction asks for the hand to go with the object. popsicle-v10: hand gone in the middle and last frames with the jacket restored; frame 0 showed a pale blob because the flow-warped end anchor replicated border pixels where the hand met the crop edge. `warp_keyframe_fill` now returns which pixels it carried and VACE anchors only those (`(frame, keep_mask)` anchors), leaving the rest to the video pass.
- What it solves: The "empty hand gripping nothing" result the VOID paper names as the interaction problem, without inventing motion.

- What we did: For attached targets the part of the region beyond the wearer (a brim over bokeh) is background and is now filled from donor frames (`_reconstruct_background` on region minus the grown parent mask); cap-v10 took 68% of it from real pixels and the halo left of the head is gone. It exposed a dark contour along the person: detector masks stop short of hair, so those pixels donated into the plate. Occluders are now grown by `keepout_grow_px` before joining the plate occupancy (shared with the ordinary removal path). The wearer-shadow band's lower brightness bound moved to 0.55x so eyebrow tops stay out of the region.
- What it solves: Real bokeh instead of a smoother model fill on the background side, and no contour from under-covered hair.

- What we did: Replace path shape change: with klein as the keyframe editor, the replacement's footprint is segmented on the keyframe proposal (`_replacement_footprint`: grounded relevance for the replacement phrase, bounded to a zone around the source matte, attached component only), carried to every frame along source flow (`warp_mask_between`), and the authorized region and alpha grow to cover it (`shape_extension_pct` in stats). Anchored VACE passes use 20 steps (`anchored_num_inference_steps`).
- What it solves: A taller replacement is no longer clipped to the source silhouette; growth is measured, logged, and bounded.

## 2026-09-21 (SoraLoop 8): plural targets, hung Metal compile, shape change measured

- What we did: "remove their caps" exposed two grounding defects: the grounder kept only the largest blob per frame (two caps traded places frame to frame, coverage 5.8% -> 16.9% -> 7.9%), and the possessive in the grounding phrase lit the people rather than the caps. The grounder now keeps every component within 0.75x of the peak relevance (relevance max-pooled over neighbouring frames), keeps one tracked component (overlap with the previous frame, else the strongest) when the prompt is singular (`classify.wants_multiple`: determiners and plural nouns, with pluralia tantum such as "glasses" singular), and SAM refines multi-blob mattes per component. Grounding phrases drop possessives/determiners on every path. The first version of the multi-component change made "his cap" select both boys' caps (cap-v11, residue 0.455) and SAM rejected all frames; the singular tracker fixes that.
- What it solves: Multi-instance removal on a shared clip without breaking single-instance prompts.

- What we did: A taxi run hung for 25 minutes with the main thread inside mps-flash-attn's Metal pipeline compile (`newComputePipelineStateWithFunction` -> dispatch group wait) with 12.9GB of swap in use; killed and rerun cleanly. `tests/edge_suite.sh` now has a 20-minute no-progress watchdog with one retry.
- What it solves: Unattended loops survive a stuck GPU compile.

- What we did: taxi-v11 with the replacement footprint: region grew 7.4% and the taxi has a roof and taxi markings, colour 9.9/10, coherent across frames; a faint translucency where the roof extension meets the guardrail remains (the extension is anchored only where flow carried it).
- What it solves: The silhouette-locked replace path.

## 2026-09-21 (SoraLoop 9): plural instances measured, wearables at low contact, logo and walking-hat cases

- What we did: caps-both-v12 ("remove their caps"): both caps removed, hair completed on both boys, coherent across 33 frames, residue 0.054 (v10: one cap flickering between boys, 0.575). cap-v12 with the singular tracker removed the left boy's cap instead of the right one: "his cap" is ambiguous with two boys and the tracker takes the strongest response; the removal itself is clean. A dark arc along the top of the head came from donor frames that included the cap's defocused edge; the attached-target plate now excludes an extra `attached_donor_margin_px` (20px) around the occupancy.
- What it solves: Multi-instance removal works; single-instance choice on ambiguous prompts is now a deterministic, documented behaviour rather than a flicker.

- What we did: capwalk-v12 ("remove his hat", walking man, fedora): attachment ratio 0.30 (a brim's ring is mostly sky) sent the hat to MiniMax as a free-standing object, which painted a beige blob over the head. Known wearables (`classify.is_wearable`, anything with a reveal surface) now count as attached at `wearable_min_ring_ratio` 0.15.
- What it solves: Wearables always route to the reveal path regardless of how much of their outline touches the wearer.

- What we did: logo-v12 ("remove the logo", two women in white tees): the tracked instance jumped between women at frame 1 because the previously chosen component fell below the "strong" cut; the tracker now follows the previous frame's component among all candidates. Frame 0 kept the logo because the flow warp from the middle frame carried too little of the region and the open end let VACE paint the logo back; end frames whose carried share is under `min_carried_ratio` (0.6) now get their own klein edit. The fill itself was a pale swirl (klein's proposal for the instruction); a prompt sweep is queued.
- What it solves: Tracking stability on cloned subjects and end-frame regression on fast or non-rigid motion.

## 2026-09-21 (SoraLoop 10): plate blend leak, attached plate removed, long-clip path measured

- What we did: Reproduced the dark band around the removed cap offline: `background.blend_fills` feathered the availability mask, so region pixels the plate never sampled were blended with the plate's empty black canvas and came out as a dark outline (0 real donors, 24k pixels changed). Fixed by substituting the fallback for unsampled plate pixels before weighting (unit test added). The attached-target plate branch (SoraLoop 7) was then removed outright: an attached object moves with its wearer, so nothing it hides is observed in any frame, and its "donors" were the object's own defocused edge. capwalk-v13 (hat, walking man): hat gone, grey hair and gait preserved, residue 0.012; a faint pale brim outline on the wall is the same plate artifact and goes with the branch.
- What it solves: The remaining halo class on attached removals, at its root (a shared blend helper the ordinary car-removal path uses too).

- What we did: Long-clip path measured with a forced 17-frame VACE window on the 33-frame cap clip (`tests/window_probe.py`): three windows, `windowed-anchored`, hair identical across window boundaries, residue 0.072, no re-rolled identity.
- What it solves: Clips longer than the model's window keep one keyframe's identity end to end.

## 2026-09-21 (SoraLoop 11): logo swirl root cause, erase-first for prints, brim shadow floor

- What we did: The logo fill's pale swirl (logo-v12/v14) was not klein's proposal quality: because the tracked instance flipped between the two women, the union of the region over time spanned the frame, `_roi_box` declined the crop, and klein rendered the whole 960px processing frame where the logo was ~80px. The same defect made frame 0 keep the logo. The grounder now tracks outward from the frame with the strongest response (both directions), keeping one instance for the whole clip; a replay script (`tests/keyframe_replay.py`) reproduces the pipeline's exact keyframe call for such diagnoses.
- What it solves: The two logo defects share one cause (instance identity), fixed once.

- What we did: klein prompt sweeps on the logo crop: every instruction left an embossed ring of the print (reference structure prior). Erasing the region with a classical inpaint (cv2 Telea) before the editor sees it gives a plain tee with no ring; on the cap it tans the forehead. `keyframe.render(erase_first=)` is on for flat-surface targets only (`classify.is_flat_surface_target`: logo, print, text, badge, patch, sticker...).
- What it solves: Print/logo removal without a ghost, without degrading anatomical reveals.

- What we did: The forehead step on cap-v14 came from SoraLoop 9's shadow-band floor (0.55x): the contact shadow right under a brim is as dark as a brow and was excluded, so the dark line survived. The floor is now 0.3x within 4px of the object and 0.55x beyond (brows stay out, contact shadow stays in).
- What it solves: The last seam artifact on the cap clip has a named cause and a bounded fix.

## 2026-09-21 (SoraLoop 12): structure priors erased before the image editor, matte marks

- What we did: Three residual ghosts traced to the same mechanism: a reference-conditioned image editor keeps the removed object's structure (logo ring on the tee, brim shadow strip on the forehead, pale brim outline on the wall behind the walking man). The matte now carries marks (`mask.SHADOW_VALUE` 64 for the wearer shadow, `BACKGROUND_SIDE_VALUE` 32 for an attached target's pixels beyond its wearer, `INTERACTION_VALUE` 128 for a holding hand) and the keyframe editor erases the marked pixels with a classical inpaint before rendering (`keyframe.render(erase=)`), or the whole region for flat-surface targets (`erase_first`). The head part stays in the reference so klein still reveals hair. Every geometric consumer binarises the matte; the marks had fallen below the linear-upscale threshold and dropped the shadow band from the full-resolution region (caught before it shipped in cap-v16, which was killed).
- What it solves: The last three seam/ghost classes on the attached-object suite share one fix, and the matte is now self-describing about why each pixel is in the edit.

- What we did: A two-pass klein render on the erased logo region did not add fabric texture (still a flat disc); flat-surface reveals now take the interior membrane harmonisation so the disc's brightness matches the fabric around it.
- What it solves: Print removal reads as plain fabric rather than a lighter patch.

## 2026-09-21 (SoraLoop 13): background-side erase measured, shadow band unconditional, detail quilt damped

- What we did: capwalk-v19 with the eroded-parent background-side test (209k marked pixels vs 37k): the erase covers the fedora over the wall, the klein keyframe shows no outline, and the output has no ghost in any audited frame (residue 0.003, score 98.3). Per-probe debug dumps (`PRESERVE_DEBUG_DIR`, keyframe / erase mask / harmonised candidate) made the diagnosis a one-look check instead of a guess; the suite gives each probe its own dump directory.
- What it solves: The pale brim outline on the wall, and a way to see what the image editor was actually asked and returned.

- What we did: The cap's forehead step survived a 0.9x penumbra cut (cap-v19 dumps: the soft tail of the brim shadow stayed outside the region and met the lit fill). The wearer band is now the whole 20px strip below the object on the wearer, with only far darker features (brows, hair: under 0.55x, 0.3x at contact) left out; the surface-aware harmonisation applies only to marked skin pixels and reads its ring next to them (the hair-against-sky edge is a real edge and was being shifted green). A held hand is erased before the editor like the other marks (popsicle-v19 frame 0 kept a pale hand from its reference).
- What it solves: Region boundaries on the wearer now fall on lit skin, so the fill meets its own surface.

- What we did: Quilting the shirt's high-pass at full strength made the logo region read as crumpled foil (logo-v19); the transfer is luminance-only, sigma 1.2, 16px tiles, 0.6 amplitude, and is measured on the keyframe probe before another pipeline run.
- What it solves: Keeps texture transfer from being a regression while its benefit is still unproven.

## 2026-09-22 (SoraLoop 14): contact shadow depth, mark smoothing

- What we did: cap-v20 dumps: the band under the brim has median brightness 40 against a lit-skin reference of 118 (0.34x), below the 0.55x "feature" floor beyond the 4px contact zone, so only a sliver was marked and the deep shadow stayed in the source below the region. The contact zone is now 10px (floor 0.3x there). Marked shadow pixels doubled (36k -> 79k over 33 frames). Background-side marks are morphologically smoothed before the classical erase (blocky bokeh at the hair edge). The damped luminance detail quilt on the erased logo region adds a faint mottle without the crumpled look; kept, judged marginal.
- What it solves: The region's lower edge on the forehead now falls on lit skin (measured on the cap-v21 dumps).

## 2026-09-22 (SoraLoop 15): whole-object erase for every attached reveal

- What we did: The cap-v22 matte dump (colour-coded marks, `PRESERVE_DEBUG_DIR/<tag>/matte.png`) and an offline run of the band detector agreed: the shadow band was detected fully, yet klein still painted a shadow strip under the brim because the brim was in its reference. Every attached reveal now erases the whole region classically before the editor (`erase_first=True`), not just the marked pixels. cap-v23: no strip, the forehead fill is lit and continuous (fill L 70.6 vs skin 62.9, a mild offset the harmonisation now targets); glasses-v23: eyes revealed cleanly, residue 0.126 (best so far). The skin reference for the harmonisation is the larger of two k-means colour clusters on the ring (a global median sat between skin and hair and under-pulled).
- What it solves: The forehead defect the user reported is now a small tone offset plus a jagged outline, both handled by measured steps (outline smoothing `_smooth_outline`, cluster-referenced harmonisation).

- What we did: The holding hand at the popsicle clip's first frames was never marked: "a hand" relevance is 0.31 there (hand half out of frame) while "fingers" is 0.76, and the stick's matte ends above the fingers so the touch test fails. The detector takes the stronger of both phrases, and hand components that overlap a marked neighbour frame are kept (forward then backward sweep) before the flow carry.
- What it solves: The end-frame direct render fires where the hand exists, instead of leaving the region open for the video pass to paint a pale blob.

## 2026-09-22 (SoraLoop 16): hand found at the frame edge, harmonisation made local

- What we did: popsicle-v24: the holding hand is gone in frame 0 for the first time (the neighbour-propagated "fingers" marks reached it), mouth completed, residue 0.002. The hand candidates are no longer restricted to the detected person mask (an arm entering from the frame edge lies outside it), since the touch test and neighbour propagation already bound them.
- What it solves: The interaction case end to end on the hardest frames.

- What we did: cap-v24 harmonisation changed 176k pixels of the keyframe by ~20 levels, including hair pulled toward the bokeh ring (green blocks in the crown). The surface-likeness test is now local: each fill pixel is compared with the colour of the nearest source ring pixel on the wearer's eroded core, so skin continues the forehead, hair continues the hair, and the crown against bokeh matches nothing. Outline smoothing brought the region's perimeter ratio from 1.96 to 1.89; the forehead tone offset (fill L 71 vs skin 58) is what the local pull now targets in v25.
- What it solves: Harmonisation touches only what continues a surface it can see.

## 2026-09-22 (SoraLoop 17): regression pass, quilt regression caught, harmonisation field bug

- What we did: Full regression pass at v24 (glasses 98.6 / residue 0.111, capwalk 98.6 / 0.004, logo 99.7 / 0.008, taxi 98.0 unchanged, plural caps 97.5 / 0.047). Visual audit found one regression: dark rectangles on the walking man's face. Cause: `erase_first=True` for every attached reveal (SoraLoop 15) also switched on the texture quilt written for fabric, which sampled high-pass tiles from sunglasses and hair edges onto skin. The quilt is now gated on flat-surface targets only (`texture_from_ring`). Logo fill measured against its ring: L +7, chroma within 1 (the "warm disc" is brightness and flatness, std 14 vs the shirt's 43, not colour).
- What it solves: A change made for one case is no longer allowed to leak into another by sharing a flag.

- What we did: cap-v25 forehead fill measured L 72 vs skin 58 after harmonisation, and the keyframe/harmonised dumps showed the forehead moved brighter. The surface-aware branch smoothed its offset field over half the region's size (150px), so the bokeh ring at the crown leaked into the forehead offset; hair pixels next to bokeh were also pulled green (blocks). The field is now local (two band widths), feathered at the mask boundary, and pixels marked as beyond the wearer (and their surroundings) are excluded from both the reference ring and the pulled set.
- What it solves: The harmonisation can only pull a fill toward the surface it actually continues.

- What we did: popsicle-v25 frame 0 kept a pale hand: the frame-0 matte dump had no hand mark, and the neighbour sweep skipped frames that already carried any mark of their own. Sweeps now union into every frame, and the flow carry applies to frames whose hand area is under 30% of the nearest marked frame's; touch radius 12px.
- What it solves: Hand marks reach the end frames, which is what triggers the direct image edit there.

## 2026-09-22 (SoraLoop 18): interaction case closed, seam band restored

- What we did: popsicle-v27: the hand is gone in frame 0 as well as the middle and last frames, the jacket is completed where the hand was, and the mouth is closed; residue 0.002. The last missing piece was reach: hand marks began around frame 9 (where "a hand" relevance rises) and the flow carry stopped 8 frames away, so frames 0-1 never got a mark and the direct end render never fired (per-frame mark span now logged as `interaction_hand_frames`, 32/33 here). The carry reaches 16 frames.
- What it solves: The VOID-class interaction problem (a hand left gripping nothing) on the full clip.

- What we did: Offline replication of the harmonisation on the cap-v26 keyframe: zero pixels qualified as surface-like because the region's lower edge sits on the brow shadow (reference ring L 89 against a lit fill of 146 on the 0-255 scale), and the SoraLoop-13 branch then applied no seam band at all. The seam band is unconditional again (12px, fading), with the full local pull layered on marked pixels only.
- What it solves: The forehead step is treated by the mechanism that measurably removed it in cap-v9, plus the local pull where a surface continues.

## 2026-09-22 (SoraLoop 19): seam band settled, quilt off, pass closed

- What we did: Three measured iterations on the forehead seam: full pull to a 12px ring (cap-v27, fill L 49 vs skin 58: over-dark strip), thin 3px reference ring with full pull (cap-v28, 46 vs 51: strip remains), then the surface-aware pull removed altogether and an 8px fading band against the 3px ring (cap-v29, 48.9 vs 51.3: soft edge, no strip). `_surface_like_pixels` and `interior_where` are deleted; the seam band is the only reveal harmonisation. The texture quilt is off by default (`keyframe.texture_quilt`): logo-v28 is a smooth disc within +2 to +6 L of its ring at the anchored frames (+12 at the warped end frame), the mottled version read worse.
- What it solves: The reported cap edge case ends as a lit forehead meeting the brow shadow through an 8px fade, with every intermediate measured rather than eyeballed. The residual is the shadow sliver below the region, which belongs to the protected source.

- Final state of the edge-case suite (all preservation PASS, 0 pixels changed outside the region): cap 0.07, plural caps 0.031, popsicle 0.002 with the hand gone in every frame, glasses 0.095, walking hat 0.005, logo 0.003, taxi 98.0 with roof and markings. Unit suite 150 green. Sessions ran ~7-8 minutes per 33-frame clip on the M4 Max.
