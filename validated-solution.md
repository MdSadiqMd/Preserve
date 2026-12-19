# Production Architecture for Localized AI Video Editing

Validated against primary research, codec specifications, and official product documentation. Research reviewed through August 10, 2026.

## Executive Answer

It is possible to edit a selected part of a video without allowing an AI model to alter the rest of the picture, but that guarantee must be enforced by the application and delivery pipeline, not trusted to the model.

The production rule is:

> Keep the original video as the immutable source of truth. Generate or reconstruct only a patch for an explicitly authorized region, composite that patch over the original, and restore every protected sample from the source after all generative and color-processing stages.

For strict preservation, deliver the original asset plus a lossless, time-addressed RGBA patch and manifest. A flattened H.264, HEVC, AV1, or ProRes output can look unchanged outside the edit, but a normal lossy re-encode cannot guarantee exact decoded samples there.

The correct method depends on the edit:

| Edit | Preferred method |
|---|---|
| Color, exposure, blur, redaction | Tracked matte plus conventional effect |
| Screen, sign, label, or logo replacement | Planar track, supplied graphic, and occlusion mattes |
| Small blemish, wire, marker, or dirt | Clone, tracked patch, clean plate, or constrained inpaint |
| Object removal where background is visible in other frames | Temporal pixel/feature propagation |
| Object removal where background is never visible | Propagation first, generative video inpainting only for unknown pixels |
| Wardrobe, product, character, or large semantic replacement | Reference-conditioned video generation inside a reviewed work region, then conventional compositing |
| Evidence, medical, legal, or documentary footage | Conventional methods and an audit trail; do not use undisclosed generative reconstruction |

## 1. Define What “Unchanged” Means

“Unchanged” is ambiguous. The acceptance criterion must name the comparison domain.

| Requirement | Meaning | Feasible approach |
|---|---|---|
| Original file unchanged | Every byte of the source asset remains identical | Preserve the source and deliver a sidecar patch |
| Unedited encoded packets unchanged | Compressed packet payloads outside an affected dependency interval remain identical | Stream-copy only where a conformant closed-boundary splice with compatible codec parameters, reference behavior, packetization, and container framing is proved; otherwise use a sidecar or re-encode the complete stream |
| Protected decoded samples unchanged | Numeric samples outside the allowed region compare equal | Hard source restoration in a declared pixel format plus lossless output |
| Protected reference-rendered RGB unchanged | RGB values are equal in a pinned reference rendering pipeline | Fix decoder, chroma upsampling, color transform, scaling, output raster format, and renderer |
| Surroundings look unchanged | Differences are not perceptible in normal viewing | High-quality mezzanine or distribution encode plus visual QC |

These guarantees are not interchangeable:

- A different lossless encoder may produce different file bytes while decoding to identical samples.
- A remux may preserve packet payloads but change container bytes, indexes, timestamps, or metadata.
- Equal stored YCbCr samples can render differently if range, matrix, transfer, primaries, chroma siting, or HDR metadata changes. Equality on arbitrary physical displays is not a portable service guarantee.
- A visible edit necessarily changes the containing encoded frame or packet. Whole-file byte equality is therefore possible only by retaining the original and carrying the edit separately.

### Recommended production contract

Use one of these explicit service levels:

1. **Strict source preservation:** immutable original plus lossless patch and manifest.
2. **Exact flattened master:** lossless output in a declared canonical sample representation, verified after encoding and decoding.
3. **Perceptual master:** high-quality mezzanine or distribution output with numerical tolerances and human QC.

Do not promise “byte-for-byte unchanged outside the mask.” Compressed video bytes do not generally map one-to-one to spatial pixels. Promise source-file fixity, packet-payload equality, decoded-sample equality, or perceptual similarity as separate properties.

## 2. Preservation Invariant

For frame presentation timestamp \(t\), define:

- \(S_t\): source frame in the canonical working representation.
- \(P^s_t\): generated or reconstructed straight-alpha patch color.
- \(P^p_t=A_t\odot P^s_t\): the corresponding premultiplied patch color.
- \(A_t\): patch alpha, including core and transition pixels.
- \(R_t\): binary allowed-change region.
- \(Q_t = 1-R_t\): protected region.

The alpha support must be contained by the allowed region:

\[
\operatorname{support}(A_t) \subseteq R_t
\]

For an opaque source, composite a straight-alpha patch as:

\[
C_t = A_t \odot P^s_t + (1-A_t) \odot S_t
\]

If the stored patch is premultiplied, use the equivalent equation without multiplying its color by alpha again:

\[
C_t = P^p_t + (1-A_t) \odot S_t
\]

If the source also has alpha, use the complete premultiplied source-over equations for both color and output alpha.

Then enforce the protection rule after model decoding and after any operation that could alter protected samples:

\[
F_t = \operatorname{where}(R_t,C_t,S_t)
\]

Implement this as indexed assignment or selection, not floating-point multiply/add. Multiplication is unsafe because `0 * NaN` and `0 * Inf` can contaminate a nominally protected value.

The testable invariant is:

\[
Q_t(x,y)=1 \Rightarrow F_t(x,y)=S_t(x,y)
\]

This is an exact array-stage guarantee only when source and result have the same dimensions, channel layout, bit depth, range, and color representation. Convert the candidate to the final declared stored representation first, then restore protected samples from the source in that same representation. No color conversion, rescale, chroma subsample, dither, or filter may follow before lossless encoding.

In 4:4:4 representations, a two-dimensional mask can be broadcast across components. In subsampled YCbCr, define native-grid masks \(R^Y_t\), \(R^{Cb}_t\), and \(R^{Cr}_t\), and their protected complements. Derive chroma authorization from the complete support of the fixed downsampling and upsampling kernels.

Hugging Face’s Diffusers documentation explicitly warns that inpainting checkpoints may modify unmasked content and provides `apply_overlay()` to force the unmasked source back into the result.[11] This supports the architectural distinction: a model mask guides generation; the post-decode composite enforces preservation.

## 3. End-to-End Production Pipeline

```text
immutable source asset
  -> probe, hash, and register metadata
  -> split at shot boundaries and select exact PTS interval
  -> classify the edit
  -> build tracked object, alpha, effect, occluder, allowed, and protected masks
  -> recover known pixels from real frames where possible
  -> generate only genuinely unknown content
  -> restore original foreground occluders
  -> color-manage and composite the patch
  -> hard-restore protected source samples
  -> render a lossless master or package source plus patch
  -> encode distribution copies separately
  -> run exact, temporal, metadata, audio, and visual QC
```

### 3.1 Ingest and lock the source

Before editing:

- Store the original as immutable or write-protected.
- Record a SHA-256 hash of the complete source file.
- Record stream indexes, codecs, pixel format, dimensions, sample aspect ratio, field order, time base, start time, frame rate fields, color metadata, HDR side data, audio streams, subtitles, chapters, and data tracks.
- Preserve camera, lens, timecode, and editorial metadata where available.
- Record the decoder and application versions used for exact comparisons.

Do not normalize frame rate, resolution, color, or audio at ingest unless that conversion is an explicit and documented new source of truth.

### 3.2 Select by presentation timestamp, not assumed frame number

The common calculation `frame = seconds * fps` is valid only after confirming constant frame rate, accounting for stream/timeline start, and defining exact interval rounding. Use half-open edit intervals in the source stream's rational time base. For variable-frame-rate or irregular media:

- Address source frames by stream index, exact integer PTS and time base, and presentation ordinal.
- Preserve each frame’s duration.
- Map each patch frame to a source PTS, not merely a filename index.
- Compare timing with rational integers, not rounded decimal seconds.
- Process context handles if the model needs them, but publish changes only at authorized timestamps.
- Record missing or discontinuous timestamps explicitly and fail strict mode if a patch frame cannot be mapped uniquely.

Split work at cuts. A temporal model must not infer continuity across unrelated shots.

### 3.3 Classify before choosing AI

Use the least generative method that can produce the edit:

1. Parameter change: grade, blur, sharpen, exposure, or relight through a tracked matte.
2. Explicit asset: track and composite supplied text, artwork, screen content, or a rendered object.
3. Known-pixel repair: clone, clean plate, temporal donor frame, or flow/feature propagation.
4. Unknown-pixel reconstruction: generative video inpainting.
5. Semantic replacement: reference-conditioned video editing, followed by a bounded composite.

Conventional compositing is not a fallback. It is the preferred implementation whenever source or supplied pixels can express the requested result.

## 4. Mask and Layer Design

A single dilated binary object mask is insufficient for professional work. Maintain these logical layers:

```text
M_object       visible old object
A_object       subpixel alpha for hair, blur, transparency, and defocus
M_cleanup      area needed to remove old-object residue
M_effects      shadows, reflections, splashes, or other induced effects
M_occluders    original foreground elements that must remain above the replacement
R_allowed      every sample authorized to change, including the transition band
Q_protected    complement of R_allowed
```

### Core rules

- Every sample location where feather or alpha can contribute to the result must belong to `R_allowed`, even if a candidate happens to equal the source there.
- Dilation is not harmless. It expands the authorized edit area.
- A larger replacement requires room for both old and expected new geometry.
- Motion-blurred boundaries need alpha coverage, not a hard silhouette.
- A foreground hand crossing a shirt should usually be restored as an original occluder above the generated shirt, not regenerated with it.
- Shadows and reflections may extend far beyond an object segmentation mask.
- If an object-induced shadow lies in a protected area, removing the object and preserving that shadow region are contradictory requirements. Product policy or the user must choose which invariant wins.

SAM 2 identifies motion, blur, deformation, occlusion, illumination changes, and lower video resolution as persistent video-segmentation challenges.[7] MatAnyone provides evidence for stable fractional-alpha propagation in human video matting and illustrates why segmentation alone is insufficient at hair and similar boundaries; arbitrary objects require separate validation.[5] Generative Omnimatte explicitly models object-associated effects such as shadows and reflections as layers.[6]

### Human review is mandatory

Track masks forward and backward, then inspect at full resolution. Correct the first frame where drift starts; otherwise the error will propagate. Store artist corrections and final mattes as versioned assets.

## 5. Model-Level Architecture

### 5.1 Recover real pixels before generating new ones

For removal, first determine whether the hidden background appears elsewhere in the shot.

ProPainter combines completed optical flow, image propagation, feature propagation, and a mask-guided sparse transformer.[1] This is preferable to unconstrained generation when another frame contains valid source evidence. DiffuEraser similarly uses a propagation result as a prior before diffusion generates unknown detail.[8]

Use a confidence-gated hierarchy:

```text
same-frame clone or clean plate
  -> temporal pixel propagation
  -> feature propagation
  -> generative completion only where evidence is absent or unreliable
```

Optical flow is not ground truth. Expect failures around disocclusions, motion blur, repeated texture, fast motion, deformation, and parallax. A flow confidence map must decide where copied pixels are accepted.

### 5.2 Use a video model, not independent image inpainting

Independent per-frame image generation causes texture crawling, identity drift, shape changes, and flicker. A suitable video system uses one or more of:

- Temporal or motion attention.
- Flow-guided propagation.
- Feature correspondences across frames.
- Anchor or reference frames.
- Overlapping inference windows.
- Persistent identity tokens or subject adapters.
- A second temporal refinement pass.

AVID uses motion modules, adjustable structure guidance, overlapping temporal sampling, and middle-frame attention for variable-length inpainting.[2] TokenFlow propagates diffusion features through frame correspondences to improve edit consistency.[3] These methods improve average behavior; neither provides a formal no-flicker guarantee.

### 5.3 Separate context preservation from generation

A strong inpainting architecture separates:

```text
Context path:
  masked source frames
  mask pyramid
  neighboring-frame features
  optional flow, depth, edge, pose, or camera conditions

Generation path:
  noisy target-region latents
  text instruction
  reference identity features
  optional structure and motion controls

Output:
  decoded patch and alpha/confidence assets
```

VideoPainter reports a dual-stream design that injects source context into a video diffusion transformer and carries identity features between windows.[9] Treat this as research evidence, not a preservation guarantee. The VAE and model can still influence pixels across a latent boundary.

### 5.4 Match controls to the edit

| Requirement | Useful conditioning | Limitation |
|---|---|---|
| Preserve motion/layout | Flow, pose, depth, edge, or source-feature conditions | Dense controls can overconstrain a large shape change |
| Preserve exact product/person identity | Multiple references, identity adapter, subject-specific LoRA | Hidden views, text, logos, and topology can still be hallucinated |
| Replace with a different shape | Sparse semantic trajectories plus identity conditioning | Needs valid point correspondences and manual correction |
| Long clip | Native model window, overlap, anchors, identity memory | Drift and boundary inconsistency still accumulate |
| Reproducible rerun | Pinned model, VAE, code, scheduler, precision, backend, seed, and inputs | Cross-version and cross-platform equality is not assured |

VideoSwap provides evidence that sparse semantic point correspondences are useful when the replacement shape differs significantly from the source.[4]

### 5.5 Context window size is model-specific

There is no validated universal rule such as “8 to 24 context frames on each side.” Choose window and overlap from:

- The model’s training and supported inference length.
- Temporal compression and memory limits.
- Motion speed and occlusion duration.
- Whether a target disappears and later reappears.
- Validation on representative shots.

For offline finishing, bidirectional context is usually preferable. Validate every sliding-window boundary. “Any length” means windowed or recurrent inference, not immunity to long-term drift.

### 5.6 Prompts and seeds are controls, not guarantees

- A negative prompt steers generation away from encoded concepts. It does not impose pixel equality or temporal constraints.
- Lower denoising strength generally resembles the source more, but may fail to perform the edit.[11]
- Stronger source conditioning generally reduces drift, but does not eliminate it.
- A fixed seed improves repeatability only with the rest of the stack pinned.
- PyTorch states that complete reproducibility is not guaranteed across releases, platforms, or CPU and GPU execution, even with identical seeds.[12]

Store this provenance for every candidate:

```text
model and weight hashes
VAE and adapter hashes
inference code and container image digest
sampler, scheduler, steps, guidance, strength, and seed
precision and attention backend
GPU model and driver
prompt, negative prompt, references, masks, and control inputs
window size, overlap, anchors, and temporal pass settings
```

## 6. Application-Level Workflows

### 6.1 Conventional finishing: highest reliability

Use After Effects, DaVinci Resolve/Fusion, or Foundry Nuke when the edit can be tracked, cloned, painted, graded, keyed, or composited.

**Adobe After Effects**

- Roto Brush creates and propagates a correctable foreground matte; Refine Edge handles difficult boundaries.[21]
- Content-Aware Fill uses a matte, spatial/temporal context, and optional artist-created reference frames to generate a separate fill layer.[20]
- Best for small-to-medium removal with source evidence and artist review.
- It cannot know the true hidden background and commonly needs help with parallax, reflections, shadows, dynamic textures, or large removals.

**DaVinci Resolve and Fusion**

- Power Windows, qualifiers, and tracking are suitable for localized grades.
- Patch Replacer copies an explicit donor region and is preferable for small repairs.
- Object Removal, a DaVinci Resolve Studio feature, uses a tracked window and scene analysis to reconstruct a region.[22]
- Fusion provides planar tracking, paint/clone workflows, clean plates, occlusion mattes, and reviewable node graphs.[23]

**Foundry Nuke**

- Use Roto/RotoPaint, point/planar/camera tracking, clean plates, projections, temporal offsets, and Inpaint for hero-shot cleanup.
- CopyCat, available in NukeX and Nuke Studio, can learn repetitive, shot-specific operations from artist-approved input/ground-truth examples, but only generalizes as well as its training coverage.[24]

The finishing pattern is always:

```text
original plate as base
  + localized correction or patch
  + foreground occluders restored from the plate
  + edge, blur, defocus, grain, and color matching
  -> final hard protected-region restore
```

### 6.2 Local generative workflows

Use a local workflow when media cannot leave controlled infrastructure or when exact model/version pinning matters.

| Need | Candidate | Evidence status |
|---|---|---|
| Background recovery from other frames | ProPainter | Peer-reviewed, ICCV 2023[1] |
| Text-guided masked inpainting | AVID | Peer-reviewed, CVPR 2024[2] |
| General reference/mask/control editing | VACE | Peer-reviewed, ICCV 2025, with research implementation; validate checkpoint/license/version[25] |
| Long-window inpainting | VideoPainter | Preprint/research implementation[9] |
| Object and interaction deletion | VOID | Accepted at ECCV 2026 with official implementation; specialist, not a general replacement model[10] |

For ComfyUI or another graph runner:

```text
controlled decode
  -> reviewed mask/alpha import
  -> short shot plus model-specific handles
  -> source propagation
  -> local video inpainting or replacement
  -> export patch, alpha, and confidence
  -> conventional compositor
  -> hard protected-region restore
  -> lossless render and QC
```

Treat custom nodes as arbitrary code. Pin commits and dependencies, prefer auditable model formats, isolate inference, restrict outbound network access, scan dependencies, and preserve workflow JSON plus weight hashes. Model licenses, code licenses, and output rights are separate checks.

### 6.3 Hosted video editing

Hosted tools can be effective for concepting and candidate generation, but they are the weakest choice for strict locality and reproducibility.

Before adopting a hosted provider, verify in the signed agreement:

- Whether arbitrary customer footage and an explicit mask are accepted.
- Input duration, frame rate, resolution, aspect ratio, and codec constraints.
- Whether the API returns a patch/alpha or only a regenerated full frame.
- Data retention, deletion, training use, region, subprocessors, encryption, access logs, and incident terms.
- Model version pinning, deprecation policy, moderation behavior, and retry billing.
- Commercial output rights, attribution, likeness, trademark, and indemnity terms.

Runway documents video-to-video editing capabilities, but a hosted model output still carries no exact-pixel locality guarantee.[26] If a service returns only full frames, treat the result as a candidate plate: extract the approved patch and composite it over the original locally.

Do not infer editing support from a provider’s text-to-video product. Confirm the current endpoint contract and production status directly.

## 7. Color and Alpha Pipeline

### 7.1 Composite in an appropriate linear-light space

For physically meaningful soft edges:

1. Interpret source and patch using declared color metadata.
2. Convert both to the same common linear-light RGB representation. Use scene-linear RGB for scene-referred material and display-linear RGB for display-referred material.
3. Normalize straight versus premultiplied alpha correctly.
4. Composite using source-over.
5. Apply the intended output transform and convert the candidate to the final stored representation.
6. Restore protected source samples from the source in that final representation.
7. Perform no further pixel transform before lossless encoding.

The W3C source-over definition and premultiplied form are the relevant compositing basis.[13] OpenEXR documents scene-linear practice for scene-referred VFX imagery and uses the premultiplied convention where `foreground + (1-alpha) * background` performs the over operation.[18]

Do not multiply premultiplied RGB by alpha a second time; that creates dark fringes. PNG stores unassociated alpha as a linear fraction of opacity, while OpenEXR conventionally uses premultiplied/associated alpha.[28] Declare the association in the patch manifest instead of guessing from the extension.

If native source samples must remain equal, do not round-trip protected pixels through linearization and an inverse transfer function. Composite the allowed region in the managed space, convert the candidate to the canonical output representation, and then copy protected samples from the canonical source.

### 7.2 Chroma subsampling changes the mask problem

In 4:2:0, one chroma sample serves a 2 by 2 luma neighborhood; in 4:2:2, chroma is shared horizontally. Therefore:

- A one-pixel RGB edit can require changing chroma shared with nominally protected neighbors.
- Chroma downsampling filters may affect a wider neighborhood than one chroma cell.
- Exact displayed-RGB equality immediately beside a colored edit may be impossible in 4:2:0.

For strict work, choose one:

1. Composite and preserve a lossless RGB or 4:4:4 master.
2. Expand `R_allowed` to include every affected chroma cell and resampling-kernel footprint.
3. Define and test separate luma and chroma allowed masks in the native YCbCr planes.

Never rely on an application or FFmpeg filter’s default output pixel format. Set it explicitly and verify the rendered file.[15]

### 7.3 Preserve signal metadata

Validate at minimum:

```text
pixel format and component bit depth
full or limited range
matrix coefficients / color space
transfer characteristic
color primaries and white point
chroma sample location
sample aspect ratio and field order
ICC, OCIO, or ACES interpretation
mastering-display and content-light metadata
dynamic HDR metadata where applicable
```

Changing metadata tags does not convert pixel values, and converting pixel values without updating tags is also incorrect.

For interlaced material, either reject strict flattened editing or define authorization, tracking, compositing, and QC per field while preserving field order and cadence. Deinterlacing, field blending, or field-rate conversion creates a new canonical source and cannot preserve native protected samples.

## 8. Delivery Architecture

### 8.1 Strict option: original plus patch

This is the strongest design:

```text
original video, unchanged
lossless cropped RGBA patch sequence
allowed-change mask
exact source PTS and duration mapping
compositing and color manifest
hashes and QC report
```

OpenEXR is well suited to VFX patches because it supports arbitrary channels, premultiplied alpha conventions, and distinct display/data windows for a cropped region of interest.[18] Use a lossless compression mode such as ZIP, ZIPS, PIZ, or RLE when exact stored samples matter; OpenEXR also has lossy modes, so the extension alone is not a guarantee. Lossless compression preserves the samples presented to it, but conversion from `FLOAT` to `HALF` or another channel type is a separate potentially lossy operation.

A minimal patch manifest should contain:

```yaml
schema_version: 1
source:
  asset_sha256: "..."
  video_stream_index: 0
  time_base: "1/90000"
  canonical_pixel_format: "..."
  color_primaries: "..."
  transfer: "..."
  matrix: "..."
  range: "..."
patch:
  files: "patch.%06d.exr"
  compression: "ZIP"
  channels: {R: "HALF", G: "HALF", B: "HALF", A: "HALF"}
  color_space: "ACEScg"
  linear_light: true
  alpha_association: "premultiplied"
  compositing_operator: "source-over"
  display_window: [0, 0, 1919, 1079]
  outside_data_window: "transparent-black"
frames:
  - source_pts: 378000
    duration: 3000
    presentation_ordinal: 126
    file: "patch.000001.exr"
    data_window: [612, 244, 1031, 947]
qc:
  protected_sample_tolerance: 0
```

Production manifests should also identify patch hashes, channel names and types, chromaticities, transfer or explicit linear-light status, coordinate convention, mask semantics, software/model provenance, pixel aspect ratio, field order, and any resampling assumptions.

### 8.2 Exact flattened master

FFV1 is defined as a lossless intra-frame codec intended for preservation and intermediate use.[17] It losslessly preserves the logical samples accepted by a conformant encoder. Exactness therefore requires an explicitly supported pixel format, no automatic pre-encode conversion, a verified encode/decode round trip, and separate validation of container timing, color metadata, HDR side data, and attachments.

PNG losslessly preserves its represented integer reference-image samples and stores unassociated alpha. Conversion from native YCbCr, floating point, a different bit depth, or premultiplied alpha may already have changed data.[28] Image sequences also need explicit timing and separate audio handling.

### 8.3 Perceptual master and distribution

Apple specifies that ProRes 4444 supports a mathematically lossless alpha channel of up to 16 bits, while its color channels are visually or virtually lossless rather than numerically lossless.[19] ProRes 4444 is an excellent VFX mezzanine but not a zero-color-difference format. Verify encoder profile, alpha-depth setting, input alpha representation, and a decoded alpha round trip before relying on its alpha property.

Typical H.264, HEVC, and AV1 distribution configurations are lossy and often use inter prediction, although the standards also define all-intra and, under specific profiles or syntax constraints, lossless operation.[30][31][29] Ordinary distribution encodes may change protected samples through quantization, color conversion, chroma resampling, in-loop filters, and rate control. Inter prediction is not inherently lossy, but it creates cross-picture dependencies.

Produce distribution files from the approved master and apply a declared perceptual tolerance. Do not use them as the preservation proof.

## 9. Audio, GOPs, and Container Handling

### Audio

- Explicitly map every desired audio, subtitle, and data stream.
- Use audio streamcopy only when the target container requires no payload-changing framing conversion or bitstream filter. Verify demuxed packet hashes after final muxing whenever packet-byte preservation is claimed.
- Verify packet payload hashes, timestamps, durations, language, disposition, channel layout, and A/V synchronization.
- Separately hash decoded PCM if sample equality is required.

### Predictive video and GOP boundaries

An edited reference frame can affect later dependent frames. Packet-preserving replacement is feasible only after proving that the replacement interval is closed at independently decodable boundaries and that the replacement bitstream has compatible codec parameters, parameter sets, reference-picture behavior, packetization, and container framing. Open-GOP dependencies may extend before and after the visible edit.

For packet-preserving surgery:

1. Find independently decodable random-access boundaries.
2. Inspect actual dependencies, recovery behavior, reordered pictures, and parameter sets, not only keyframe flags or visible frame numbers.
3. Re-encode the complete closed dependency interval with compatible stream parameters.
4. Stream-copy eligible packets outside it and account for muxer-required or automatic bitstream filters.
5. Validate the complete splice with independent decoders and verify demuxed packet hashes and timing after final muxing.

FFmpeg defines streamcopy as packet copying without decode, filtering, or encode; filtering cannot be applied to a stream-copied stream.[14] Streamcopy does not by itself promise identical packet bytes when framing or bitstream filters are required. Remuxing also does not make the new container byte-identical to the source. If the splice cannot be proved safe, use a sidecar patch or re-encode the complete video stream.

## 10. Quality Gates

Visual review alone is insufficient. Run all applicable gates against the delivered artifact, not only the pre-encode compositor output.

### 10.1 Source and provenance

Pass conditions:

- Source SHA-256 matches ingest.
- Every patch, matte, reference, model, and workflow asset is versioned and hashed.
- Model and software provenance is complete enough to reproduce or audit the run.

### 10.2 Decode and timeline integrity

Compare source and result by exact PTS:

- Frame count.
- PTS and duration sequence.
- First and last presentation timestamps.
- Time base and stream start relationship.
- No unintended duplicate or dropped frames.
- No patch-frame hold outside the authorized interval.

`ffprobe -show_frames/-show_packets` exposes timing, and `-show_data_hash` can hash demuxed packet payloads and stream extradata.[16] FFmpeg's `framehash` muxer hashes each resulting audio/video packet after the selected decode/conversion path and reports stream index, DTS, PTS, duration, size, and hash.[27] Pin the FFmpeg build, decoder, stream mapping, pixel/sample format, and frame-sync behavior.

### 10.3 Exact protected-sample test

For each edited frame aligned by PTS:

```python
import numpy as np

allowed = (
    np.asarray(core_mask, dtype=np.bool_)
    | np.asarray(transition_mask, dtype=np.bool_)
)
protected = ~allowed

assert output.shape == source.shape
assert output.dtype == source.dtype

if output.ndim == protected.ndim + 1:
    protected = np.broadcast_to(protected[..., None], output.shape)

if np.issubdtype(output.dtype, np.floating):
    unsigned = np.dtype(f"u{output.dtype.itemsize}")
    output_bits = np.ascontiguousarray(output).view(unsigned)
    source_bits = np.ascontiguousarray(source).view(unsigned)
    mismatch = output_bits != source_bits
else:
    mismatch = output != source

assert not mismatch[protected].any()
```

This example uses bit-pattern equality for floating-point samples, so different NaN payloads and positive versus negative zero fail strict mode. If the contract instead allows numeric float equality or a tolerance, define that separately rather than silently casting values to integers.

A production report must include:

```text
PTS
plane or component
mismatching sample count
mismatching pixel count
maximum absolute difference
first mismatch coordinate
bounding box of mismatches
```

For packed RGB, count a pixel once if any component differs. For subsampled YCbCr, compare Y, Cb, and Cr separately with native-grid plane masks. If reference-rendered RGB matters, run a second comparison through a pinned decoder, chroma upsampler, color transform, scaling algorithm, and output raster format.

Hard exactness pass condition for integer or numeric-equality contracts:

```text
mismatching samples outside R_allowed == 0
maximum absolute difference outside R_allowed == 0
```

For floating-point bit-pattern contracts, require zero bit-pattern mismatches. Report finite-value maximum absolute difference, NaN/Inf counts, NaN-payload mismatches, and signed-zero mismatches separately instead of applying a maximum operation across NaNs.

For completely unedited frames, full-frame decoded hashes should match in the canonical format.

### 10.4 Metadata and audio

Diff machine-readable probe output for:

- Pixel and color properties.
- Aspect ratio, field order, and HDR side data.
- PTS/DTS/duration and stream time bases.
- Audio, subtitle, chapter, attachment, and data-stream inventory.
- Packet hashes for streams expected to be copied.
- Decoded audio hashes when sample equality is required.

### 10.5 Edited-region quality

Human review at 100% and delivery size must check:

- Matte chatter, leaks, and halos.
- Texture boiling and temporal flicker.
- Identity and geometry drift.
- Occlusion ordering.
- Motion blur and defocus.
- Shadows, reflections, contact, and physical interactions.
- Grain/noise continuity.
- Color, exposure, black level, and sharpness match.
- Text, logos, hands, faces, product features, and legal marks.
- Window-boundary or shot-boundary discontinuities.
- A/V synchronization before, during, and after the edit.

Composite the patch over black, white, gray, and checkerboard backgrounds to expose alpha-association and edge-contamination errors.

PSNR, SSIM, VMAF, and similar metrics are secondary. They summarize distortion or perception and can hide isolated changed pixels. Strict preservation requires direct equality in the declared sample representation: code-value equality for integers or the explicitly selected numeric or bit-pattern rule for floating point.

## 11. Failure Policy

A production system must fail closed.

Reject or route to an artist when:

- Mask confidence falls below threshold or an object becomes lost.
- The target is substantially occluded, exits frame, or changes topology.
- Flow confidence is low in a region proposed for source propagation.
- A generated patch touches `Q_protected`.
- Long-window identity drift or a window seam exceeds tolerance.
- Text, logos, faces, hands, or product geometry fail review.
- Required color, timing, or audio metadata cannot be preserved.
- The final encoded artifact fails post-decode protected-sample comparison.
- The requested removal conflicts with a protected shadow, reflection, or interaction region.

Do not silently widen the edit mask to make generation easier. Mask expansion changes the authorized scope and requires approval.

## 12. Security, Rights, and Auditability

For local systems:

- Treat custom plugins and workflow nodes as executable code.
- Pin versions and hashes; scan and isolate dependencies.
- Restrict filesystem and outbound network access.
- Keep restricted media and model caches in controlled storage.
- Record operators, approvals, and asset lineage.

For hosted systems:

- Use expiring private object URLs or provider upload mechanisms.
- Do not rely on marketing pages for data-use terms.
- Contractually confirm training use, retention, deletion, region, subprocessors, and breach handling.
- Verify model-version stability and what happens to stored jobs when a model is retired.

Tool or model licenses do not clear copyright, performer likeness, privacy, trademark, location, or source-media rights. Provenance metadata can document an edit; it does not prove visual correctness or legal clearance.

## 13. Validation of the Original Proposed Answer

The original answer had the correct architectural center but mixed hard guarantees with heuristics.

| Original idea | Verdict | Production correction |
|---|---|---|
| Generate a local patch and composite over the original | Correct | Enforce after VAE decode and after color processing that could affect protected samples |
| Use a tracked spatiotemporal mask | Correct but incomplete | Add alpha, effect, occluder, allowed, and protected layers |
| Include occluding parts in the generation mask | Often wrong | Preserve foreground occluders as original layers above the patch unless they must change |
| Small dilation prevents seams | Conditional | Dilation enlarges the authorized region; derive it from matte uncertainty, blur, and sampling support |
| Low denoise, strong source conditioning, temporal attention | Useful heuristics | They improve fidelity but do not guarantee locality |
| Fixed seed makes runs reproducible | Overstated | Pin the complete execution stack; even then cross-platform equality is not assured |
| Negative prompts prevent flicker or background changes | Unsupported as a guarantee | Prompts steer semantics; they do not impose equality constraints |
| Use 8 to 24 context frames | Unsupported as a general rule | Use the model’s validated native window and shot-specific testing |
| VOID can be reprompted for object replacement | Not established | VOID is specialized for deletion and interactions; use a replacement-capable model |
| `output[mask == 0] = original[...]` guarantees preservation | Correct only at that stage | Convert to the stored representation first, use indexed assignment, permit no later pixel transform, and test the delivered decode |
| H.264/HEVC changes pixels because of inter-frame compression | Incomplete | Typical distribution loss comes from quantization/conversion/filtering; prediction creates dependencies but is not inherently lossy |
| ProRes 4444 is suitable for strict equality | Incorrect for color | Apple specifies up to 16-bit mathematically lossless alpha, but color is visually/virtually lossless; verify the actual encoder path |
| PNG/TIFF frame sequence is inherently exact | Incomplete | Exact only for represented samples; conversions, alpha semantics, timing, and audio still matter |
| Pixel diff outside the mask is sufficient | Directionally correct | Align by PTS, declare canonical format, use plane-aware masks, and test after final encode/decode |

## 14. Recommended Reference Design

For the stated requirement, adopt this default:

1. Preserve and hash the original asset.
2. Define `R_allowed` and `Q_protected` as product-level authorization data.
3. Prefer tracked conventional compositing or known-pixel propagation.
4. Use a native video inpainting/replacement model only for genuinely unknown content.
5. Generate a patch, not an authoritative replacement frame.
6. Restore original occluders and composite in a controlled linear-light workflow.
7. Copy protected samples from the source in the canonical output representation.
8. Deliver source plus lossless patch for the strongest guarantee, or a lossless flattened master when required.
9. Create lossy distribution outputs as separate derivatives.
10. Gate release on exact post-decode protected-sample equality, timeline/audio checks, and human temporal QC.

The principal-engineer conclusion is:

> The AI system may propose pixels inside an authorized work region. It must never be the source of truth for protected pixels. Preservation is a data-contract, compositing, encoding, and verification responsibility enforced outside the model.

## Sources

Primary research, standards, and official product documentation were preferred over summaries and affiliate content. Live documentation was accessed August 10, 2026; production implementations should archive or pin mutable documentation, repository commits, model checkpoints, and dependency versions.

1. Zhou et al., “ProPainter: Improving Propagation and Transformer for Video Inpainting,” ICCV 2023. https://openaccess.thecvf.com/content/ICCV2023/html/Zhou_ProPainter_Improving_Propagation_and_Transformer_for_Video_Inpainting_ICCV_2023_paper.html
2. Zhang et al., “AVID: Any-Length Video Inpainting with Diffusion Model,” CVPR 2024. https://openaccess.thecvf.com/content/CVPR2024/html/Zhang_AVID_Any-Length_Video_Inpainting_with_Diffusion_Model_CVPR_2024_paper.html
3. Geyer et al., “TokenFlow: Consistent Diffusion Features for Consistent Video Editing,” ICLR 2024. https://openreview.net/forum?id=lKK50q2MtV and https://arxiv.org/abs/2307.10373
4. Gu et al., “VideoSwap: Customized Video Subject Swapping with Interactive Semantic Point Correspondence,” CVPR 2024. https://openaccess.thecvf.com/content/CVPR2024/html/Gu_VideoSwap_Customized_Video_Subject_Swapping_with_Interactive_Semantic_Point_Correspondence_CVPR_2024_paper.html
5. Yang et al., “MatAnyone: Stable Video Matting with Consistent Memory Propagation,” CVPR 2025. https://openaccess.thecvf.com/content/CVPR2025/html/Yang_MatAnyone_Stable_Video_Matting_with_Consistent_Memory_Propagation_CVPR_2025_paper.html
6. Lee et al., “Generative Omnimatte: Learning to Decompose Video into Layers,” CVPR 2025. https://openaccess.thecvf.com/content/CVPR2025/html/Lee_Generative_Omnimatte_Learning_to_Decompose_Video_into_Layers_CVPR_2025_paper.html
7. Ravi et al., “SAM 2: Segment Anything in Images and Videos,” Meta AI, 2024. https://arxiv.org/abs/2408.00714
8. Li et al., “DiffuEraser: A Diffusion Model for Video Inpainting,” Alibaba, 2025 technical report. https://arxiv.org/abs/2501.10018
9. Bian et al., “VideoPainter: Any-length Video Inpainting and Editing with Plug-and-Play Context Control,” 2025 preprint. https://arxiv.org/abs/2503.05639
10. Motamed et al., “VOID: Video Object and Interaction Deletion,” Netflix/INSAIT, 2026; official implementation. https://arxiv.org/abs/2604.02296 and https://github.com/Netflix/void-model
11. Hugging Face, “Diffusers Inpainting” documentation. https://huggingface.co/docs/diffusers/main/en/using-diffusers/inpaint
12. PyTorch, “Reproducibility” documentation. https://docs.pytorch.org/docs/stable/notes/randomness.html
13. W3C, “Compositing and Blending Level 1,” Candidate Recommendation Draft, March 21, 2024. https://www.w3.org/TR/compositing-1/
14. FFmpeg Project, `ffmpeg` documentation. https://ffmpeg.org/ffmpeg.html
15. FFmpeg Project, filters documentation. https://ffmpeg.org/ffmpeg-filters.html
16. FFmpeg Project, `ffprobe` documentation. https://ffmpeg.org/ffprobe.html
17. IETF, RFC 9043, “FFV1 Video Coding Format Versions 0, 1, and 3,” August 2021. https://www.rfc-editor.org/rfc/rfc9043.html
18. Academy Software Foundation, “Technical Introduction to OpenEXR” and “Scene-Linear Image Representation.” https://openexr.com/en/latest/TechnicalIntroduction.html and https://openexr.com/en/latest/SceneLinear.html
19. Apple, “Apple ProRes White Paper,” April 2022. https://www.apple.com/final-cut-pro/docs/Apple_ProRes_White_Paper.pdf
20. Adobe, “Content-Aware Fill in After Effects.” https://helpx.adobe.com/after-effects/desktop/remove-objects-from-your-videos/content-aware-fill.html
21. Adobe, “Roto Brush and Refine Matte in After Effects.” https://helpx.adobe.com/after-effects/desktop/roto-brush-and-refine-matte/roto-brush/roto-brush-refine-matte.html
22. Blackmagic Design, “DaVinci Resolve Color,” including Object Removal and Patch Replacer. https://www.blackmagicdesign.com/products/davinciresolve/color
23. Blackmagic Design, “DaVinci Resolve Fusion.” https://www.blackmagicdesign.com/products/davinciresolve/fusion
24. Foundry, Nuke Inpaint and CopyCat documentation. https://learn.foundry.com/nuke/current/content/reference_guide/filter_nodes/inpaint.html and https://learn.foundry.com/nuke/current/content/reference_guide/air_nodes/copycat.html
25. Jiang et al., “VACE: All-in-One Video Creation and Editing,” ICCV 2025; official implementation. https://openaccess.thecvf.com/content/ICCV2025/html/Jiang_VACE_All-in-One_Video_Creation_and_Editing_ICCV_2025_paper.html and https://github.com/ali-vilab/VACE
26. Runway, video model and API documentation. https://docs.dev.runwayml.com/guides/models/ and https://docs.dev.runwayml.com/api
27. FFmpeg Project, formats documentation, including the `framehash` muxer. https://ffmpeg.org/ffmpeg-formats.html#framehash-1
28. W3C, “Portable Network Graphics (PNG) Specification, Third Edition,” Recommendation, June 24, 2025. https://www.w3.org/TR/2025/REC-png-3-20250624/
29. Alliance for Open Media, “AV1 Bitstream and Decoding Process Specification.” https://aomediacodec.github.io/av1-spec/
30. ITU-T, Recommendation H.264, “Advanced video coding for generic audiovisual services.” https://www.itu.int/rec/T-REC-H.264/
31. ITU-T, Recommendation H.265, “High efficiency video coding.” https://www.itu.int/rec/T-REC-H.265/en
