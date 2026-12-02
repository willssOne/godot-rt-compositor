# Godot GPU BVH Ray Tracing Compositor

Real-time **3D GPU BVH Ray Tracing** implemented as a pure **Godot 4 (Forward+ / C#)** `CompositorEffect` compute shader — **no custom engine fork or hardware RT extensions required**.

Drop `addons/gpu_bvh_raytracing/` into any Godot 4 Forward+ C# project, attach `RayTracedEffects` to your `WorldEnvironment → Compositor`, and get live ray tracing in **both the Godot Editor 3D viewport and runtime gameplay** with zero autoload setup.

![Final Ray-Traced Scene](docs/demo_final.png)

### Live Split-Screen Comparison (Left: RT ON | Right: RT OFF)

![Split-Screen Comparison](docs/demo_split.png)

### Isolated Multi-Bounce RTGI + Ray-Traced Reflections

![Isolated RTGI and Reflections](docs/demo_gi_refl.png)

---

## Features

- **2-Level 8-Bin SAH GPU BVH (`RayTraceScene.cs`)**:
  - Builds cached BLAS trees per unique `Mesh` & root `CsgShape3D` and a dynamic TLAS for moving objects (`RigidBody3D`, `AnimatableBody3D`, `CharacterBody3D`, or any node in group `"rt_dynamic"`).
  - Ordered near-child-first BVH traversal with stack-distance pruning on the GPU.
  - Auto-detects Godot's `use_physical_light_units` setting (works out of the box with both physical lux/lumens and standard `light_energy` projects).
- **Pixel-Perfect or Soft Area-Light Ray-Traced Shadows**:
  - `PixelPerfectShadows` mode traces razor-sharp 1-pixel exact sun and local/flashlight shadows with slope-scaled bias and zero blur/smear.
  - Disable `PixelPerfectShadows` for stratified soft area-light penumbras.
- **3D Ray-Traced Ambient Occlusion (RTAO)**:
  - Stratified cosine-weighted hemisphere tracing for accurate room corners and micro-contact shadows.
- **GPU `Texture2DArray` Material Atlas + Full-RGB Colored Lights**:
  - Samples real per-triangle UV-mapped material textures (plus procedural tiled shaders) directly inside the 3D BVH — even for 100% off-screen objects behind the camera — with zero screen-space edge cutoff artifacts.
  - Evaluates full-RGB colored sun & local lights and automatically tracks the live 3D camera position in both the Editor viewport and gameplay.
- **Scalable Internal Resolution (`ResolutionScale` `0.1` – `1.0`)**:
  - Render the entire ray-tracing + denoiser pipeline from `1.0` (native) down to `0.1` (1/10th res / 100× fewer rays), reconstructed cleanly onto native resolution with a depth+normal-aware 4-tap Joint Bilateral Upsampler.
- **Multi-Bounce Photoreal RTGI (`1–4` Bounces + Occluded Sky Bounce)**:
  - Room-scale `GiMaxDistance` indirect bounce with true direct-visibility shadow checks at every bounce point — sealed dark rooms stay pitch-black with zero exterior light bleed, while sunlit walls, colored lamps, emissives, and open sky bounce photoreal indirect illumination.
- **Optimized Multi-Bounce Full-Material Reflections (`1–4` Bounces)**:
  - Pure 3D off-screen textured reflections on mirrors, chrome, glass, and semi-glossy surfaces; skips redundant secondary bounces on matte hits and keeps roughness-aware sharpness preservation.
- **Packed Warp-Coherent Checkerboard & Interlacing**:
  - `Full`, `Checkerboard2x` (~2× faster), `InterlacedHorizontal` (~2× faster), `InterlacedVertical` (~2× faster), and `Quarter2x2` (~4× faster) — dispatches only active GPU threads with 100% warp utilization and optional full-rate pixel-perfect shadows.
- **Fast 13-Tap SVGF Variance-Guided Denoiser + Firefly Suppression**:
  - World-space temporal reprojection with history-length tracking, pre-temporal firefly/outlier clamping, disocclusion blur boost, tangent-plane depth stopping, and a 13-tap B3-Spline diamond variance-guided À-Trous filter.
- **Full Categorized Inspector UI + XML Tooltips**:
  - Presets (`LowPerformance`, `MediumBalanced`, `HighCrisp`, `Photoreal`, `UltraCinematic`), categorized `[ExportGroup]` panels, `<GenerateDocumentationFile>` XML Inspector tooltips on every setting, fog/volumetric-fog transmittance blending, and 7 live debug views.

---

## Quick Start (Drop Into Any Godot 4 C# Project)

1. Copy `addons/gpu_bvh_raytracing/` into your project's `addons/` folder.
2. Build your C# solution in Godot (**Build** / `Alt+B`).
3. On your `WorldEnvironment` node, assign `res://addons/gpu_bvh_raytracing/default_rt_compositor.tres` to **Compositor** (or create a new `Compositor` and add a `RayTracedEffects` to **Compositor Effects**).
4. Mark any custom moving `MeshInstance3D` nodes (not already under a `RigidBody3D`/`AnimatableBody3D`/`CharacterBody3D`) with the `"rt_dynamic"` group so the TLAS updates their transforms live.

---

## Demo Controls (`demo/demo.tscn`)

| Key | Action |
|---|---|
| `RMB + WASD / Q / E` | Free-fly camera (`Shift` for boost) |
| `F7` | Toggle Ray Tracing ON / OFF |
| `F8` | Cycle Debug View (`Final` → `SplitCompare` → `RayTracedShadow` → `Rtao` → `RtGiAndReflections` → `TemporalHistoryWeight` → `WorldNormals`) |
| `1` – `5` | Switch Trace Pattern (`Full`, `Checkerboard2x`, `InterlacedH`, `InterlacedV`, `Quarter2x2`) |
| `[` / `]` | Decrease / Increase `ResolutionScale` (`0.1` – `1.0`) |
| `P` | Toggle Pixel-Perfect vs Soft Penumbra Shadows |
| `G` / `R` | Cycle GI Bounces (`1–4`) / Reflection Bounces (`1–4`) |
| `F` | Toggle Camera Flashlight |

---

## Requirements

- **Godot 4.4–4.8+ (.NET / C#)** with **Forward+** renderer (Vulkan / D3D12 / Metal `RenderingDevice`).

## License

MIT — see [LICENSE](LICENSE).
