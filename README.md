# Godot GPU BVH Ray Tracing Compositor

Real-time **3D GPU BVH Ray Tracing** implemented as a pure **Godot 4 (Forward+ / C#)** `CompositorEffect` compute shader — **no custom engine fork or hardware RT extensions required**.

Drop `addons/gpu_bvh_raytracing/` into any Godot 4 Forward+ C# project, attach `RayTracedCompositorEffect` to your `WorldEnvironment → Compositor`, and get live ray tracing in **both the Godot Editor 3D viewport and runtime gameplay** with zero autoload setup.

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
- **Multi-Bounce Shadow-Checked RTGI (`1–4` Bounces)**:
  - True direct-visibility shadow check at every bounce point — sealed dark rooms stay pitch-black with zero exterior light bleed, while sunlit walls, flashlights, and emissives bounce colored indirect light.
- **Multi-Bounce Glossy & Mirror Reflections (`1–4` Bounces)**:
  - True off-screen 3D reflections on mirrors, chrome, glass, and semi-glossy surfaces, with roughness-aware sharpness preservation.
- **Packed Warp-Coherent Checkerboard & Interlacing**:
  - `Full`, `Checkerboard2x` (~2× faster), `InterlacedHorizontal` (~2× faster), `InterlacedVertical` (~2× faster), and `Quarter2x2` (~4× faster) — dispatches only active GPU threads with 100% warp utilization and optional full-rate pixel-perfect shadows.
- **Fast SVGF-Lite Temporal + Edge-Aware À-Trous Denoiser**:
  - World-space temporal reprojection with depth/normal disocclusion rejection, 3×3 neighborhood variance clamping, and configurable multi-pass À-Trous bilateral spatial filtering.
- **Full Categorized Inspector UI + Tooltips**:
  - Presets (`LowPerformance`, `MediumBalanced`, `HighCrisp`, `UltraCinematic`), categorized `[ExportGroup]` panels, hover tooltips on every setting, and 7 live debug views.

---

## Quick Start (Drop Into Any Godot 4 C# Project)

1. Copy `addons/gpu_bvh_raytracing/` into your project's `addons/` folder.
2. Build your C# solution in Godot (**Build** / `Alt+B`).
3. On your `WorldEnvironment` node, assign `res://addons/gpu_bvh_raytracing/default_rt_compositor.tres` to **Compositor** (or create a new `Compositor` and add a `RayTracedCompositorEffect` to **Compositor Effects**).
4. Mark any custom moving `MeshInstance3D` nodes (not already under a `RigidBody3D`/`AnimatableBody3D`/`CharacterBody3D`) with the `"rt_dynamic"` group so the TLAS updates their transforms live.

---

## Demo Controls (`demo/demo.tscn`)

| Key | Action |
|---|---|
| `RMB + WASD / Q / E` | Free-fly camera (`Shift` for boost) |
| `F7` | Toggle Ray Tracing ON / OFF |
| `F8` | Cycle Debug View (`Final` → `SplitCompare` → `RayTracedShadow` → `Rtao` → `RtGiAndReflections` → `TemporalHistoryWeight` → `WorldNormals`) |
| `1` – `5` | Switch Trace Pattern (`Full`, `Checkerboard2x`, `InterlacedH`, `InterlacedV`, `Quarter2x2`) |
| `P` | Toggle Pixel-Perfect vs Soft Penumbra Shadows |
| `G` / `R` | Cycle GI Bounces (`1–4`) / Reflection Bounces (`1–4`) |
| `F` | Toggle Camera Flashlight |

---

## Requirements

- **Godot 4.4–4.8+ (.NET / C#)** with **Forward+** renderer (Vulkan / D3D12 / Metal `RenderingDevice`).

## License

MIT — see [LICENSE](LICENSE).
