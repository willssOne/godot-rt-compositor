using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Godot;

namespace GpuBvhRayTracing;

/// <summary>
/// Real-time 3D GPU BVH Ray Tracing pipeline implemented as a pure Godot 4.8 Forward+
/// <see cref="CompositorEffect"/> compute shader (no custom engine fork required).
/// Features scalable internal resolution (<see cref="ResolutionScale"/> 0.1..1.0 with edge-aware
/// joint bilateral upsampling), pixel-perfect or soft area-light Ray-Traced Shadows, 3D RTAO,
/// multi-bounce Photoreal RTGI (colored lights, occluded sky bounce, zero light bleeding),
/// artifact-free Full-Material Glossy Reflections (GPU Texture2DArray Material Atlas + procedural graybox),
/// Checkerboard / Interlaced / Quarter-rate tracing, and a fast 13-tap SVGF Variance-Guided À-Trous Denoiser.
/// Runs live in both the Godot Editor 3D viewport and runtime gameplay.
/// </summary>
[Tool]
[GlobalClass]
public partial class RayTracedEffects : CompositorEffect
{
	public enum QualityPreset
	{
		Custom,
		LowPerformance,
		MediumBalanced,
		HighCrisp,
		Photoreal,
		UltraCinematic,
	}

	public enum TracePatternMode
	{
		Full,
		Checkerboard2x,
		InterlacedHorizontal,
		InterlacedVertical,
		Quarter2x2,
	}

	public enum DenoiserModeEnum
	{
		Off,
		Fast3x3,
		Svgf5x5,
		Svgf5x5Ultra,
	}

	public enum DebugMode
	{
		Final,
		SplitCompare,
		RayTracedShadow,
		Rtao,
		RtGiAndReflections,
		TemporalHistoryWeight,
		WorldNormals,
	}

	QualityPreset _preset = QualityPreset.Custom;

	// =========================================================================
	// Quality & Performance Optimization
	// =========================================================================

	/// <summary>Quickly configures resolution scale, sample counts, bounces, checkerboard/interlacing, photoreal GI, and SVGF denoiser passes. Select Custom (default) to keep manual edits untouched.</summary>
	[ExportGroup("Quality & Performance")]
	[Export]
	public QualityPreset Preset
	{
		get => _preset;
		set
		{
			if (_preset == value) return;
			_preset = value;
			if (value != QualityPreset.Custom)
			{
				ApplyPreset(value);
				NotifyPropertyListChanged();
			}
		}
	}

	/// <summary>Internal ray-tracing render resolution scale (1.0 = full native resolution, 0.5 = half res / 4x fewer rays, 0.25 = quarter res / 16x fewer rays, 0.1 = 1/10th res / 100x fewer rays). Uses depth+normal edge-aware joint bilateral upsampling to keep silhouettes crisp.</summary>
	[Export(PropertyHint.Range, "0.1,1.0,0.05")] public float ResolutionScale = 1.0f;

	/// <summary>Pixel tracing pattern for massive GPU speedups. Checkerboard2x and Interlaced trace 50% of pixels per frame (~2x faster); Quarter2x2 traces 25% (~4x faster). Skipped pixels are seamlessly reconstructed via SVGF temporal reprojection + edge-aware fill.</summary>
	[Export] public TracePatternMode TracePattern = TracePatternMode.Checkerboard2x;

	/// <summary>When using Checkerboard, Interlaced, or Quarter2x2 patterns, keep pixel-perfect direct shadows traced at 100% of RT resolution (only 1 cheap ray) while optimizing expensive RTAO/RTGI/Reflections. Disable for maximum FPS.</summary>
	[Export] public bool KeepShadowsFullRate = true;

	/// <summary>Automatically fade ray-traced shadows, RTAO, RTGI, and reflections into Godot's normal fog and volumetric fog so distant shadows never punch through fog.</summary>
	[Export] public bool BlendWithFog = true;

	/// <summary>Maximum distance (meters) that sun shadow and reflection rays travel through the BVH before missing into sky.</summary>
	[Export(PropertyHint.Range, "10,150,1")] public float MaxTraceDistance = 55.0f;

	/// <summary>Base world-space offset (meters) along the surface normal for RTAO/RTGI/reflection rays to prevent self-intersection.</summary>
	[Export(PropertyHint.Range, "0.001,0.05,0.001")] public float NormalBias = 0.008f;

	/// <summary>Tighter normal offset (meters) specifically for direct shadow rays so pixel-perfect shadows touch objects with zero gap.</summary>
	[Export(PropertyHint.Range, "0.001,0.05,0.001")] public float ShadowBias = 0.006f;

	/// <summary>Minimum ray hit distance (meters) for direct shadows. Prevents self-shadow clipping on grazing or vertex-snapped triangles while preserving tight contacts.</summary>
	[Export(PropertyHint.Range, "0.002,0.08,0.002")] public float ShadowMinRayDistance = 0.022f;

	/// <summary>Additional bias scaled by camera depth to eliminate acne and clipping on distant surfaces without detaching close contact shadows.</summary>
	[Export(PropertyHint.Range, "0.0,0.015,0.0005")] public float DistanceBiasScale = 0.0022f;

	// =========================================================================
	// Ray-Traced Direct Shadows
	// =========================================================================

	/// <summary>Enable true 3D BVH ray-traced shadows from the directional sun and active local lights.</summary>
	[ExportGroup("Ray-Traced Shadows")]
	[Export] public bool EnableShadows = true;

	/// <summary>Trace razor-sharp, 1-pixel exact hard ray-traced shadows directly from the BVH with zero spatial blur or temporal smear. Disable for denoised soft area-light penumbras.</summary>
	[Export] public bool PixelPerfectShadows = true;

	/// <summary>Overall blend strength of ray-traced direct shadows onto lit surfaces.</summary>
	[Export(PropertyHint.Range, "0,1,0.02")] public float ShadowStrength = 0.88f;

	/// <summary>Maximum darkening depth inside fully occluded ray-traced shadows (higher = deeper photoreal contrast, lower = brighter ambient fill).</summary>
	[Export(PropertyHint.Range, "0,1,0.02")] public float ShadowDarkness = 0.82f;

	/// <summary>Angular radius of the sun disk in degrees (used when PixelPerfectShadows is OFF). Larger values create softer penumbras away from contact points.</summary>
	[Export(PropertyHint.Range, "0.0,8.0,0.1")] public float SunSoftness = 1.6f;

	/// <summary>Number of stratified area-light shadow rays traced toward the sun per pixel per frame (used when PixelPerfectShadows is OFF; PixelPerfectShadows uses 1 exact pinpoint ray).</summary>
	[Export(PropertyHint.Range, "1,8,1")] public int SunSamples = 3;

	/// <summary>Trace dynamic 3D shadows for nearby SpotLight3D and OmniLight3D sources (flashlight, lantern, wall lamps, ceiling fixtures).</summary>
	[Export] public bool EnableLocalLightShadows = true;

	/// <summary>Number of stratified soft shadow rays traced per active local light (flashlight/lamp) per pixel (used when PixelPerfectShadows is OFF).</summary>
	[Export(PropertyHint.Range, "1,4,1")] public int LocalLightSamples = 2;

	/// <summary>Physical light emitter radius in meters for local lights (controls flashlight and lamp shadow softness when PixelPerfectShadows is OFF).</summary>
	[Export(PropertyHint.Range, "0.005,0.25,0.005")] public float LocalLightSoftness = 0.045f;

	/// <summary>Maximum number of nearest/held local lights evaluated by the ray tracer each frame.</summary>
	[Export(PropertyHint.Range, "1,8,1")] public int MaxLocalLights = 6;

	/// <summary>Minimum pixel luminance before ray-traced direct shadow darkening applies, protecting already-dark ambient areas from double darkening.</summary>
	[Export(PropertyHint.Range, "0.001,0.2,0.002")] public float ShadowLitMaskThreshold = 0.012f;

	// =========================================================================
	// Ray-Traced Ambient Occlusion (RTAO)
	// =========================================================================

	/// <summary>Enable true 3D BVH cosine-weighted hemisphere ambient occlusion for realistic crevices and contact shadows.</summary>
	[ExportGroup("Ray-Traced Ambient Occlusion (RTAO)")]
	[Export] public bool EnableRtao = true;

	/// <summary>Darkening intensity of 3D ray-traced ambient occlusion in corners, under furniture, and around small props.</summary>
	[Export(PropertyHint.Range, "0,1.5,0.02")] public float AoStrength = 0.85f;

	/// <summary>World-space sampling radius (meters) of RTAO crevice rays. Smaller = tight micro-contacts; larger = broad room-corner shading.</summary>
	[Export(PropertyHint.Range, "0.1,4.0,0.05")] public float AoRadius = 1.35f;

	/// <summary>Number of stratified hemisphere rays traced per pixel per frame for RTAO and RTGI (multiplied ~10x by SVGF Temporal Accumulation).</summary>
	[Export(PropertyHint.Range, "1,12,1")] public int AoSamples = 3;

	/// <summary>Distance falloff exponent for RTAO hits. Higher values concentrate darkening tightly in contact crevices; lower values spread it softly.</summary>
	[Export(PropertyHint.Range, "0.5,3.0,0.05")] public float AoFalloffPower = 1.35f;

	/// <summary>Camera distance (meters) beyond which RTAO &amp; RTGI rays stop tracing to save GPU time.</summary>
	[Export(PropertyHint.Range, "10,120,1")] public float AoMaxDistance = 48.0f;

	// =========================================================================
	// Multi-Bounce Photoreal Global Illumination (RTGI)
	// =========================================================================

	/// <summary>Enable photoreal shadow-checked ray-traced diffuse color bleeding from sunlit walls, colored lamps, emissives, and occluded sky bounce (zero light bleeding into sealed dark rooms).</summary>
	[ExportGroup("Global Illumination (RTGI)")]
	[Export] public bool EnableRtgi = true;

	/// <summary>Number of diffuse light bounces traced per GI ray (1 = single-bounce color bleed, 2-4 = rich photoreal multi-bounce indirect lighting around corners).</summary>
	[Export(PropertyHint.Range, "1,4,1")] public int GiBounces = 2;

	/// <summary>How many of the per-pixel GI rays (AoSamples) continue past the first bounce. The rest stop after one bounce, and the ones that continue are weighted up, so the averaged lighting stays the same; fewer paths = much faster with slightly more frame-to-frame noise in the 2nd+ bounce. Set equal to AoSamples for every ray to bounce fully.</summary>
	[Export(PropertyHint.Range, "1,12,1")] public int GiFullBouncePaths = 1;

	/// <summary>Energy retention multiplier for each additional GI bounce (2nd, 3rd, 4th bounce). Higher values carry warm bounce light deeper into shadowed rooms.</summary>
	[Export(PropertyHint.Range, "0.2,1.0,0.05")] public float GiBounceDecay = 0.78f;

	/// <summary>Overall intensity of photoreal ray-traced indirect diffuse color bounce (1.0-1.6 = vivid natural bounce light).</summary>
	[Export(PropertyHint.Range, "0,3.5,0.05")] public float GiStrength = 1.35f;

	/// <summary>Maximum world distance (meters) RTGI rays travel to gather indirect bounce light from sunlit walls, floors, and lamps across entire rooms.</summary>
	[Export(PropertyHint.Range, "1.5,32.0,0.5")] public float GiMaxDistance = 10.0f;

	/// <summary>Physically-occluded sky hemisphere indirect lighting strength for rays that escape to open sky (sealed rooms receive 0% sky bounce for realistic indoor/outdoor contrast).</summary>
	[Export(PropertyHint.Range, "0.0,1.5,0.02")] public float GiSkyBounce = 0.30f;

	/// <summary>Color saturation multiplier for bounced indirect light (1.0 = physically neutral, 1.2-1.4 = rich photoreal color bleeding).</summary>
	[Export(PropertyHint.Range, "0,2.2,0.05")] public float GiSaturation = 1.25f;

	/// <summary>Extra indirect bounce multiplier for glowing emissive surfaces (buttons, signs, bulbs, monitors).</summary>
	[Export(PropertyHint.Range, "0,4.0,0.05")] public float GiEmissiveBoost = 1.35f;

	/// <summary>Maximum HDR radiance clamp for combined RTGI + reflections to prevent fireflies and excessive bloom.</summary>
	[Export(PropertyHint.Range, "0.2,6.0,0.1")] public float GiRadianceClamp = 2.6f;

	// =========================================================================
	// Multi-Bounce Ray-Traced Glossy Reflections (RTR)
	// =========================================================================

	/// <summary>Enable 3D BVH full-material textured reflections (GPU Texture2DArray Material Atlas + procedural graybox) on smooth and metallic surfaces.</summary>
	[ExportGroup("Ray-Traced Reflections (RTR)")]
	[Export] public bool EnableReflections = true;

	/// <summary>Number of specular reflection bounces traced per pixel (1 = direct reflections, 2-4 = reflections inside reflections on glossy/metallic corridors; automatically stops on matte hits for speed).</summary>
	[Export(PropertyHint.Range, "1,4,1")] public int ReflectionBounces = 2;

	/// <summary>Energy retention per additional reflection bounce (controls how bright secondary reflections appear).</summary>
	[Export(PropertyHint.Range, "0.1,0.95,0.05")] public float ReflectionBounceDecay = 0.68f;

	/// <summary>Overall visibility/intensity of ray-traced glossy reflections (independent of GI Strength).</summary>
	[Export(PropertyHint.Range, "0,2.5,0.05")] public float ReflectionStrength = 0.90f;

	/// <summary>Roughness cutoff above which reflection rays are skipped (0.0 = mirrors only, 1.0 = all surfaces). Keep around 0.45-0.60 so matte walls stay matte while metals/glass reflect cleanly.</summary>
	[Export(PropertyHint.Range, "0.05,1.0,0.02")] public float ReflectionRoughnessCutoff = 0.55f;

	/// <summary>Maximum travel distance (meters) of reflection rays before sampling the environment sky gradient.</summary>
	[Export(PropertyHint.Range, "4,80,1")] public float ReflectionMaxDistance = 24.0f;

	/// <summary>Glossy cone scatter factor scaled by roughness² so rougher metals show softer blurred reflections while smooth mirrors stay razor-sharp.</summary>
	[Export(PropertyHint.Range, "0.0,0.6,0.02")] public float ReflectionRoughnessBlur = 0.20f;

	/// <summary>Schlick Fresnel exponent controlling how strongly reflections brighten at grazing viewing angles.</summary>
	[Export(PropertyHint.Range, "1.0,8.0,0.2")] public float ReflectionFresnelPower = 4.0f;

	/// <summary>Trace a fast shadow ray on primary reflection hits so reflected surfaces show sun/lamp shadow contrast (secondary bounces skip shadows automatically for 3x faster performance).</summary>
	[Export] public bool ReflectionShadowCheck = true;

	/// <summary>Optional hybrid screen-space radiance lookup for reflections &amp; GI. Keep OFF (default) for 100% pure 3D BVH Material Atlas reflections with ZERO screen-edge cutoff artifacts, ZERO editor wireframe reflections, and faster GPU speed.</summary>
	[Export] public bool UseScreenSpaceRadiance = false;

	// =========================================================================
	// Temporal & Spatial SVGF Variance-Guided Denoiser
	// =========================================================================

	/// <summary>Spatial denoiser filter quality. Svgf5x5 uses a fast 13-tap variance-guided B3-Spline diamond À-Trous kernel with tangent-plane depth stopping for buttery-smooth, edge-crisp results.</summary>
	[ExportGroup("Denoiser (SVGF)")]
	[Export] public DenoiserModeEnum DenoiserMode = DenoiserModeEnum.Svgf5x5;

	/// <summary>Reproject and accumulate samples across frames using world-space motion. Essential for Checkerboard/Interlaced modes and eliminates Monte Carlo noise (~10x effective samples) at tiny GPU cost.</summary>
	[Export] public bool EnableTemporal = true;

	/// <summary>Temporal history accumulation weight (0.88-0.93 = ultra-smooth converged lighting; lower = snappier response on fast-moving flashlights/doors).</summary>
	[Export(PropertyHint.Range, "0.0,0.96,0.01")] public float TemporalBlend = 0.90f;

	/// <summary>3x3 neighborhood variance clamping factor (SVGF/TAA-style). Lower values kill ghosting/trails faster; higher values allow smoother temporal convergence.</summary>
	[Export(PropertyHint.Range, "0.5,4.0,0.05")] public float TemporalVarianceClamp = 1.65f;

	/// <summary>Relative linear depth difference threshold for disocclusion rejection when moving past foreground edges.</summary>
	[Export(PropertyHint.Range, "0.005,0.15,0.005")] public float TemporalDepthReject = 0.035f;

	/// <summary>Minimum dot product between current and previous world normals required to accept reprojected history.</summary>
	[Export(PropertyHint.Range, "0.5,0.99,0.01")] public float TemporalNormalReject = 0.90f;

	/// <summary>Pre-temporal 3x3 firefly/outlier suppressor that clamps bright single-sample GI and reflection sparkles before they enter temporal history.</summary>
	[Export] public bool EnableFireflyFilter = true;

	/// <summary>Firefly rejection threshold in neighborhood standard deviations (lower = more aggressive sparkle removal, higher = preserves tiny sharp highlights).</summary>
	[Export(PropertyHint.Range, "0.8,6.0,0.1")] public float FireflyClamp = 2.2f;

	/// <summary>Number of variance-guided À-Trous spatial filter passes (steps 1, 2, 4, 8, 16). 3 passes cleanly removes remaining GI blotches at minimal GPU cost.</summary>
	[Export(PropertyHint.Range, "0,5,1")] public int DenoisePasses = 3;

	/// <summary>Variance-guided luminance edge-stopping strength (higher = smoother flat surfaces &amp; GI gradients, lower = stricter color-edge preservation).</summary>
	[Export(PropertyHint.Range, "0.5,12.0,0.1")] public float DenoiseLumaSensitivity = 4.2f;

	/// <summary>Tangent-plane depth edge-stopping sensitivity. Higher values prevent shadows/AO/GI from bleeding across foreground/background edges without breaking grazing floors.</summary>
	[Export(PropertyHint.Range, "0.5,12.0,0.1")] public float DenoiseDepthSensitivity = 3.2f;

	/// <summary>Normal edge-stopping sharpness exponent. Higher values keep 90° room corners and trim edges razor-sharp.</summary>
	[Export(PropertyHint.Range, "2.0,64.0,1.0")] public float DenoiseNormalPower = 24.0f;

	/// <summary>Extra spatial smoothing boost automatically applied to newly disoccluded pixels (low temporal history length) so turning the camera never reveals raw grain.</summary>
	[Export(PropertyHint.Range, "1.0,3.0,0.05")] public float DisocclusionBlurBoost = 1.75f;

	/// <summary>Protects crisp low-roughness mirror reflections from spatial over-blurring while still smoothing noisy rough reflections and diffuse RTGI (higher = sharper mirrors).</summary>
	[Export(PropertyHint.Range, "0.0,3.0,0.05")] public float ReflectionDenoiseTightness = 1.25f;

	/// <summary>Multiplier on the À-Trous spatial filter stride (1.0 = standard 1,2,4,8; >1.0 = wider smoothing radius for low-sample GI).</summary>
	[Export(PropertyHint.Range, "0.5,2.0,0.05")] public float DenoiseKernelScale = 1.0f;

	// =========================================================================
	// Debug & Visualization
	// =========================================================================

	/// <summary>Visualize individual ray-tracing buffers or live Split Compare (Left = RT ON, Right = RT OFF). Also cyclable in-game with F8.</summary>
	[ExportGroup("Debug & Visualization")]
	[Export] public DebugMode Debug = DebugMode.Final;

	/// <summary>Horizontal divider position (0..1) when Debug is set to SplitCompare.</summary>
	[Export(PropertyHint.Range, "0.05,0.95,0.01")] public float SplitPosition = 0.5f;

	/// <summary>Divider line color used in SplitCompare mode.</summary>
	[Export] public Color SplitDividerColor = new(1.0f, 0.72f, 0.22f);

	/// <summary>Print the GPU time of each ray-tracing pass (trace, temporal, denoise, upsample) to the Output panel every 2 seconds, for the largest viewport.</summary>
	[Export] public bool ProfileGpu = false;

	/// <summary>Optional runtime debug override toggled via F8 in-game without mutating the .tres resource.</summary>
	public static DebugMode? RuntimeDebugOverride { get; set; }

	/// <summary>Global runtime master switch (toggleable via hotkey without modifying the .tres resource).</summary>
	public static bool GlobalEnabled { get; set; } = true;

	/// <summary>True when the RT compute pipeline executed on the most recent rendered frame.</summary>
	public static bool LastFrameActive { get; private set; }

	void ApplyPreset(QualityPreset preset)
	{
		switch (preset)
		{
			case QualityPreset.LowPerformance:
				ResolutionScale = 0.5f;
				TracePattern = TracePatternMode.Quarter2x2; KeepShadowsFullRate = true;
				SunSamples = 1; LocalLightSamples = 1; MaxLocalLights = 3;
				AoSamples = 2; AoMaxDistance = 30f; GiBounces = 1; GiMaxDistance = 6f; GiStrength = 1.0f;
				EnableReflections = false; ReflectionBounces = 1;
				DenoiserMode = DenoiserModeEnum.Fast3x3; EnableTemporal = true; TemporalBlend = 0.90f; DenoisePasses = 2;
				break;
			case QualityPreset.MediumBalanced:
				ResolutionScale = 0.75f;
				TracePattern = TracePatternMode.Checkerboard2x; KeepShadowsFullRate = true;
				SunSamples = 2; LocalLightSamples = 1; MaxLocalLights = 4;
				AoSamples = 2; AoMaxDistance = 40f; GiBounces = 1; GiMaxDistance = 8f; GiStrength = 1.2f;
				EnableReflections = true; ReflectionBounces = 1; ReflectionShadowCheck = false; ReflectionMaxDistance = 18f;
				DenoiserMode = DenoiserModeEnum.Svgf5x5; EnableTemporal = true; TemporalBlend = 0.90f; DenoisePasses = 3;
				break;
			case QualityPreset.HighCrisp:
				ResolutionScale = 1.0f;
				TracePattern = TracePatternMode.Checkerboard2x; KeepShadowsFullRate = true;
				SunSamples = 3; LocalLightSamples = 2; MaxLocalLights = 6;
				AoSamples = 3; AoMaxDistance = 48f; GiBounces = 2; GiMaxDistance = 10.0f; GiStrength = 1.35f; GiSkyBounce = 0.30f;
				EnableReflections = true; ReflectionBounces = 2; ReflectionShadowCheck = true; ReflectionMaxDistance = 24f;
				DenoiserMode = DenoiserModeEnum.Svgf5x5; EnableTemporal = true; TemporalBlend = 0.90f; DenoisePasses = 3;
				break;
			case QualityPreset.Photoreal:
				ResolutionScale = 0.85f;
				TracePattern = TracePatternMode.Checkerboard2x; KeepShadowsFullRate = true;
				PixelPerfectShadows = false; SunSoftness = 1.6f; SunSamples = 4; LocalLightSamples = 2; MaxLocalLights = 6;
				ShadowStrength = 0.90f; ShadowDarkness = 0.85f;
				AoStrength = 0.85f; AoRadius = 1.35f; AoSamples = 4; AoMaxDistance = 55f;
				GiBounces = 3; GiBounceDecay = 0.80f; GiStrength = 1.50f; GiMaxDistance = 12.0f; GiSkyBounce = 0.34f; GiSaturation = 1.28f; GiEmissiveBoost = 1.4f;
				EnableReflections = true; ReflectionBounces = 2; ReflectionStrength = 0.95f; ReflectionShadowCheck = true; ReflectionMaxDistance = 30f;
				DenoiserMode = DenoiserModeEnum.Svgf5x5Ultra; EnableTemporal = true; TemporalBlend = 0.91f; EnableFireflyFilter = true; DenoisePasses = 4; DenoiseLumaSensitivity = 4.6f;
				break;
			case QualityPreset.UltraCinematic:
				ResolutionScale = 1.0f;
				TracePattern = TracePatternMode.Full; KeepShadowsFullRate = true;
				PixelPerfectShadows = false; SunSoftness = 1.5f; SunSamples = 5; LocalLightSamples = 3; MaxLocalLights = 8;
				AoSamples = 6; AoMaxDistance = 70f; GiBounces = 3; GiBounceDecay = 0.82f; GiStrength = 1.55f; GiMaxDistance = 14.0f; GiSkyBounce = 0.35f;
				EnableReflections = true; ReflectionBounces = 3; ReflectionShadowCheck = true; ReflectionMaxDistance = 38f;
				DenoiserMode = DenoiserModeEnum.Svgf5x5Ultra; EnableTemporal = true; TemporalBlend = 0.92f; EnableFireflyFilter = true; DenoisePasses = 4; DenoiseLumaSensitivity = 4.5f;
				break;
		}
	}

	// =========================================================================
	// PASS 1: Stratified GPU BVH Ray Trace (Shadows + RTAO + Photoreal RTGI + Pure-3D Textured RTR)
	// =========================================================================

	const string TraceShaderSrc = @"
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(rgba16f, set = 0, binding = 0) uniform restrict image2D out_rt;
layout(set = 0, binding = 1) uniform sampler2D depth_tex;
layout(set = 0, binding = 2) uniform sampler2D normal_rough_tex;

struct BvhNode {
	vec4 bmin_left; // xyz = min, w = uintBitsToFloat(left_or_first)
	vec4 bmax_cnt;  // xyz = max, w = uintBitsToFloat(count)
};

struct Tri {
	vec4 v0; // xyz = v0, w = linear base tint R
	vec4 e1; // xyz = e1, w = linear base tint G
	vec4 e2; // xyz = e2, w = linear base tint B
};

struct TriMat {
	vec4 uv01;            // normal: uv0.xy, uv1.xy | procedural graybox: grout_lin.rgb, line_width
	vec4 uv2_layer_rough; // xy = uv2, z = atlas_layer (>=0) or -tile_size (<0), w = roughness
	vec4 em_metal;        // xyz = linear emission RGB, w = metallic
};

struct Instance {
	vec4 r0;
	vec4 r1;
	vec4 r2;
	vec4 bmin_blas;
	vec4 bmax_flags;
};

struct Light {
	vec4 pos_range;   // xyz = pos, w = range
	vec4 dir_cos;     // xyz = forward dir, w = cos(outer) or -2 for omni
	vec4 col_radius;  // rgb = linear_color * lumens, w = radius (>0 casts shadows, <0 bounce/refl only)
};

layout(std430, set = 0, binding = 3) readonly buffer BlasBuf   { BvhNode blas_nodes[]; };
layout(std430, set = 0, binding = 4) readonly buffer TriBuf    { Tri triangles[]; };
layout(std430, set = 0, binding = 5) readonly buffer TlasBuf   { BvhNode tlas_nodes[]; };
layout(std430, set = 0, binding = 6) readonly buffer InstBuf   { Instance instances[]; };
layout(std430, set = 0, binding = 7) readonly buffer LightBuf  { Light lights[]; };

layout(std140, set = 0, binding = 8) uniform Params {
	mat4 inv_proj;
	mat4 cam_xf;
	mat4 proj;
	mat4 inv_cam_xf;
	vec4 sun_dir_soft;   // xyz = towards sun, w = tan(softness_rad)
	vec4 sun_col_inten;  // rgb = linear sun color, w = sun intensity lux
	vec4 sky_top_gi;     // rgb = linear sky top color, w = gi_sky_bounce
	vec4 sky_hor_dist;   // rgb = linear sky horizon color, w = gi_max_dist
	vec4 p0;             // x = rt_width, y = rt_height, z = frame, w = has_sun
	vec4 p1;             // x = sun_samples, y = ao_samples, z = ao_radius, w = light_count
	vec4 p2;             // x = refl_strength, y = tlas_count, z = max_trace_dist, w = unused
	vec4 p3;             // x = normal_bias, y = dist_bias_scale, z = local_samples, w = local_softness
	vec4 p4;             // x = ao_falloff_pow, y = ao_max_dist, z = gi_sat, w = gi_emissive_boost
	vec4 p5;             // x = refl_rough_cut, y = refl_max_dist, z = refl_blur, w = refl_fresnel
	vec4 p6;             // x = flags_mask, y = gi_clamp, z = shadow_bias, w = trace_pattern
	vec4 p7;             // x = gi_bounces, y = gi_bounce_decay, z = refl_bounces, w = refl_bounce_decay
	vec4 p8;             // x = gi_strength, y = shadow_min_t, z = gi_full_bounce_paths, w = unused
} u;

layout(rgba16f, set = 0, binding = 9) uniform restrict writeonly image2D out_gi;
layout(set = 0, binding = 10) uniform sampler2D color_tex;
layout(std430, set = 0, binding = 11) readonly buffer TriMatBuf { TriMat tri_mats[]; };
layout(set = 0, binding = 12) uniform sampler2DArray mat_atlas;

float decode_godot_roughness(float w) {
	if (w > 0.5) w = 1.0 - w;
	return clamp(w / (127.0 / 255.0), 0.02, 1.0);
}

float ign(vec2 p, float frame) {
	p += 5.588238 * fract(frame * 0.61803399);
	return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

vec2 stratified_r2(vec2 px, int idx, int total, float frame, float seed) {
	float n = float(idx) + fract(frame * 0.61803399 + seed);
	float u1 = fract((float(idx) + ign(px + vec2(seed * 17.3, seed * 31.7), frame)) / float(max(total, 1)));
	float u2 = fract(ign(px.yx + vec2(seed * 43.1, 13.7), frame + 11.0) + n * 0.7548776662);
	return vec2(u1, u2);
}

void build_basis(vec3 n, out vec3 t, out vec3 b) {
	vec3 up = abs(n.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
	t = normalize(cross(up, n));
	b = cross(n, t);
}

// Fast branchless inverse direction for slab AABB tests
vec3 safe_inv_dir(vec3 rd) {
	return clamp(1.0 / rd, vec3(-1e6), vec3(1e6));
}

float hit_aabb_t(vec3 ro, vec3 inv_d, vec3 bmin, vec3 bmax, float t_min, float t_max) {
	vec3 t0 = (bmin - ro) * inv_d;
	vec3 t1 = (bmax - ro) * inv_d;
	vec3 lo = min(t0, t1);
	vec3 hi = max(t0, t1);
	float tn = max(max(lo.x, lo.y), max(lo.z, t_min));
	float tf = min(min(hi.x, hi.y), min(hi.z, t_max));
	return tf >= tn ? tn : 1e30;
}

bool hit_tri_bary(vec3 ro, vec3 rd, Tri tr, float t_min, float t_max, out float out_t, out vec2 out_bary) {
	vec3 pvec = cross(rd, tr.e2.xyz);
	float det = dot(tr.e1.xyz, pvec);
	if (abs(det) < 1e-7) return false;
	float inv_det = 1.0 / det;
	vec3 tvec = ro - tr.v0.xyz;
	float u_coord = dot(tvec, pvec) * inv_det;
	if (u_coord < 0.0 || u_coord > 1.0) return false;
	vec3 qvec = cross(tvec, tr.e1.xyz);
	float v_coord = dot(rd, qvec) * inv_det;
	if (v_coord < 0.0 || u_coord + v_coord > 1.0) return false;
	float t = dot(tr.e2.xyz, qvec) * inv_det;
	if (t > t_min && t < t_max) {
		out_t = t;
		out_bary = vec2(u_coord, v_coord);
		return true;
	}
	return false;
}

bool trace_blas_any(uint blas_root, vec3 ro, vec3 rd, float t_min, float t_max) {
	vec3 inv_d = safe_inv_dir(rd);
	BvhNode root = blas_nodes[blas_root];
	if (hit_aabb_t(ro, inv_d, root.bmin_left.xyz, root.bmax_cnt.xyz, t_min, t_max) > 1e29)
		return false;
	uint stack[32];
	int sp = 0;
	stack[sp++] = blas_root;
	while (sp > 0) {
		BvhNode node = blas_nodes[stack[--sp]];
		uint cnt = floatBitsToUint(node.bmax_cnt.w);
		uint first = floatBitsToUint(node.bmin_left.w);
		if (cnt > 0u) {
			for (uint i = 0u; i < cnt; i++) {
				float t; vec2 b;
				if (hit_tri_bary(ro, rd, triangles[first + i], t_min, t_max, t, b))
					return true;
			}
		} else if (sp < 30) {
			BvhNode nL = blas_nodes[first];
			BvhNode nR = blas_nodes[first + 1u];
			float tL = hit_aabb_t(ro, inv_d, nL.bmin_left.xyz, nL.bmax_cnt.xyz, t_min, t_max);
			float tR = hit_aabb_t(ro, inv_d, nR.bmin_left.xyz, nR.bmax_cnt.xyz, t_min, t_max);
			bool hL = tL < 1e29;
			bool hR = tR < 1e29;
			if (hL && hR) {
				if (tL < tR) { stack[sp++] = first + 1u; stack[sp++] = first; }
				else         { stack[sp++] = first;      stack[sp++] = first + 1u; }
			} else if (hL) {
				stack[sp++] = first;
			} else if (hR) {
				stack[sp++] = first + 1u;
			}
		}
	}
	return false;
}

float trace_blas_closest(uint blas_root, vec3 ro, vec3 rd, float t_min, float t_max, inout uint hit_tri_idx, inout vec2 hit_bary, inout vec3 hit_local_n, out bool did_hit) {
	did_hit = false;
	vec3 inv_d = safe_inv_dir(rd);
	BvhNode root = blas_nodes[blas_root];
	float best = t_max;
	float rt = hit_aabb_t(ro, inv_d, root.bmin_left.xyz, root.bmax_cnt.xyz, t_min, best);
	if (rt >= best) return best;

	uint stack[32];
	float tstack[32];
	int sp = 0;
	stack[sp] = blas_root;
	tstack[sp] = rt;
	sp++;
	while (sp > 0) {
		sp--;
		if (tstack[sp] >= best) continue;
		BvhNode node = blas_nodes[stack[sp]];
		uint cnt = floatBitsToUint(node.bmax_cnt.w);
		uint first = floatBitsToUint(node.bmin_left.w);
		if (cnt > 0u) {
			for (uint i = 0u; i < cnt; i++) {
				float t; vec2 bary;
				Tri tr = triangles[first + i];
				if (hit_tri_bary(ro, rd, tr, t_min, best, t, bary)) {
					best = t;
					hit_tri_idx = first + i;
					hit_bary = bary;
					hit_local_n = cross(tr.e1.xyz, tr.e2.xyz);
					did_hit = true;
				}
			}
		} else if (sp < 30) {
			BvhNode nL = blas_nodes[first];
			BvhNode nR = blas_nodes[first + 1u];
			float tL = hit_aabb_t(ro, inv_d, nL.bmin_left.xyz, nL.bmax_cnt.xyz, t_min, best);
			float tR = hit_aabb_t(ro, inv_d, nR.bmin_left.xyz, nR.bmax_cnt.xyz, t_min, best);
			bool hL = tL < best;
			bool hR = tR < best;
			if (hL && hR) {
				if (tL < tR) {
					stack[sp] = first + 1u; tstack[sp] = tR; sp++;
					stack[sp] = first;      tstack[sp] = tL; sp++;
				} else {
					stack[sp] = first;      tstack[sp] = tL; sp++;
					stack[sp] = first + 1u; tstack[sp] = tR; sp++;
				}
			} else if (hL) {
				stack[sp] = first;      tstack[sp] = tL; sp++;
			} else if (hR) {
				stack[sp] = first + 1u; tstack[sp] = tR; sp++;
			}
		}
	}
	return best;
}

bool trace_scene_any(vec3 ro, vec3 rd, float t_min, float t_max) {
	if (u.p2.y < 0.5) return false;
	vec3 inv_d = safe_inv_dir(rd);
	BvhNode root = tlas_nodes[0u];
	if (hit_aabb_t(ro, inv_d, root.bmin_left.xyz, root.bmax_cnt.xyz, t_min, t_max) > 1e29)
		return false;
	uint stack[32];
	int sp = 0;
	stack[sp++] = 0u;
	while (sp > 0) {
		BvhNode node = tlas_nodes[stack[--sp]];
		uint cnt = floatBitsToUint(node.bmax_cnt.w);
		uint first = floatBitsToUint(node.bmin_left.w);
		if (cnt > 0u) {
			Instance inst = instances[first];
			if (floatBitsToUint(inst.bmax_flags.w) != 0u) {
				vec3 lo = vec3(dot(inst.r0.xyz, ro) + inst.r0.w, dot(inst.r1.xyz, ro) + inst.r1.w, dot(inst.r2.xyz, ro) + inst.r2.w);
				vec3 ld = vec3(dot(inst.r0.xyz, rd), dot(inst.r1.xyz, rd), dot(inst.r2.xyz, rd));
				if (trace_blas_any(floatBitsToUint(inst.bmin_blas.w), lo, ld, t_min, t_max))
					return true;
			}
		} else if (sp < 30) {
			BvhNode nL = tlas_nodes[first];
			BvhNode nR = tlas_nodes[first + 1u];
			float tL = hit_aabb_t(ro, inv_d, nL.bmin_left.xyz, nL.bmax_cnt.xyz, t_min, t_max);
			float tR = hit_aabb_t(ro, inv_d, nR.bmin_left.xyz, nR.bmax_cnt.xyz, t_min, t_max);
			bool hL = tL < 1e29;
			bool hR = tR < 1e29;
			if (hL && hR) {
				if (tL < tR) { stack[sp++] = first + 1u; stack[sp++] = first; }
				else         { stack[sp++] = first;      stack[sp++] = first + 1u; }
			} else if (hL) {
				stack[sp++] = first;
			} else if (hR) {
				stack[sp++] = first + 1u;
			}
		}
	}
	return false;
}

float trace_scene_closest(vec3 ro, vec3 rd, float t_min, float t_max, out uint hit_tri_idx, out vec2 hit_bary, out vec3 hit_world_n) {
	hit_tri_idx = 0u;
	hit_bary = vec2(0.0);
	hit_world_n = vec3(0.0, 1.0, 0.0);
	if (u.p2.y < 0.5) return t_max;
	vec3 inv_d = safe_inv_dir(rd);
	BvhNode root = tlas_nodes[0u];
	float best = t_max;
	float rt = hit_aabb_t(ro, inv_d, root.bmin_left.xyz, root.bmax_cnt.xyz, t_min, best);
	if (rt >= best) return best;

	uint stack[32];
	float tstack[32];
	int sp = 0;
	stack[sp] = 0u;
	tstack[sp] = rt;
	sp++;
	while (sp > 0) {
		sp--;
		if (tstack[sp] >= best) continue;
		BvhNode node = tlas_nodes[stack[sp]];
		uint cnt = floatBitsToUint(node.bmax_cnt.w);
		uint first = floatBitsToUint(node.bmin_left.w);
		if (cnt > 0u) {
			Instance inst = instances[first];
			if (floatBitsToUint(inst.bmax_flags.w) != 0u) {
				vec3 lo = vec3(dot(inst.r0.xyz, ro) + inst.r0.w, dot(inst.r1.xyz, ro) + inst.r1.w, dot(inst.r2.xyz, ro) + inst.r2.w);
				vec3 ld = vec3(dot(inst.r0.xyz, rd), dot(inst.r1.xyz, rd), dot(inst.r2.xyz, rd));
				vec3 ln = vec3(0.0, 1.0, 0.0);
				bool did_hit;
				best = trace_blas_closest(floatBitsToUint(inst.bmin_blas.w), lo, ld, t_min, best, hit_tri_idx, hit_bary, ln, did_hit);
				if (did_hit) {
					vec3 wn = normalize(inst.r0.xyz * ln.x + inst.r1.xyz * ln.y + inst.r2.xyz * ln.z + vec3(1e-7));
					if (dot(wn, rd) > 0.0) wn = -wn;
					hit_world_n = wn;
				}
			}
		} else if (sp < 30) {
			BvhNode nL = tlas_nodes[first];
			BvhNode nR = tlas_nodes[first + 1u];
			float tL = hit_aabb_t(ro, inv_d, nL.bmin_left.xyz, nL.bmax_cnt.xyz, t_min, best);
			float tR = hit_aabb_t(ro, inv_d, nR.bmin_left.xyz, nR.bmax_cnt.xyz, t_min, best);
			bool hL = tL < best;
			bool hR = tR < best;
			if (hL && hR) {
				if (tL < tR) {
					stack[sp] = first + 1u; tstack[sp] = tR; sp++;
					stack[sp] = first;      tstack[sp] = tL; sp++;
				} else {
					stack[sp] = first;      tstack[sp] = tL; sp++;
					stack[sp] = first + 1u; tstack[sp] = tR; sp++;
				}
			} else if (hL) {
				stack[sp] = first;      tstack[sp] = tL; sp++;
			} else if (hR) {
				stack[sp] = first + 1u; tstack[sp] = tR; sp++;
			}
		}
	}
	return best;
}

void eval_hit_material(uint tri_idx, vec2 bary, vec3 hit_pos, vec3 hit_world_n, out vec3 albedo, out vec3 emission, out float metallic, out float hit_rough) {
	Tri tr = triangles[tri_idx];
	TriMat tm = tri_mats[tri_idx];
	albedo = vec3(tr.v0.w, tr.e1.w, tr.e2.w);
	emission = tm.em_metal.xyz;
	metallic = tm.em_metal.w;
	hit_rough = tm.uv2_layer_rough.w;
	float layer = tm.uv2_layer_rough.z;
	if (layer < -0.001) {
		float tsz = -layer;
		vec3 an = abs(hit_world_n);
		vec3 gp = hit_pos / tsz;
		vec2 guv = (an.x > an.y && an.x > an.z) ? gp.zy : (an.y > an.z ? gp.xz : gp.xy);
		vec2 f = abs(fract(guv + 0.5) - 0.5);
		vec2 d = 0.5 - f;
		float lw = max(tm.uv01.w * 0.5, 0.014);
		float line = max(1.0 - smoothstep(lw * 0.5, lw * 1.5, d.x), 1.0 - smoothstep(lw * 0.5, lw * 1.5, d.y));
		albedo = mix(albedo, tm.uv01.xyz, line);
	} else if (layer >= 0.5) {
		float w0 = max(0.0, 1.0 - bary.x - bary.y);
		vec2 hit_uv = tm.uv01.xy * w0 + tm.uv01.zw * bary.x + tm.uv2_layer_rough.xy * bary.y;
		vec3 tex_lin = textureLod(mat_atlas, vec3(hit_uv, floor(layer + 0.5)), 0.0).rgb;
		albedo *= tex_lin;
	}
}

vec3 sample_screen_radiance(vec3 hit_pos, vec3 hit_n, vec3 cam_pos, out float conf) {
	conf = 0.0;
	vec3 to_cam = cam_pos - hit_pos;
	float cam_d = length(to_cam);
	if (cam_d < 0.04 || dot(hit_n, to_cam / cam_d) < 0.05) return vec3(0.0);

	vec4 vp = u.inv_cam_xf * vec4(hit_pos, 1.0);
	float hit_lin_z = -vp.z;
	if (hit_lin_z <= 0.04) return vec3(0.0);
	vec4 clip = u.proj * vp;
	if (clip.w <= 0.0001) return vec3(0.0);
	vec2 ndc = clip.xy / clip.w;
	vec2 huv = ndc * 0.5 + 0.5;
	if (huv.x <= 0.02 || huv.x >= 0.98 || huv.y <= 0.02 || huv.y >= 0.98) return vec3(0.0);

	float scene_d = textureLod(depth_tex, huv, 0.0).r;
	if (scene_d <= 0.00001) return vec3(0.0);
	vec4 svp = u.inv_proj * vec4(ndc, scene_d, 1.0);
	float scene_lin_z = -(svp.z / svp.w);
	float z_err = abs(scene_lin_z - hit_lin_z);
	float z_tol = max(0.08 * hit_lin_z, 0.06);
	if (z_err > z_tol) return vec3(0.0);

	float border = min(min(huv.x, 1.0 - huv.x), min(huv.y, 1.0 - huv.y));
	conf = smoothstep(0.02, 0.10, border) * (1.0 - smoothstep(z_tol * 0.4, z_tol, z_err));
	return max(textureLod(color_tex, huv, 0.0).rgb, vec3(0.0));
}

// Optimized RGB direct lighting at bounce/reflection hit:
// max_local_shadow_checks limits secondary shadow rays (1 = only brightest local light, 0 = shadowless fast bounce!)
vec3 eval_hit_direct_lit_rgb(vec3 hit_pos, vec3 hit_n, vec3 sdir, vec3 sun_rgb, float sun_present, float max_dist, int lcount, bool sun_shadow, int max_local_shadows) {
	vec3 lit = vec3(0.0);
	vec3 hit_ro = hit_pos + hit_n * 0.022;
	if (sun_present > 0.001) {
		float h_ndl = dot(hit_n, sdir);
		if (h_ndl > 0.02) {
			bool occluded = sun_shadow && trace_scene_any(hit_ro, sdir, 0.015, max_dist);
			if (!occluded) lit += sun_rgb * (sun_present * h_ndl * 1.15);
		}
	}
	int shadows_left = max_local_shadows;
	for (int li = 0; li < lcount; li++) {
		Light L = lights[li];
		vec3 h_to_l = L.pos_range.xyz - hit_pos;
		float hd2 = dot(h_to_l, h_to_l);
		float r2 = L.pos_range.w * L.pos_range.w;
		if (hd2 <= 0.0025 || hd2 >= r2) continue;
		float hd = sqrt(hd2);
		vec3 h_ldir = h_to_l / hd;
		float h_ndl = dot(hit_n, h_ldir);
		if (h_ndl <= 0.02) continue;
		float sp_att = 1.0;
		bool is_sp = L.dir_cos.w > -1.5;
		if (is_sp) {
			float sp = dot(-h_ldir, L.dir_cos.xyz);
			if (sp < L.dir_cos.w) continue;
			sp_att = smoothstep(L.dir_cos.w, min(1.0, L.dir_cos.w + 0.12), sp);
		}
		float hdr = hd / L.pos_range.w;
		float hdr2 = hdr * hdr;
		float hwin = clamp(1.0 - hdr2 * hdr2, 0.0, 1.0);
		float hden = (is_sp ? 3.1415926 : 12.5663706) * (hd2 + 0.14);
		vec3 hlux_rgb = (L.col_radius.rgb / hden) * (hwin * hwin * h_ndl * sp_att);
		float hlux = max(hlux_rgb.r, max(hlux_rgb.g, hlux_rgb.b));
		if (hlux > 6.0) {
			bool occluded = false;
			if (shadows_left > 0) {
				shadows_left--;
				occluded = trace_scene_any(hit_ro, h_ldir, 0.015, max(hd - 0.08, 0.02));
			}
			if (!occluded) lit += clamp(hlux_rgb / 280.0, vec3(0.0), vec3(2.2));
		}
	}
	return lit;
}

vec3 eval_sky_rgb(vec3 rd, float sun_present) {
	float sky_t = clamp(rd.y * 0.85 + 0.15, 0.0, 1.0);
	vec3 sky = mix(u.sky_hor_dist.rgb, u.sky_top_gi.rgb, pow(sky_t, 0.65));
	return sky * max(sun_present, 0.12);
}

ivec2 unpack_pixel(ivec2 tid, int frame_i, int pattern) {
	if (pattern == 1) return ivec2(tid.x * 2 + ((tid.y + frame_i) & 1), tid.y);
	if (pattern == 2) return ivec2(tid.x, tid.y * 2 + (frame_i & 1));
	if (pattern == 3) return ivec2(tid.x * 2 + (frame_i & 1), tid.y);
	if (pattern == 4) {
		int order[4] = int[4](0, 3, 1, 2);
		int c = order[frame_i & 3];
		return ivec2(tid.x * 2 + (c & 1), tid.y * 2 + ((c >> 1) & 1));
	}
	return tid;
}

void main() {
	ivec2 sz = ivec2(u.p0.xy);
	uint flags = uint(u.p6.x + 0.5);
	int frame_i = int(u.p0.z);
	int pattern = int(u.p6.w + 0.5);
	uint dispatch_mode = (flags >> 8u) & 3u;
	ivec2 tid = ivec2(gl_GlobalInvocationID.xy);
	ivec2 uv = (dispatch_mode >= 2u) ? unpack_pixel(tid, frame_i, pattern) : tid;
	if (uv.x >= sz.x || uv.y >= sz.y) return;

	vec2 nuv = (vec2(uv) + 0.5) / vec2(sz);
	float depth = textureLod(depth_tex, nuv, 0.0).r;
	if (depth <= 0.00001) {
		imageStore(out_rt, uv, vec4(1.0, 1.0, 1000.0, 0.0));
		imageStore(out_gi, uv, vec4(0.0));
		return;
	}

	vec4 ndc = vec4(nuv * 2.0 - 1.0, depth, 1.0);
	vec4 vp = u.inv_proj * ndc;
	vec3 view_pos = vp.xyz / vp.w;
	float lin_z = -view_pos.z;

	bool do_shadows        = (flags & 1u) != 0u;
	bool do_local          = (flags & 2u) != 0u;
	bool do_rtao           = (flags & 4u) != 0u;
	bool do_rtgi           = (flags & 8u) != 0u;
	bool do_refl           = (flags & 16u) != 0u;
	bool do_refl_shadow    = (flags & 32u) != 0u;
	bool pixel_perfect     = (flags & 64u) != 0u;
	bool use_ssr           = (flags & 128u) != 0u;

	vec3 world_pos = (u.cam_xf * vec4(view_pos, 1.0)).xyz;
	vec3 cam_pos = u.cam_xf[3].xyz;
	vec4 nr = textureLod(normal_rough_tex, nuv, 0.0);
	vec3 view_n = normalize(nr.xyz * 2.0 - 1.0);
	vec3 world_n = normalize(mat3(u.cam_xf) * view_n);
	float rough = decode_godot_roughness(nr.w);

	float bias = u.p3.x + lin_z * u.p3.y;
	float s_bias_base = u.p6.z + lin_z * u.p3.y;
	float s_t_min = u.p8.y + lin_z * 0.0022;
	vec3 ro = world_pos + world_n * bias;
	float frame = u.p0.z;
	float max_dist = u.p2.z;

	float sun_inten = u.sun_col_inten.w;
	float sun_present = (u.p0.w > 0.5 && sun_inten > 1.0) ? clamp(sun_inten / 900.0, 0.0, 1.6) : 0.0;
	vec3 sun_rgb = u.sun_col_inten.rgb;
	vec3 sdir = normalize(u.sun_dir_soft.xyz);

	float direct_vis = 1.0;
	if (dispatch_mode == 2u) {
		direct_vis = imageLoad(out_rt, uv).x;
	} else {
		float sun_vis = 1.0;
		float sun_lux = 0.0;
		if (do_shadows && sun_present > 0.001) {
			float ndl = dot(world_n, sdir);
			if (ndl > 0.015) {
				sun_lux = sun_inten * ndl;
				float slope_bias = s_bias_base + (1.0 - clamp(ndl, 0.0, 1.0)) * 0.018;
				vec3 ro_sun = world_pos + world_n * slope_bias;
				if (pixel_perfect || u.sun_dir_soft.w < 0.0005) {
					sun_vis = trace_scene_any(ro_sun, sdir, s_t_min, max_dist) ? 0.0 : 1.0;
				} else {
					vec3 st, sb;
					build_basis(sdir, st, sb);
					float tan_r = u.sun_dir_soft.w;
					int n_sun = max(1, int(u.p1.x));
					float lit = 0.0;
					for (int i = 0; i < n_sun; i++) {
						vec2 xi = stratified_r2(vec2(uv), i, n_sun, frame, 1.3);
						float r = sqrt(xi.x) * tan_r;
						float ang = xi.y * 6.2831853;
						vec3 rd = normalize(sdir + (st * cos(ang) + sb * sin(ang)) * r);
						if (!trace_scene_any(ro_sun, rd, s_t_min, max_dist))
							lit += 1.0;
					}
					sun_vis = lit / float(n_sun);
				}
			}
		}

		int lcount = (do_shadows && do_local) ? int(u.p1.w) : 0;
		int n_loc = pixel_perfect ? 1 : max(1, int(u.p3.z));
		float loc_rad = pixel_perfect ? 0.0 : u.p3.w;
		float local_lit_lux = 0.0;
		float local_w_lux = 0.0;
		for (int li = 0; li < lcount; li++) {
			Light L = lights[li];
			if (L.col_radius.w <= 0.0) continue;
			vec3 to_l = L.pos_range.xyz - world_pos;
			float dist2 = dot(to_l, to_l);
			if (dist2 <= 0.0025 || dist2 >= L.pos_range.w * L.pos_range.w) continue;
			float dist = sqrt(dist2);
			vec3 ldir = to_l / dist;
			float ndl = dot(world_n, ldir);
			if (ndl <= 0.02) continue;
			float spot_att = 1.0;
			bool is_spot = L.dir_cos.w > -1.5;
			if (is_spot) {
				float spot = dot(-ldir, L.dir_cos.xyz);
				if (spot < L.dir_cos.w) continue;
				spot_att = smoothstep(L.dir_cos.w, min(1.0, L.dir_cos.w + 0.12), spot);
			}
			float dr = dist / L.pos_range.w;
			float dr2 = dr * dr;
			float win = clamp(1.0 - dr2 * dr2, 0.0, 1.0);
			float denom = (is_spot ? 3.1415926 : 12.5663706) * (dist2 + 0.15);
			float lum_l = dot(L.col_radius.rgb, vec3(0.2126, 0.7152, 0.0722));
			float w = (lum_l / denom) * win * win * ndl * spot_att;
			if (w < 1.0) continue;

			vec3 ro_loc = world_pos + world_n * (s_bias_base + (1.0 - clamp(ndl, 0.0, 1.0)) * 0.015);
			if (pixel_perfect || loc_rad < 0.001) {
				vec3 rvec = L.pos_range.xyz - ro_loc;
				float rdist = length(rvec);
				bool blocked = trace_scene_any(ro_loc, rvec / max(rdist, 0.001), s_t_min, max(rdist - 0.05, s_t_min + 0.01));
				local_lit_lux += (blocked ? 0.0 : 1.0) * w;
			} else {
				vec3 lt, lb;
				build_basis(ldir, lt, lb);
				float l_lit = 0.0;
				for (int si = 0; si < n_loc; si++) {
					vec2 xi = stratified_r2(vec2(uv), si, n_loc, frame, 5.7 + float(li) * 3.1);
					float r = sqrt(xi.x) * loc_rad;
					float ang = xi.y * 6.2831853;
					vec3 target = L.pos_range.xyz + (lt * cos(ang) + lb * sin(ang)) * r;
					vec3 rvec = target - ro_loc;
					float rdist = length(rvec);
					if (!trace_scene_any(ro_loc, rvec / max(rdist, 0.001), s_t_min, max(rdist - 0.06, s_t_min + 0.015)))
						l_lit += 1.0;
				}
				local_lit_lux += (l_lit / float(n_loc)) * w;
			}
			local_w_lux += w;
		}

		if (do_shadows) {
			float local_vis = local_w_lux > 0.01 ? (local_lit_lux / local_w_lux) : 1.0;
			if (sun_lux > 0.01 && local_w_lux > 0.01) {
				float blended = (sun_vis * sun_lux + local_lit_lux) / (sun_lux + local_w_lux);
				float local_dom = (1.0 - sun_vis) * smoothstep(12.0, 90.0, local_w_lux);
				direct_vis = mix(blended, local_vis, local_dom);
			} else if (sun_lux > 0.01) {
				direct_vis = sun_vis;
			} else if (local_w_lux > 0.01) {
				direct_vis = local_vis;
			}
		}

		if (dispatch_mode == 1u) {
			imageStore(out_rt, uv, vec4(direct_vis, 1.0, lin_z, 2.0));
			return;
		}
	}

	// 3. Stratified 3D BVH RTAO + Room-Scale Photoreal Multi-Bounce RTGI + Occluded Sky GI
	float ao = 1.0;
	vec3 gi_bounce = vec3(0.0);
	int n_ao = (do_rtao || do_rtgi) ? int(u.p1.y) : 0;
	float ao_rad = u.p1.z;
	float gi_max_dist = max(u.sky_hor_dist.w, ao_rad);
	float ray_max_d = do_rtgi ? gi_max_dist : ao_rad;
	float ao_max_dist = u.p4.y;
	int gi_bounces = max(1, int(u.p7.x + 0.5));
	float gi_decay = u.p7.y;
	float gi_sky = u.sky_top_gi.w;
	int gi_lcount = int(u.p1.w);
	if (n_ao > 0 && ray_max_d > 0.05 && lin_z < ao_max_dist) {
		vec3 nt, nb;
		build_basis(world_n, nt, nb);
		float occ = 0.0;
		float ao_pow = u.p4.x;
		float em_boost = u.p4.w;
		// Only n_full of the n_ao paths go past the first bounce; their deeper bounces are weighted by
		// n_ao / n_full so the expected GI is unchanged. The subset rotates every frame and is the same for
		// every pixel, so whole warps skip the deep bounces together instead of waiting on one lane.
		int n_full = clamp(int(u.p8.z + 0.5), 1, n_ao);
		int full_start = frame_i % n_ao;
		float deep_w = float(n_ao) / float(n_full);
		for (int i = 0; i < n_ao; i++) {
			bool full_path = ((i - full_start + n_ao) % n_ao) < n_full;
			vec2 xi = stratified_r2(vec2(uv), i, n_ao, frame, 11.9);
			float phi = 6.2831853 * xi.x;
			float sin_t = sqrt(xi.y);
			float cos_t = sqrt(max(0.0, 1.0 - xi.y));
			vec3 rd = normalize(nt * (cos(phi) * sin_t) + nb * (sin(phi) * sin_t) + world_n * cos_t);
			uint hit_tri; vec2 hit_bary; vec3 hit_n;
			float hit_t = trace_scene_closest(ro, rd, 0.008, ray_max_d, hit_tri, hit_bary, hit_n);
			if (hit_t < ray_max_d) {
				if (do_rtao && hit_t < ao_rad) {
					float f = 1.0 - hit_t / ao_rad;
					occ += pow(f, ao_pow);
				}
				if (do_rtgi) {
					vec3 cur_pos = ro + rd * hit_t;
					vec3 cur_n = hit_n;
					uint cur_tri = hit_tri;
					vec2 cur_bary = hit_bary;
					float cur_att = 1.0 / (1.0 + hit_t * 0.18);
					vec3 throughput = vec3(1.0);

					for (int b = 0; b < gi_bounces; b++) {
						vec3 h_alb, h_em; float h_met, h_rgh;
						eval_hit_material(cur_tri, cur_bary, cur_pos, cur_n, h_alb, h_em, h_met, h_rgh);
						// Bounce 0 shadow-checks sun + top 2 local lights; deeper bounces check sun + 1 light for speed!
						vec3 direct_lit = eval_hit_direct_lit_rgb(cur_pos, cur_n, sdir, sun_rgb, sun_present, max_dist, gi_lcount, true, b == 0 ? 2 : 1);
						vec3 bounce_rad = h_alb * direct_lit + h_em * em_boost;
						if (use_ssr && b == 0) {
							float s_conf;
							vec3 scr_rad = sample_screen_radiance(cur_pos, cur_n, cam_pos, s_conf);
							bounce_rad = mix(bounce_rad, scr_rad, s_conf * 0.70);
						}
						gi_bounce += throughput * bounce_rad * cur_att * (b == 0 ? 1.0 : deep_w);

						if (b + 1 >= gi_bounces || !full_path) break;
						throughput *= clamp(h_alb, vec3(0.04), vec3(0.92)) * gi_decay;
						if (max(throughput.r, max(throughput.g, throughput.b)) < 0.04) break;

						vec3 bt, bb;
						build_basis(cur_n, bt, bb);
						vec2 bxi = stratified_r2(vec2(uv), i * 4 + b, n_ao * 4, frame, 41.3 + float(b) * 9.7);
						float bphi = 6.2831853 * bxi.x;
						float bsin = sqrt(bxi.y);
						float bcos = sqrt(max(0.0, 1.0 - bxi.y));
						vec3 brd = normalize(bt * (cos(bphi) * bsin) + bb * (sin(bphi) * bsin) + cur_n * bcos);
						vec3 bro = cur_pos + cur_n * 0.022;
						float bmax = gi_max_dist * 0.85;
						float bt_hit = trace_scene_closest(bro, brd, 0.015, bmax, cur_tri, cur_bary, cur_n);
						if (bt_hit >= bmax) {
							if (gi_sky > 0.001 && sun_present > 0.01)
								gi_bounce += throughput * eval_sky_rgb(brd, sun_present) * (gi_sky * 0.45 * deep_w);
							break;
						}
						cur_pos = bro + brd * bt_hit;
						cur_att = 1.0 / (1.0 + bt_hit * 0.22);
					}
				}
			} else if (do_rtgi && gi_sky > 0.001 && sun_present > 0.01) {
				gi_bounce += eval_sky_rgb(rd, sun_present) * gi_sky;
			}
		}
		float dist_fade = 1.0 - smoothstep(ao_max_dist * 0.75, ao_max_dist, lin_z);
		if (do_rtao) ao = mix(1.0, clamp(1.0 - (occ / float(n_ao)), 0.0, 1.0), dist_fade);
		if (do_rtgi) {
			gi_bounce = (gi_bounce / float(n_ao)) * dist_fade;
			float luma_gi = dot(gi_bounce, vec3(0.2126, 0.7152, 0.0722));
			gi_bounce = max(vec3(0.0), mix(vec3(luma_gi), gi_bounce, u.p4.z));
		}
	}

	// 4. Optimized Pure-3D Multi-Bounce Full-Material Glossy Reflections (ZERO screen-space artifacts!)
	vec3 refl_rgb = vec3(0.0);
	float refl_strength = u.p2.x;
	float rough_cut = u.p5.x;
	float refl_max = u.p5.y;
	int refl_bounces = max(1, int(u.p7.z + 0.5));
	float refl_decay = u.p7.w;
	float gloss = smoothstep(rough_cut, 0.05, rough);
	if (do_refl && gloss * refl_strength > 0.02 && lin_z < min(ao_max_dist, refl_max)) {
		vec3 view_dir = normalize(cam_pos - world_pos);
		vec3 refl_dir = reflect(-view_dir, world_n);
		vec3 r_rd = refl_dir;
		float cone = rough * rough * u.p5.z;
		if (cone > 0.002) {
			vec3 rt, rb;
			build_basis(refl_dir, rt, rb);
			vec2 xi = stratified_r2(vec2(uv), 0, 1, frame, 23.4);
			float ang = xi.y * 6.2831853;
			r_rd = normalize(refl_dir + (rt * cos(ang) + rb * sin(ang)) * (sqrt(xi.x) * cone));
		}
		vec3 r_ro = ro;
		vec3 r_thru = vec3(1.0);
		vec3 sample_col = vec3(0.0);

		for (int rb_i = 0; rb_i < refl_bounces; rb_i++) {
			uint hit_tri; vec2 hit_bary; vec3 hit_n;
			float cur_max = (rb_i == 0) ? refl_max : (refl_max * 0.65);
			float hit_t = trace_scene_closest(r_ro, r_rd, 0.022, cur_max, hit_tri, hit_bary, hit_n);
			if (hit_t < cur_max) {
				vec3 hit_pos = r_ro + r_rd * hit_t;
				vec3 h_alb, h_em; float h_met, h_rgh;
				eval_hit_material(hit_tri, hit_bary, hit_pos, hit_n, h_alb, h_em, h_met, h_rgh);

				// Bounce 0: fast sun + top-1 local light shadow check; Bounce 1+: zero extra shadow rays (3x faster!)
				bool do_sun_sh = do_refl_shadow && (rb_i == 0);
				int loc_sh = (do_refl_shadow && rb_i == 0) ? 1 : 0;
				vec3 hit_lit = eval_hit_direct_lit_rgb(hit_pos, hit_n, sdir, sun_rgb, sun_present, min(max_dist, 36.0), gi_lcount, do_sun_sh, loc_sh);
				// Subtle ambient + metallic room fill so dark/metallic textured props show crisp detail in pure-3D reflections
				vec3 env_fill = mix(vec3(0.11), u.sky_hor_dist.rgb * 0.20, clamp(sun_present, 0.0, 1.0)) * (1.0 + h_met * 1.35);
				vec3 hit_rad = h_alb * (hit_lit + env_fill) + h_em;

				if (use_ssr && rb_i == 0) {
					float s_conf;
					vec3 scr_rad = sample_screen_radiance(hit_pos, hit_n, cam_pos, s_conf);
					hit_rad = mix(hit_rad, scr_rad, s_conf * 0.85);
				}
				sample_col += r_thru * hit_rad;

				// Physically-accurate HUGE speedup: never trace a 2nd specular bounce off a matte wall!
				if (rb_i + 1 >= refl_bounces || h_rgh >= rough_cut) break;
				r_thru *= clamp(h_alb, vec3(0.08), vec3(0.90)) * refl_decay * smoothstep(rough_cut, 0.08, h_rgh);
				if (max(r_thru.r, max(r_thru.g, r_thru.b)) < 0.04) break;
				r_ro = hit_pos + hit_n * 0.024;
				r_rd = reflect(r_rd, hit_n);
			} else {
				sample_col += r_thru * eval_sky_rgb(r_rd, sun_present);
				break;
			}
		}

		float ndv = max(dot(world_n, view_dir), 0.0);
		float f0 = mix(0.06, 0.75, gloss * gloss);
		float fres = f0 + (1.0 - f0) * pow(1.0 - ndv, u.p5.w);
		refl_rgb = sample_col * fres * gloss * refl_strength;
	}

	vec3 gi_scaled = gi_bounce * (u.p8.x * 0.65);
	vec3 combined_indirect = clamp(gi_scaled + refl_rgb, vec3(0.0), vec3(u.p6.y));
	float gi_l = dot(gi_scaled, vec3(0.2126, 0.7152, 0.0722));
	float rf_l = dot(refl_rgb, vec3(0.2126, 0.7152, 0.0722));
	float refl_weight = (gi_l + rf_l > 0.0002) ? clamp(rf_l / (gi_l + rf_l), 0.0, 1.0) : 0.0;

	imageStore(out_rt, uv, vec4(direct_vis, ao, lin_z, 1.0));
	imageStore(out_gi, uv, vec4(combined_indirect, refl_weight));
}
";

	// =========================================================================
	// PASS 2: SVGF Temporal Reprojection + Firefly Rejection + History-Length Tracking
	// =========================================================================

	const string TemporalShaderSrc = @"
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(rgba16f, set = 0, binding = 0) uniform restrict readonly image2D cur_rt;
layout(rgba16f, set = 0, binding = 1) uniform restrict readonly image2D cur_gi;
layout(set = 0, binding = 2) uniform sampler2D prev_rt_tex;
layout(set = 0, binding = 3) uniform sampler2D prev_gi_tex;
layout(set = 0, binding = 4) uniform sampler2D prev_meta_tex;
layout(set = 0, binding = 5) uniform sampler2D depth_tex;
layout(set = 0, binding = 6) uniform sampler2D normal_rough_tex;
layout(rgba16f, set = 0, binding = 7) uniform restrict writeonly image2D out_rt;
layout(rgba16f, set = 0, binding = 8) uniform restrict writeonly image2D out_gi;
layout(rgba16f, set = 0, binding = 9) uniform restrict writeonly image2D out_meta;

layout(std140, set = 0, binding = 10) uniform TempParams {
	mat4 inv_proj;
	mat4 cam_xf;
	mat4 prev_view_proj;
	vec4 tp0; // x = rt_width, y = rt_height, z = temporal_blend, w = has_history
	vec4 tp1; // x = variance_clamp, y = depth_reject, z = normal_reject, w = enable_temporal (0=off, 1=soft, 2=pixel_perfect)
	vec4 tp2; // x = frame_i, y = pattern, z = shadows_full_rate, w = firefly_clamp (<=0 = off)
} tp;

bool should_trace_pixel(ivec2 uv, int frame_i, int pattern) {
	if (pattern == 0) return true;
	if (pattern == 1) return ((uv.x + uv.y + frame_i) & 1) == 0;
	if (pattern == 2) return ((uv.y + frame_i) & 1) == 0;
	if (pattern == 3) return ((uv.x + frame_i) & 1) == 0;
	int order[4] = int[4](0, 3, 1, 2);
	int cell = (uv.x & 1) + ((uv.y & 1) << 1);
	return cell == order[frame_i & 3];
}

float luma3(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

void main() {
	ivec2 sz = ivec2(tp.tp0.xy);
	ivec2 uv = ivec2(gl_GlobalInvocationID.xy);
	if (uv.x >= sz.x || uv.y >= sz.y) return;

	vec2 nuv = (vec2(uv) + 0.5) / vec2(sz);
	float depth = textureLod(depth_tex, nuv, 0.0).r;
	if (depth <= 0.00001) {
		imageStore(out_rt, uv, vec4(1.0, 1.0, 1000.0, 0.0));
		imageStore(out_gi, uv, vec4(0.0));
		imageStore(out_meta, uv, vec4(0.0, 1.0, 0.0, 1000.0));
		return;
	}

	vec4 vp = tp.inv_proj * vec4(nuv * 2.0 - 1.0, depth, 1.0);
	vec3 view_pos = vp.xyz / vp.w;
	float lin_z = -view_pos.z;
	vec3 world_pos = (tp.cam_xf * vec4(view_pos, 1.0)).xyz;
	vec3 view_n = normalize(textureLod(normal_rough_tex, nuv, 0.0).xyz * 2.0 - 1.0);
	vec3 world_n = normalize(mat3(tp.cam_xf) * view_n);

	imageStore(out_meta, uv, vec4(world_n, lin_z));

	int frame_i = int(tp.tp2.x + 0.5);
	int pattern = int(tp.tp2.y + 0.5);
	bool full_sh = tp.tp2.z > 0.5;
	bool aogi_traced = should_trace_pixel(uv, frame_i, pattern);
	bool shadow_traced = full_sh || aogi_traced;

	vec4 c_rt = shadow_traced ? imageLoad(cur_rt, uv) : vec4(1.0, 1.0, lin_z, 0.0);
	vec4 c_gi = aogi_traced ? imageLoad(cur_gi, uv) : vec4(0.0);

	float sh_sum = 0.0, sh_w = 0.0;
	float ao_sum = 0.0, ao_w = 0.0;
	vec3 gi_sum = vec3(0.0);
	float rw_sum = 0.0;
	vec2 m1_rt = vec2(0.0), m2_rt = vec2(0.0);
	vec3 m1_gi = vec3(0.0), m2_gi = vec3(0.0);
	float stat_cnt_sh = 0.0;
	float stat_cnt_ao = 0.0;
	float nbr_l1 = 0.0, nbr_l2 = 0.0, nbr_cnt = 0.0;
	vec2 inv_sz = 1.0 / vec2(sz);

	for (int dy = -1; dy <= 1; dy++) {
		for (int dx = -1; dx <= 1; dx++) {
			ivec2 q = clamp(uv + ivec2(dx, dy), ivec2(0), sz - ivec2(1));
			bool q_aogi = should_trace_pixel(q, frame_i, pattern);
			bool q_sh = full_sh || q_aogi;
			if (!q_sh) continue;
			vec4 srt = imageLoad(cur_rt, q);
			if (srt.w < 0.5) continue;
			float dz = abs(srt.z - lin_z) / max(lin_z * 0.06, 0.04);
			if (dz > 1.5) continue;
			vec2 qnuv = (vec2(q) + 0.5) * inv_sz;
			vec3 qn = normalize(textureLod(normal_rough_tex, qnuv, 0.0).xyz * 2.0 - 1.0);
			float nw = pow(max(dot(view_n, qn), 0.0), 12.0);
			float w = exp(-dz * dz * 2.0) * nw * ((dx == 0 || dy == 0) ? 1.0 : 0.65);

			sh_sum += srt.x * w;
			sh_w += w;
			m1_rt.x += srt.x;
			m2_rt.x += srt.x * srt.x;
			stat_cnt_sh += 1.0;

			if (q_aogi) {
				vec4 sgi4 = imageLoad(cur_gi, q);
				vec3 sgi = sgi4.rgb;
				float sl = luma3(sgi);
				ao_sum += srt.y * w;
				gi_sum += sgi * w;
				rw_sum += sgi4.a * w;
				ao_w += w;
				m1_rt.y += srt.y;
				m2_rt.y += srt.y * srt.y;
				m1_gi += sgi;
				m2_gi += sgi * sgi;
				stat_cnt_ao += 1.0;
				if (dx != 0 || dy != 0) {
					nbr_l1 += sl;
					nbr_l2 += sl * sl;
					nbr_cnt += 1.0;
				}
			}
		}
	}

	float cur_sh = shadow_traced ? c_rt.x : (sh_w > 0.001 ? sh_sum / sh_w : 1.0);
	float cur_ao = aogi_traced ? c_rt.y : (ao_w > 0.001 ? ao_sum / ao_w : 1.0);
	vec3  cur_gi_v = aogi_traced ? c_gi.rgb : (ao_w > 0.001 ? gi_sum / ao_w : vec3(0.0));
	float cur_rw   = aogi_traced ? c_gi.a   : (ao_w > 0.001 ? rw_sum / ao_w : 0.0);

	float ff_k = tp.tp2.w;
	if (ff_k > 0.01 && aogi_traced && nbr_cnt >= 2.0 && cur_rw < 0.75) {
		float n_mu = nbr_l1 / nbr_cnt;
		float n_sd = sqrt(max(nbr_l2 / nbr_cnt - n_mu * n_mu, 0.0));
		float cur_l = luma3(cur_gi_v);
		float cap = n_mu + ff_k * max(n_sd, 0.08);
		if (cur_l > cap && cur_l > 0.001) {
			cur_gi_v *= (cap / cur_l);
		}
	}

	if (tp.tp1.w < 0.5 || tp.tp0.w < 0.5 || tp.tp0.z <= 0.001) {
		imageStore(out_rt, uv, vec4(cur_sh, cur_ao, lin_z, 1.0));
		imageStore(out_gi, uv, vec4(cur_gi_v, cur_rw));
		return;
	}

	vec4 prev_clip = tp.prev_view_proj * vec4(world_pos, 1.0);
	float hist_w = 0.0;
	float prev_len = 0.0;
	vec2 h_rt = vec2(cur_sh, cur_ao);
	vec4 h_gi4 = vec4(cur_gi_v, cur_rw);

	if (prev_clip.w > 0.001) {
		vec2 prev_ndc = prev_clip.xy / prev_clip.w;
		vec2 prev_uv = prev_ndc * 0.5 + 0.5;
		if (prev_uv.x > 0.001 && prev_uv.x < 0.999 && prev_uv.y > 0.001 && prev_uv.y < 0.999) {
			vec4 p_meta = textureLod(prev_meta_tex, prev_uv, 0.0);
			float z_diff = abs(p_meta.w - lin_z) / max(lin_z, 0.15);
			float n_dot = dot(world_n, normalize(p_meta.xyz + vec3(1e-5)));
			if (z_diff < tp.tp1.y && n_dot > tp.tp1.z) {
				vec4 prt = textureLod(prev_rt_tex, prev_uv, 0.0);
				if (prt.w > 0.5) {
					h_rt = prt.xy;
					h_gi4 = textureLod(prev_gi_tex, prev_uv, 0.0);
					prev_len = clamp(prt.w, 1.0, 32.0);
					float conf_z = 1.0 - smoothstep(tp.tp1.y * 0.35, tp.tp1.y, z_diff);
					float conf_n = smoothstep(tp.tp1.z, min(0.999, tp.tp1.z + 0.08), n_dot);
					float adaptive_max = min(tp.tp0.z, prev_len / (prev_len + 1.0));
					hist_w = adaptive_max * conf_z * conf_n;
				}
			}
		}
	}

	float k = tp.tp1.x;
	if (hist_w > 0.01) {
		if (stat_cnt_sh > 1.5) {
			float mu = m1_rt.x / stat_cnt_sh;
			float sd = sqrt(max(m2_rt.x / stat_cnt_sh - mu * mu, 0.0));
			h_rt.x = clamp(h_rt.x, mu - sd * k, mu + sd * k);
		}
		if (stat_cnt_ao > 1.5) {
			float mu_ao = m1_rt.y / stat_cnt_ao;
			float sd_ao = sqrt(max(m2_rt.y / stat_cnt_ao - mu_ao * mu_ao, 0.0));
			h_rt.y = clamp(h_rt.y, mu_ao - sd_ao * k, mu_ao + sd_ao * k);

			vec3 mu_gi = m1_gi / stat_cnt_ao;
			vec3 sd_gi = sqrt(max(m2_gi / stat_cnt_ao - mu_gi * mu_gi, vec3(0.0)));
			h_gi4.rgb = clamp(h_gi4.rgb, mu_gi - sd_gi * k, mu_gi + sd_gi * k);
		}
	}

	bool keep_sharp_shadow = tp.tp1.w > 1.5;
	float w_sh = shadow_traced ? (keep_sharp_shadow ? 0.0 : hist_w) : (hist_w > 0.01 ? max(hist_w, 0.92) : 0.0);
	float w_ao = aogi_traced ? hist_w : (hist_w > 0.01 ? max(hist_w, 0.95) : 0.0);

	vec2 acc_rt = vec2(mix(cur_sh, h_rt.x, w_sh), mix(cur_ao, h_rt.y, w_ao));
	vec3 acc_gi = mix(cur_gi_v, h_gi4.rgb, w_ao);
	float acc_rw = mix(cur_rw, h_gi4.a, w_ao);
	float new_len = (hist_w > 0.01) ? min(prev_len + 1.0, 32.0) : 1.0;

	imageStore(out_rt, uv, vec4(acc_rt, lin_z, new_len));
	imageStore(out_gi, uv, vec4(acc_gi, acc_rw));
}
";

	// =========================================================================
	// PASS 3A: Fast 13-Tap Diamond SVGF Variance-Guided À-Trous Denoiser (+ Optional Native Composite)
	// =========================================================================

	const string DenoiseCompShaderSrc = @"
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(rgba16f, set = 0, binding = 0) uniform restrict image2D color_img;
layout(rgba16f, set = 0, binding = 1) uniform restrict readonly image2D src_rt;
layout(rgba16f, set = 0, binding = 2) uniform restrict writeonly image2D dst_rt;
layout(set = 0, binding = 3) uniform sampler2D normal_rough_tex;
layout(rgba16f, set = 0, binding = 4) uniform restrict readonly image2D src_gi;
layout(rgba16f, set = 0, binding = 5) uniform restrict writeonly image2D dst_gi;

layout(push_constant, std430) uniform Push {
	vec4 p0; // xy = rt_size, z = step_size (<0 = keep sharp shadows), w = is_final (1 = composite directly at 1:1)
	vec4 p1; // x = shadow_strength, y = ao_strength, z = debug_mode, w = gi_strength
	vec4 p2; // x = depth_sens, y = normal_pow, z = shadow_darkness, w = lit_mask_thresh
	vec4 p3; // x = split_pos, y = div_r, z = div_g, w = div_b
	vec4 p4; // x = fog_mode_flags, y = fog_density, z = fog_begin, w = fog_end
	vec4 p5; // x = fog_curve, y = vol_fog_density, z = vol_fog_length, w = denoise_mode (0..3)
	vec4 p6; // x = luma_sens, y = disocc_boost, z = refl_tightness, w = unused
} push;

// 13-tap B3-spline diamond offsets (covers full 5x5 footprint with 2x fewer taps than 25-tap!)
const ivec2 D13_OFF[12] = ivec2[12](
	ivec2(-1, 0), ivec2(1, 0), ivec2(0, -1), ivec2(0, 1),
	ivec2(-1,-1), ivec2(1,-1), ivec2(-1, 1), ivec2(1, 1),
	ivec2(-2, 0), ivec2(2, 0), ivec2(0, -2), ivec2(0, 2)
);
const float D13_W[12] = float[12](
	0.6667, 0.6667, 0.6667, 0.6667,
	0.4444, 0.4444, 0.4444, 0.4444,
	0.1667, 0.1667, 0.1667, 0.1667
);

float luma3(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

float decode_godot_roughness(float w) {
	if (w > 0.5) w = 1.0 - w;
	return clamp(w / (127.0 / 255.0), 0.02, 1.0);
}

float compute_fog_transmittance(float lin_z) {
	float surf_vis = 1.0;
	int fmode = int(push.p4.x + 0.5);
	if (fmode == 1) {
		float fa = 1.0 - exp(-lin_z * push.p4.y);
		surf_vis *= (1.0 - clamp(fa, 0.0, 1.0));
	} else if (fmode == 2) {
		float d = clamp((lin_z - push.p4.z) / max(push.p4.w - push.p4.z, 0.001), 0.0, 1.0);
		float fa = pow(d, max(push.p5.x, 0.01)) * push.p4.y;
		surf_vis *= (1.0 - clamp(fa, 0.0, 1.0));
	}
	if (push.p5.y > 0.00001) {
		float vd = min(lin_z, max(push.p5.z, 1.0));
		float va = 1.0 - exp(-vd * push.p5.y * 1.35);
		surf_vis *= (1.0 - clamp(va, 0.0, 1.0));
	}
	return clamp(surf_vis, 0.0, 1.0);
}

vec3 apply_rt_composite(vec3 base_col, vec2 rt_vis_ao, vec4 gi_refl4, float lin_z) {
	float surf_vis = compute_fog_transmittance(lin_z);
	float ao_factor = mix(1.0, rt_vis_ao.y, push.p1.y * surf_vis);
	float luma = luma3(base_col);
	float lit_mask = smoothstep(push.p2.w, push.p2.w + 0.125, luma);
	float shadow_factor = mix(1.0, mix(1.0 - push.p1.x * push.p2.z, 1.0, rt_vis_ao.x), lit_mask * surf_vis);

	float rw = clamp(gi_refl4.a, 0.0, 1.0);
	vec3 diff_gi = gi_refl4.rgb * (1.0 - rw);
	vec3 spec_refl = gi_refl4.rgb * rw;
	vec3 surf_tint = luma > 0.002 ? clamp(base_col / max(luma, 0.16), vec3(0.28), vec3(1.55)) : vec3(0.70);
	vec3 indirect = diff_gi * mix(vec3(1.0), surf_tint, 0.50) + spec_refl;

	return base_col * ao_factor * shadow_factor + indirect * (push.p1.w * surf_vis);
}

void main() {
	ivec2 sz = ivec2(push.p0.xy);
	ivec2 uv = ivec2(gl_GlobalInvocationID.xy);
	if (uv.x >= sz.x || uv.y >= sz.y) return;

	vec4 c = imageLoad(src_rt, uv);
	vec4 gi0 = imageLoad(src_gi, uv);

	// Fast sky exit
	if (c.w < 0.5) {
		if (push.p0.w < 0.5) {
			imageStore(dst_rt, uv, c);
			imageStore(dst_gi, uv, gi0);
		} else {
			int dbg = int(push.p1.z + 0.5);
			if (dbg >= 2) {
				vec4 col = imageLoad(color_img, uv);
				col.rgb = (dbg == 4) ? vec3(0.0) : (dbg == 5 ? vec3(0.1) : vec3(0.2));
				imageStore(color_img, uv, col);
			}
		}
		return;
	}

	vec2 inv_sz = 1.0 / vec2(sz);
	vec2 nuv = (vec2(uv) + 0.5) * inv_sz;
	int raw_step = int(push.p0.z);
	bool keep_sharp_shadow = raw_step < 0;
	int step_sz = abs(raw_step);
	int dmode = int(push.p5.w + 0.5);
	vec4 nr0 = textureLod(normal_rough_tex, nuv, 0.0);
	vec3 n0 = normalize(nr0.xyz * 2.0 - 1.0);
	float rough0 = decode_godot_roughness(nr0.w);

	vec2 res_rt = c.xy;
	vec4 res_gi = gi0;

	if (step_sz > 0 && dmode > 0) {
		float z0 = c.z;
		float hist_len = clamp(c.w, 1.0, 32.0);
		float disocc_t = 1.0 - smoothstep(1.0, 8.0, hist_len);
		float disocc_boost = mix(1.0, push.p6.y, disocc_t);

		// Fast 4-tap cross local variance (2x fewer taps than 3x3!)
		float l0 = luma3(gi0.rgb);
		float s_l1 = l0, s_l2 = l0 * l0, s_cnt = 1.0;
		float s_sh1 = c.x, s_sh2 = c.x * c.x;
		float s_ao1 = c.y, s_ao2 = c.y * c.y;
		if (dmode >= 2) {
			for (int vi = 0; vi < 4; vi++) {
				ivec2 qv = clamp(uv + D13_OFF[vi], ivec2(0), sz - ivec2(1));
				vec4 qrt = imageLoad(src_rt, qv);
				if (qrt.w < 0.5 || abs(qrt.z - z0) > max(z0 * 0.08, 0.08)) continue;
				float ql = luma3(imageLoad(src_gi, qv).rgb);
				s_l1 += ql; s_l2 += ql * ql;
				s_sh1 += qrt.x; s_sh2 += qrt.x * qrt.x;
				s_ao1 += qrt.y; s_ao2 += qrt.y * qrt.y;
				s_cnt += 1.0;
			}
		}
		float std_l  = sqrt(max(s_l2 / s_cnt - (s_l1 / s_cnt) * (s_l1 / s_cnt), 0.0));
		float std_sh = sqrt(max(s_sh2 / s_cnt - (s_sh1 / s_cnt) * (s_sh1 / s_cnt), 0.0));
		float std_ao = sqrt(max(s_ao2 / s_cnt - (s_ao1 / s_cnt) * (s_ao1 / s_cnt), 0.0));

		float mirror_factor = smoothstep(0.28, 0.06, rough0) * smoothstep(0.20, 0.65, gi0.a);
		float refl_tight = mix(1.0, 1.0 + push.p6.z * 3.5, mirror_factor);
		bool skip_gi_blur = (mirror_factor > 0.65 && step_sz > 2);

		float z_sens = push.p2.x / disocc_boost;
		float n_pow = max(4.0, push.p2.y / mix(1.0, 1.4, disocc_t));
		float sigma_l = max(0.035, push.p6.x * (std_l + 0.045) * disocc_boost * (dmode >= 3 ? 1.35 : 1.0)) / refl_tight;
		float sigma_sh = max(0.06, (std_sh * 2.2 + 0.08) * disocc_boost * (dmode >= 3 ? 1.3 : 1.0));
		float sigma_ao = max(0.05, (std_ao * 2.4 + 0.07) * disocc_boost * (dmode >= 3 ? 1.3 : 1.0));

		float nz_safe = max(abs(n0.z), 0.18);
		float px_world = max(z0 * 1.4 / float(max(sz.y, 1)), 0.002);
		vec2 dz_dpx = vec2(-n0.x, n0.y) * (px_world / nz_safe);

		int tap_count = (dmode >= 2) ? 12 : 8;
		float sum_sh = c.x, w_sh_tot = 1.0;
		float sum_ao = c.y, w_ao_tot = 1.0;
		vec4 sum_gi = gi0;
		float w_gi_tot = 1.0;

		for (int ti = 0; ti < tap_count; ti++) {
			ivec2 off = D13_OFF[ti] * step_sz;
			ivec2 q = clamp(uv + off, ivec2(0), sz - ivec2(1));
			vec4 sc = imageLoad(src_rt, q);
			if (sc.w < 0.5) continue;

			float expected_z = z0 + dot(dz_dpx, vec2(off));
			float z_err = min(abs(sc.z - z0), abs(sc.z - expected_z) * 1.25);
			float dz = z_err / max(z0 * 0.035, 0.035);
			float wz = exp(-dz * dz * z_sens);

			vec4 qnr = textureLod(normal_rough_tex, (vec2(q) + 0.5) * inv_sz, 0.0);
			vec3 qn = normalize(qnr.xyz * 2.0 - 1.0);
			float wn = pow(max(dot(n0, qn), 0.0), n_pow);
			float w_geom = D13_W[ti] * wz * wn;
			if (w_geom < 0.0008) continue;

			if (!keep_sharp_shadow) {
				float ws = w_geom * exp(-abs(sc.x - c.x) / sigma_sh);
				sum_sh += sc.x * ws;
				w_sh_tot += ws;
			}

			float wa = w_geom * exp(-abs(sc.y - c.y) / sigma_ao);
			sum_ao += sc.y * wa;
			w_ao_tot += wa;

			if (!skip_gi_blur) {
				vec4 sgi = imageLoad(src_gi, q);
				float q_rough = decode_godot_roughness(qnr.w);
				float dr = abs(q_rough - rough0) * mix(1.0, 6.0, mirror_factor);
				float wr = exp(-dr * dr * 3.0);
				float wl = exp(-abs(luma3(sgi.rgb) - l0) / sigma_l);
				float wg = w_geom * wr * wl;
				sum_gi += sgi * wg;
				w_gi_tot += wg;
			}
		}

		res_rt.x = keep_sharp_shadow ? c.x : (sum_sh / w_sh_tot);
		res_rt.y = sum_ao / w_ao_tot;
		res_gi = skip_gi_blur ? gi0 : (sum_gi / w_gi_tot);
	}

	if (push.p0.w < 0.5) {
		imageStore(dst_rt, uv, vec4(res_rt, c.z, c.w));
		imageStore(dst_gi, uv, res_gi);
		return;
	}

	int dbg = int(push.p1.z + 0.5);
	vec4 col = imageLoad(color_img, uv);

	if (dbg == 0) {
		col.rgb = apply_rt_composite(col.rgb, res_rt, res_gi, c.z);
	} else if (dbg == 1) {
		int split_x = int(push.p3.x * float(sz.x));
		if (abs(uv.x - split_x) <= 1) col.rgb = push.p3.yzw;
		else if (uv.x < split_x) col.rgb = apply_rt_composite(col.rgb, res_rt, res_gi, c.z);
	} else if (dbg == 2) {
		col.rgb = vec3(res_rt.x);
	} else if (dbg == 3) {
		col.rgb = vec3(res_rt.y);
	} else if (dbg == 4) {
		col.rgb = res_gi.rgb * 2.2;
	} else if (dbg == 5) {
		float hw = clamp((c.w - 1.0) / 16.0, 0.0, 1.0);
		col.rgb = mix(vec3(0.85, 0.15, 0.1), vec3(0.1, 0.9, 0.25), hw);
	} else if (dbg == 6) {
		col.rgb = n0 * 0.5 + 0.5;
	}

	imageStore(color_img, uv, col);
}
";

	// =========================================================================
	// PASS 3B: Edge-Aware 4-Tap Joint Bilateral Upsample + Native Composite (when ResolutionScale < 1.0)
	// =========================================================================

	const string UpsampleCompShaderSrc = @"
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(rgba16f, set = 0, binding = 0) uniform restrict image2D color_img;
layout(rgba16f, set = 0, binding = 1) uniform restrict readonly image2D src_rt;
layout(rgba16f, set = 0, binding = 2) uniform restrict readonly image2D src_gi;
layout(set = 0, binding = 3) uniform sampler2D depth_tex;
layout(set = 0, binding = 4) uniform sampler2D normal_rough_tex;

layout(std140, set = 0, binding = 5) uniform UpParams {
	mat4 inv_proj;
	vec4 p0; // xy = full_size, zw = rt_size
	vec4 p1; // x = shadow_strength, y = ao_strength, z = debug_mode, w = gi_strength
	vec4 p2; // x = depth_sens, y = normal_pow, z = shadow_darkness, w = lit_mask_thresh
	vec4 p3; // x = split_pos, y = div_r, z = div_g, w = div_b
	vec4 p4; // x = fog_mode_flags, y = fog_density, z = fog_begin, w = fog_end
	vec4 p5; // x = fog_curve, y = vol_fog_density, z = vol_fog_length, w = unused
} up;

float luma3(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

float compute_fog_transmittance(float lin_z) {
	float surf_vis = 1.0;
	int fmode = int(up.p4.x + 0.5);
	if (fmode == 1) {
		float fa = 1.0 - exp(-lin_z * up.p4.y);
		surf_vis *= (1.0 - clamp(fa, 0.0, 1.0));
	} else if (fmode == 2) {
		float d = clamp((lin_z - up.p4.z) / max(up.p4.w - up.p4.z, 0.001), 0.0, 1.0);
		float fa = pow(d, max(up.p5.x, 0.01)) * up.p4.y;
		surf_vis *= (1.0 - clamp(fa, 0.0, 1.0));
	}
	if (up.p5.y > 0.00001) {
		float vd = min(lin_z, max(up.p5.z, 1.0));
		float va = 1.0 - exp(-vd * up.p5.y * 1.35);
		surf_vis *= (1.0 - clamp(va, 0.0, 1.0));
	}
	return clamp(surf_vis, 0.0, 1.0);
}

vec3 apply_rt_composite(vec3 base_col, vec2 rt_vis_ao, vec4 gi_refl4, float lin_z) {
	float surf_vis = compute_fog_transmittance(lin_z);
	float ao_factor = mix(1.0, rt_vis_ao.y, up.p1.y * surf_vis);
	float luma = luma3(base_col);
	float lit_mask = smoothstep(up.p2.w, up.p2.w + 0.125, luma);
	float shadow_factor = mix(1.0, mix(1.0 - up.p1.x * up.p2.z, 1.0, rt_vis_ao.x), lit_mask * surf_vis);

	float rw = clamp(gi_refl4.a, 0.0, 1.0);
	vec3 diff_gi = gi_refl4.rgb * (1.0 - rw);
	vec3 spec_refl = gi_refl4.rgb * rw;
	vec3 surf_tint = luma > 0.002 ? clamp(base_col / max(luma, 0.16), vec3(0.28), vec3(1.55)) : vec3(0.70);
	vec3 indirect = diff_gi * mix(vec3(1.0), surf_tint, 0.50) + spec_refl;

	return base_col * ao_factor * shadow_factor + indirect * (up.p1.w * surf_vis);
}

void main() {
	ivec2 fsz = ivec2(up.p0.xy);
	ivec2 rsz = ivec2(up.p0.zw);
	ivec2 uv = ivec2(gl_GlobalInvocationID.xy);
	if (uv.x >= fsz.x || uv.y >= fsz.y) return;

	float depth = texelFetch(depth_tex, uv, 0).r;
	if (depth <= 0.00001) return;

	vec2 nuv = (vec2(uv) + 0.5) / vec2(fsz);
	vec4 vp = up.inv_proj * vec4(nuv * 2.0 - 1.0, depth, 1.0);
	float lin_z = -(vp.z / vp.w);
	vec3 n0 = normalize(texelFetch(normal_rough_tex, uv, 0).xyz * 2.0 - 1.0);

	// 2x2 Joint Bilateral Upsample from RT resolution to native resolution!
	vec2 fcoord = nuv * vec2(rsz) - 0.5;
	ivec2 base = ivec2(floor(fcoord));
	vec2 frac = clamp(fcoord - vec2(base), vec2(0.0), vec2(1.0));
	vec2 inv_rsz = 1.0 / vec2(rsz);

	vec2 rt_sum = vec2(0.0);
	vec4 gi_sum = vec4(0.0);
	float h_sum = 0.0;
	float w_tot = 0.0;

	for (int dy = 0; dy <= 1; dy++) {
		for (int dx = 0; dx <= 1; dx++) {
			ivec2 q = clamp(base + ivec2(dx, dy), ivec2(0), rsz - ivec2(1));
			vec4 sc = imageLoad(src_rt, q);
			if (sc.w < 0.5) continue;
			float bw = (dx == 0 ? (1.0 - frac.x) : frac.x) * (dy == 0 ? (1.0 - frac.y) : frac.y);
			float dz = abs(sc.z - lin_z) / max(lin_z * 0.05, 0.04);
			float wz = exp(-dz * dz * up.p2.x);
			vec3 qn = normalize(textureLod(normal_rough_tex, (vec2(q) + 0.5) * inv_rsz, 0.0).xyz * 2.0 - 1.0);
			float wn = pow(max(dot(n0, qn), 0.0), max(4.0, up.p2.y * 0.5));
			float w = max(bw * wz * wn, 1e-4 * bw);
			rt_sum += sc.xy * w;
			gi_sum += imageLoad(src_gi, q) * w;
			h_sum += sc.w * w;
			w_tot += w;
		}
	}

	if (w_tot < 1e-5) {
		ivec2 q0 = clamp(ivec2(nuv * vec2(rsz)), ivec2(0), rsz - ivec2(1));
		vec4 sc0 = imageLoad(src_rt, q0);
		rt_sum = sc0.xy;
		gi_sum = imageLoad(src_gi, q0);
		h_sum = sc0.w;
		w_tot = 1.0;
	}

	vec2 res_rt = rt_sum / w_tot;
	vec4 res_gi = gi_sum / w_tot;
	float res_h = h_sum / w_tot;

	int dbg = int(up.p1.z + 0.5);
	vec4 col = imageLoad(color_img, uv);

	if (dbg == 0) {
		col.rgb = apply_rt_composite(col.rgb, res_rt, res_gi, lin_z);
	} else if (dbg == 1) {
		int split_x = int(up.p3.x * float(fsz.x));
		if (abs(uv.x - split_x) <= 1) col.rgb = up.p3.yzw;
		else if (uv.x < split_x) col.rgb = apply_rt_composite(col.rgb, res_rt, res_gi, lin_z);
	} else if (dbg == 2) {
		col.rgb = vec3(res_rt.x);
	} else if (dbg == 3) {
		col.rgb = vec3(res_rt.y);
	} else if (dbg == 4) {
		col.rgb = res_gi.rgb * 2.2;
	} else if (dbg == 5) {
		float hw = clamp((res_h - 1.0) / 16.0, 0.0, 1.0);
		col.rgb = mix(vec3(0.85, 0.15, 0.1), vec3(0.1, 0.9, 0.25), hw);
	} else if (dbg == 6) {
		col.rgb = n0 * 0.5 + 0.5;
	}

	imageStore(color_img, uv, col);
}
";

	// GPU resources
	static readonly List<RayTracedEffects> Active = new();

	Rid _traceShader, _tracePipe;
	Rid _tempShader, _tempPipe;
	Rid _denoiseShader, _denoisePipe;
	Rid _upsampleShader, _upsamplePipe;
	Rid _samplerNearest, _samplerLinear, _samplerAtlas;
	Rid _rtTexA, _rtTexB;
	Rid _rtGiA, _rtGiB;
	Rid _histRt0, _histRt1;
	Rid _histGi0, _histGi1;
	Rid _histMeta0, _histMeta1;
	Rid _blasBuf, _triBuf, _triMatBuf, _matAtlasTex, _tlasBuf, _instBuf, _lightBuf, _uboBuf, _tempUboBuf, _upUboBuf;
	int _blasBufBytes, _triBufBytes, _triMatBufBytes, _tlasBufBytes, _instBufBytes;
	int _uploadedStaticVer = -1, _uploadedTlasVer = -1;
	bool _compiled;
	bool _hasPrevFrame;
	int _histParity;
	Projection _prevViewProj;
	ulong _frame;

	readonly float[] _uboFloats = new float[116];
	readonly byte[] _uboBytes = new byte[116 * 4];
	readonly float[] _tempUboFloats = new float[60];
	readonly byte[] _tempUboBytes = new byte[60 * 4];
	readonly float[] _upUboFloats = new float[40];
	readonly byte[] _upUboBytes = new byte[40 * 4];
	readonly float[] _pushFloats = new float[28];
	readonly byte[] _pushBytes = new byte[28 * 4];

	public RayTracedEffects()
	{
		EffectCallbackType = EffectCallbackTypeEnum.PreTransparent;
		AccessResolvedColor = true;
		AccessResolvedDepth = true;
		NeedsNormalRoughness = true;
		lock (Active) Active.Add(this);
	}

	public static void ReleaseAll()
	{
		RayTracedEffects[] copy;
		lock (Active) { copy = Active.ToArray(); }
		var rd = RenderingServer.GetRenderingDevice();
		if (rd == null) return;
		foreach (var e in copy) e.FreeGpu(rd);
	}

	void FreeGpu(RenderingDevice rd)
	{
		void Free(ref Rid r) { if (r.IsValid) { rd.FreeRid(r); r = default; } }
		Free(ref _tracePipe); Free(ref _traceShader);
		Free(ref _tempPipe); Free(ref _tempShader);
		Free(ref _denoisePipe); Free(ref _denoiseShader);
		Free(ref _upsamplePipe); Free(ref _upsampleShader);
		Free(ref _samplerNearest); Free(ref _samplerLinear); Free(ref _samplerAtlas);
		_rtTexA = _rtTexB = _rtGiA = _rtGiB = default;
		_histRt0 = _histRt1 = _histGi0 = _histGi1 = _histMeta0 = _histMeta1 = default;
		_resetViews = true;
		Free(ref _blasBuf); Free(ref _triBuf); Free(ref _triMatBuf); Free(ref _matAtlasTex);
		Free(ref _tlasBuf); Free(ref _instBuf); Free(ref _lightBuf);
		Free(ref _uboBuf); Free(ref _tempUboBuf); Free(ref _upUboBuf);
		_compiled = false;
		_hasPrevFrame = false;
		_uploadedStaticVer = -1;
		_uploadedTlasVer = -1;
		_blasBufBytes = _triBufBytes = _triMatBufBytes = _tlasBufBytes = _instBufBytes = 0;
	}

	public override void _Notification(int what)
	{
		if (what != NotificationPredelete) return;
		lock (Active) Active.Remove(this);
		var rd = RenderingServer.GetRenderingDevice();
		if (rd != null) FreeGpu(rd);
	}

	bool CompileCompute(RenderingDevice rd, string glsl, out Rid shader, out Rid pipe)
	{
		shader = default; pipe = default;
		using var src = new RDShaderSource { SourceCompute = glsl };
		using var spirv = rd.ShaderCompileSpirVFromSource(src);
		string err = spirv.CompileErrorCompute;
		if (!string.IsNullOrEmpty(err))
		{
			GD.PushError($"RayTracedEffects: compute compile error:\n{err}");
			return false;
		}
		shader = rd.ShaderCreateFromSpirV(spirv);
		if (!shader.IsValid) return false;
		pipe = rd.ComputePipelineCreate(shader);
		return pipe.IsValid;
	}

	bool AllGpuResourcesValid() =>
		_tracePipe.IsValid && _tempPipe.IsValid && _denoisePipe.IsValid && _upsamplePipe.IsValid
		&& _samplerNearest.IsValid && _samplerLinear.IsValid && _samplerAtlas.IsValid
		&& _uboBuf.IsValid && _tempUboBuf.IsValid && _upUboBuf.IsValid && _lightBuf.IsValid;

	// Hash of the shader sources that failed to compile: stops a broken shader from being recompiled (and
	// its error printed) every frame, while edited sources after a hot-reload still get a fresh attempt.
	int _failedShaderHash;
	int _compiledShaderHash;
	static int ShaderSetHash => HashCode.Combine(TraceShaderSrc, TemporalShaderSrc, DenoiseCompShaderSrc, UpsampleCompShaderSrc);

	bool EnsureCompiled(RenderingDevice rd)
	{
		// A C# assembly reload in the editor restores private fields (including _compiled) but leaves
		// fields added by the new code empty, so check every resource instead of trusting the flag.
		// Also recompile when the shader sources changed (edited code reloaded in the editor).
		if (_compiled && _compiledShaderHash == ShaderSetHash && AllGpuResourcesValid()) return true;
		if (_failedShaderHash != 0 && _failedShaderHash == ShaderSetHash) return false;
		FreeGpu(rd);
		if (!CompileAll(rd))
		{
			FreeGpu(rd);
			_failedShaderHash = ShaderSetHash;
			return false;
		}
		_failedShaderHash = 0;
		_compiledShaderHash = ShaderSetHash;
		return true;
	}

	bool CompileAll(RenderingDevice rd)
	{
		if (!CompileCompute(rd, TraceShaderSrc, out _traceShader, out _tracePipe)) return false;
		if (!CompileCompute(rd, TemporalShaderSrc, out _tempShader, out _tempPipe)) return false;
		if (!CompileCompute(rd, DenoiseCompShaderSrc, out _denoiseShader, out _denoisePipe)) return false;
		if (!CompileCompute(rd, UpsampleCompShaderSrc, out _upsampleShader, out _upsamplePipe)) return false;

		using var sampNearestState = new RDSamplerState
		{
			MinFilter = RenderingDevice.SamplerFilter.Nearest,
			MagFilter = RenderingDevice.SamplerFilter.Nearest,
			RepeatU = RenderingDevice.SamplerRepeatMode.ClampToEdge,
			RepeatV = RenderingDevice.SamplerRepeatMode.ClampToEdge,
		};
		_samplerNearest = rd.SamplerCreate(sampNearestState);

		using var sampLinearState = new RDSamplerState
		{
			MinFilter = RenderingDevice.SamplerFilter.Linear,
			MagFilter = RenderingDevice.SamplerFilter.Linear,
			RepeatU = RenderingDevice.SamplerRepeatMode.ClampToEdge,
			RepeatV = RenderingDevice.SamplerRepeatMode.ClampToEdge,
		};
		_samplerLinear = rd.SamplerCreate(sampLinearState);

		using var sampAtlasState = new RDSamplerState
		{
			MinFilter = RenderingDevice.SamplerFilter.Linear,
			MagFilter = RenderingDevice.SamplerFilter.Linear,
			RepeatU = RenderingDevice.SamplerRepeatMode.Repeat,
			RepeatV = RenderingDevice.SamplerRepeatMode.Repeat,
		};
		_samplerAtlas = rd.SamplerCreate(sampAtlasState);

		_uboBuf = rd.UniformBufferCreate((uint)_uboBytes.Length, _uboBytes);
		_tempUboBuf = rd.UniformBufferCreate((uint)_tempUboBytes.Length, _tempUboBytes);
		_upUboBuf = rd.UniformBufferCreate((uint)_upUboBytes.Length, _upUboBytes);
		_lightBuf = rd.StorageBufferCreate(8 * 48, new byte[8 * 48]);
		_compiled = true;
		return true;
	}

	// Per-viewport state. Every viewport that renders this world (main camera, CCTV feed, editor viewports,
	// camera previews) gets its own targets and temporal history: sharing one set made each extra viewport
	// reallocate all ten textures and wipe the main view's history every time it rendered.
	sealed class ViewState
	{
		public Vector2I Size;
		public bool HasPrev;
		public int Parity;
		public Projection PrevViewProj;
		public ulong LastFrame;
	}

	static readonly StringName TargetContext = "rt_effects";
	static readonly StringName[] TargetNames =
	{
		"rt_a", "rt_b", "gi_a", "gi_b", "hist_rt0", "hist_rt1", "hist_gi0", "hist_gi1", "hist_meta0", "hist_meta1",
	};
	readonly Dictionary<ulong, ViewState> _views = new();
	ViewState _vs;
	volatile bool _resetViews;

	void EnsureTargets(RenderSceneBuffersRD buffers, Vector2I size)
	{
		if (_resetViews) { _views.Clear(); _resetViews = false; }
		ulong key = buffers.GetInstanceId();
		if (!_views.TryGetValue(key, out var vs))
		{
			vs = new ViewState();
			_views[key] = vs;
		}
		_vs = vs;
		vs.LastFrame = _frame;

		// The textures live in the viewport's own buffers, so Godot frees them when it resizes or goes away.
		if (vs.Size != size || !buffers.HasTexture(TargetContext, TargetNames[0]))
		{
			buffers.ClearContext(TargetContext);
			using var fmt = new RDTextureFormat
			{
				Format = RenderingDevice.DataFormat.R16G16B16A16Sfloat,
				Width = (uint)size.X,
				Height = (uint)size.Y,
				Depth = 1,
				ArrayLayers = 1,
				Mipmaps = 1,
				TextureType = RenderingDevice.TextureType.Type2D,
				UsageBits = RenderingDevice.TextureUsageBits.StorageBit
					| RenderingDevice.TextureUsageBits.SamplingBit
					| RenderingDevice.TextureUsageBits.CanUpdateBit
					| RenderingDevice.TextureUsageBits.CanCopyFromBit,
			};
			using var view = new RDTextureView();
			foreach (var name in TargetNames)
				buffers.CreateTextureFromFormat(TargetContext, name, fmt, view, true);
			vs.Size = size;
			vs.HasPrev = false;
		}

		_rtTexA = buffers.GetTexture(TargetContext, TargetNames[0]);
		_rtTexB = buffers.GetTexture(TargetContext, TargetNames[1]);
		_rtGiA = buffers.GetTexture(TargetContext, TargetNames[2]);
		_rtGiB = buffers.GetTexture(TargetContext, TargetNames[3]);
		_histRt0 = buffers.GetTexture(TargetContext, TargetNames[4]);
		_histRt1 = buffers.GetTexture(TargetContext, TargetNames[5]);
		_histGi0 = buffers.GetTexture(TargetContext, TargetNames[6]);
		_histGi1 = buffers.GetTexture(TargetContext, TargetNames[7]);
		_histMeta0 = buffers.GetTexture(TargetContext, TargetNames[8]);
		_histMeta1 = buffers.GetTexture(TargetContext, TargetNames[9]);
		_hasPrevFrame = vs.HasPrev;
		_histParity = vs.Parity;
		_prevViewProj = vs.PrevViewProj;

		// Forget viewports that stopped rendering (closed previews, freed SubViewports).
		if ((_frame & 255) == 0 && _views.Count > 1)
		{
			List<ulong> stale = null;
			foreach (var kv in _views)
				if (_frame - kv.Value.LastFrame > 600) (stale ??= new()).Add(kv.Key);
			if (stale != null) foreach (var k in stale) _views.Remove(k);
		}
	}

	static byte[] StructArrayToBytes<T>(T[] arr) where T : struct
	{
		int stride = Marshal.SizeOf<T>();
		var bytes = new byte[Math.Max(arr.Length, 1) * stride];
		if (arr.Length > 0)
		{
			var handle = GCHandle.Alloc(arr, GCHandleType.Pinned);
			try { Marshal.Copy(handle.AddrOfPinnedObject(), bytes, 0, arr.Length * stride); }
			finally { handle.Free(); }
		}
		return bytes;
	}

	void UploadMatAtlas(RenderingDevice rd, byte[][] layers)
	{
		if (_matAtlasTex.IsValid) { rd.FreeRid(_matAtlasTex); _matAtlasTex = default; }
		int count = layers != null && layers.Length > 0 ? layers.Length : 1;
		using var fmt = new RDTextureFormat
		{
			TextureType = RenderingDevice.TextureType.Type2DArray,
			Format = RenderingDevice.DataFormat.R8G8B8A8Srgb,
			Width = RayTraceScene.MatAtlasSize,
			Height = RayTraceScene.MatAtlasSize,
			Depth = 1,
			ArrayLayers = (uint)count,
			Mipmaps = 1,
			UsageBits = RenderingDevice.TextureUsageBits.SamplingBit
				| RenderingDevice.TextureUsageBits.CanUpdateBit
				| RenderingDevice.TextureUsageBits.CanCopyToBit,
		};
		using var view = new RDTextureView();
		var data = new Godot.Collections.Array<byte[]>();
		if (layers != null && layers.Length > 0)
		{
			for (int i = 0; i < layers.Length; i++) data.Add(layers[i]);
		}
		else
		{
			var white = new byte[RayTraceScene.MatAtlasSize * RayTraceScene.MatAtlasSize * 4];
			Array.Fill(white, (byte)255);
			data.Add(white);
		}
		_matAtlasTex = rd.TextureCreate(fmt, view, data);
	}

	void SyncBuffers(RenderingDevice rd, in RayTraceScene.Snapshot snap)
	{
		if (_uploadedStaticVer != snap.StaticVersion)
		{
			var blasBytes = StructArrayToBytes(snap.BlasNodes);
			var triBytes = StructArrayToBytes(snap.Triangles);
			var triMatBytes = StructArrayToBytes(snap.TriMats);

			if (!_blasBuf.IsValid || blasBytes.Length > _blasBufBytes)
			{
				if (_blasBuf.IsValid) rd.FreeRid(_blasBuf);
				_blasBuf = rd.StorageBufferCreate((uint)blasBytes.Length, blasBytes);
				_blasBufBytes = blasBytes.Length;
			}
			else rd.BufferUpdate(_blasBuf, 0, (uint)blasBytes.Length, blasBytes);

			if (!_triBuf.IsValid || triBytes.Length > _triBufBytes)
			{
				if (_triBuf.IsValid) rd.FreeRid(_triBuf);
				_triBuf = rd.StorageBufferCreate((uint)triBytes.Length, triBytes);
				_triBufBytes = triBytes.Length;
			}
			else rd.BufferUpdate(_triBuf, 0, (uint)triBytes.Length, triBytes);

			if (!_triMatBuf.IsValid || triMatBytes.Length > _triMatBufBytes)
			{
				if (_triMatBuf.IsValid) rd.FreeRid(_triMatBuf);
				_triMatBuf = rd.StorageBufferCreate((uint)triMatBytes.Length, triMatBytes);
				_triMatBufBytes = triMatBytes.Length;
			}
			else rd.BufferUpdate(_triMatBuf, 0, (uint)triMatBytes.Length, triMatBytes);

			UploadMatAtlas(rd, snap.AtlasLayers);
			_uploadedStaticVer = snap.StaticVersion;
		}

		if (_uploadedTlasVer != snap.TlasVersion)
		{
			var tlasBytes = StructArrayToBytes(snap.TlasNodes);
			var instBytes = StructArrayToBytes(snap.Instances);

			if (!_tlasBuf.IsValid || tlasBytes.Length > _tlasBufBytes)
			{
				if (_tlasBuf.IsValid) rd.FreeRid(_tlasBuf);
				_tlasBufBytes = Math.Max(tlasBytes.Length, 256);
				var padded = new byte[_tlasBufBytes];
				Buffer.BlockCopy(tlasBytes, 0, padded, 0, tlasBytes.Length);
				_tlasBuf = rd.StorageBufferCreate((uint)_tlasBufBytes, padded);
			}
			else rd.BufferUpdate(_tlasBuf, 0, (uint)tlasBytes.Length, tlasBytes);

			if (!_instBuf.IsValid || instBytes.Length > _instBufBytes)
			{
				if (_instBuf.IsValid) rd.FreeRid(_instBuf);
				_instBufBytes = Math.Max(instBytes.Length, 256);
				var padded = new byte[_instBufBytes];
				Buffer.BlockCopy(instBytes, 0, padded, 0, instBytes.Length);
				_instBuf = rd.StorageBufferCreate((uint)_instBufBytes, padded);
			}
			else rd.BufferUpdate(_instBuf, 0, (uint)instBytes.Length, instBytes);
			_uploadedTlasVer = snap.TlasVersion;
		}

		var lightBytes = StructArrayToBytes(snap.Lights);
		rd.BufferUpdate(_lightBuf, 0, (uint)lightBytes.Length, lightBytes);
	}

	static void WriteMat4(float[] dst, int offset, Projection m)
	{
		dst[offset + 0] = m.X.X; dst[offset + 1] = m.X.Y; dst[offset + 2] = m.X.Z; dst[offset + 3] = m.X.W;
		dst[offset + 4] = m.Y.X; dst[offset + 5] = m.Y.Y; dst[offset + 6] = m.Y.Z; dst[offset + 7] = m.Y.W;
		dst[offset + 8] = m.Z.X; dst[offset + 9] = m.Z.Y; dst[offset + 10] = m.Z.Z; dst[offset + 11] = m.Z.W;
		dst[offset + 12] = m.W.X; dst[offset + 13] = m.W.Y; dst[offset + 14] = m.W.Z; dst[offset + 15] = m.W.W;
	}

	static void WriteMat4(float[] dst, int offset, Transform3D xf)
	{
		var b = xf.Basis;
		dst[offset + 0] = b.Column0.X; dst[offset + 1] = b.Column0.Y; dst[offset + 2] = b.Column0.Z; dst[offset + 3] = 0f;
		dst[offset + 4] = b.Column1.X; dst[offset + 5] = b.Column1.Y; dst[offset + 6] = b.Column1.Z; dst[offset + 7] = 0f;
		dst[offset + 8] = b.Column2.X; dst[offset + 9] = b.Column2.Y; dst[offset + 10] = b.Column2.Z; dst[offset + 11] = 0f;
		dst[offset + 12] = xf.Origin.X; dst[offset + 13] = xf.Origin.Y; dst[offset + 14] = xf.Origin.Z; dst[offset + 15] = 1f;
	}

	public override void _RenderCallback(int effectCallbackType, RenderData renderData)
	{
		if (effectCallbackType != (int)EffectCallbackTypeEnum.PreTransparent) return;
		if (!Engine.IsEditorHint() && !GlobalEnabled)
		{
			LastFrameActive = false;
			_hasPrevFrame = false;
			_resetViews = true;
			return;
		}

		bool effShadows = EnableShadows;
		bool effPixelPerfect = PixelPerfectShadows;
		bool effRtao = EnableRtao;
		bool effRtgi = EnableRtgi;
		bool effRefl = EnableReflections;
		bool effTemporal = EnableTemporal;
		var effPattern = TracePattern;
		int effGiBounces = Math.Clamp(GiBounces, 1, 4);
		int effReflBounces = Math.Clamp(ReflectionBounces, 1, 4);

		var activeDebug = RuntimeDebugOverride ?? Debug;
		bool anyEnabled = effShadows || effRtao || effRtgi || effRefl;
		if (!anyEnabled && activeDebug == DebugMode.Final)
		{
			LastFrameActive = false;
			return;
		}

		using var sceneData = renderData.GetRenderSceneData();
		if (sceneData is not RenderSceneDataRD sd) return;
		var camXf = sd.GetCamTransform();
		RayTraceScene.Shared.SetActiveCameraPosition(camXf.Origin);

		var snap = RayTraceScene.Shared.GetSnapshot();
		if (Engine.IsEditorHint())
		{
			if (snap.StaticVersion == 0 || (_frame % 45) == 0)
				Callable.From(RayTraceScene.Shared.UpdateFromEditor).CallDeferred();
		}
		else
		{
			Callable.From(() => RayTraceScene.Shared.UpdateFromTree(Engine.GetMainLoop() as SceneTree)).CallDeferred();
		}
		if (snap.StaticVersion == 0)
		{
			LastFrameActive = false;
			return;
		}

		var rd = RenderingServer.GetRenderingDevice();
		if (rd == null || !EnsureCompiled(rd))
		{
			LastFrameActive = false;
			return;
		}

		using var sceneBuffers = renderData.GetRenderSceneBuffers();
		if (sceneBuffers is not RenderSceneBuffersRD buffers) return;

		var fullSize = buffers.GetInternalSize();
		if (fullSize.X <= 0 || fullSize.Y <= 0) return;

		float resScale = Mathf.Clamp(ResolutionScale, 0.1f, 1.0f);
		Vector2I rtSize = resScale >= 0.995f
			? fullSize
			: new Vector2I(Math.Max(8, Mathf.RoundToInt(fullSize.X * resScale)), Math.Max(8, Mathf.RoundToInt(fullSize.Y * resScale)));
		bool needsUpsample = rtSize != fullSize;

		var nrTex = buffers.GetTexture("forward_clustered", "normal_roughness");
		if (!nrTex.IsValid) return;

		EnsureTargets(buffers, rtSize);
		SyncBuffers(rd, snap);
		if (!_matAtlasTex.IsValid) return;

		uint rtGx = (uint)((rtSize.X - 1) / 8 + 1);
		uint rtGy = (uint)((rtSize.Y - 1) / 8 + 1);
		uint fullGx = (uint)((fullSize.X - 1) / 8 + 1);
		uint fullGy = (uint)((fullSize.Y - 1) / 8 + 1);

		int packedW = effPattern is TracePatternMode.Checkerboard2x or TracePatternMode.InterlacedVertical or TracePatternMode.Quarter2x2
			? (rtSize.X + 1) / 2 : rtSize.X;
		int packedH = effPattern is TracePatternMode.InterlacedHorizontal or TracePatternMode.Quarter2x2
			? (rtSize.Y + 1) / 2 : rtSize.Y;
		uint gxPacked = (uint)((packedW - 1) / 8 + 1);
		uint gyPacked = (uint)((packedH - 1) / 8 + 1);

		uint views = buffers.GetViewCount();
		_frame++;
		int frameIdx = (int)(_frame % 1024);
		LastFrameActive = true;

		var invCamXf = camXf.AffineInverse();

		uint baseFlags = 0u;
		if (effShadows) baseFlags |= 1u;
		if (EnableLocalLightShadows) baseFlags |= 2u;
		if (effRtao) baseFlags |= 4u;
		if (effRtgi) baseFlags |= 8u;
		if (effRefl) baseFlags |= 16u;
		if (ReflectionShadowCheck) baseFlags |= 32u;
		if (effPixelPerfect) baseFlags |= 64u;
		if (UseScreenSpaceRadiance) baseFlags |= 128u;
		bool shadowsFullRate = effPattern == TracePatternMode.Full || (KeepShadowsFullRate && effShadows);

		for (uint view = 0; view < views; view++)
		{
			var colorImage = buffers.GetColorLayer(view);
			var depthTex = buffers.GetDepthLayer(view);
			if (!colorImage.IsValid || !depthTex.IsValid) continue;

			var proj = sd.GetViewProjection(view);
			var invProj = proj.Inverse();
			var curViewProj = proj * new Projection(invCamXf);

			bool profiling = ProfileGpu && view == 0 && _vs.Size.X * _vs.Size.Y >= _profileMaxPixels;
			if (profiling) { _profileMaxPixels = _vs.Size.X * _vs.Size.Y; rd.CaptureTimestamp(ProfStamp[0]); }

			// -----------------------------------------------------------------
			// PASS 1: Stratified Ordered-BVH Ray Trace at rtSize
			// -----------------------------------------------------------------
			WriteMat4(_uboFloats, 0, invProj);
			WriteMat4(_uboFloats, 16, camXf);
			WriteMat4(_uboFloats, 32, proj);
			WriteMat4(_uboFloats, 48, invCamXf);
			_uboFloats[64] = snap.SunDir.X;
			_uboFloats[65] = snap.SunDir.Y;
			_uboFloats[66] = snap.SunDir.Z;
			_uboFloats[67] = Mathf.Tan(Mathf.DegToRad(SunSoftness));
			_uboFloats[68] = snap.SunColor.R;
			_uboFloats[69] = snap.SunColor.G;
			_uboFloats[70] = snap.SunColor.B;
			_uboFloats[71] = snap.SunIntensity;
			_uboFloats[72] = snap.SkyTopColor.R;
			_uboFloats[73] = snap.SkyTopColor.G;
			_uboFloats[74] = snap.SkyTopColor.B;
			_uboFloats[75] = GiSkyBounce;
			_uboFloats[76] = snap.SkyHorizonColor.R;
			_uboFloats[77] = snap.SkyHorizonColor.G;
			_uboFloats[78] = snap.SkyHorizonColor.B;
			_uboFloats[79] = GiMaxDistance;
			_uboFloats[80] = rtSize.X;
			_uboFloats[81] = rtSize.Y;
			_uboFloats[82] = frameIdx;
			_uboFloats[83] = snap.HasSun ? 1f : 0f;
			_uboFloats[84] = SunSamples;
			_uboFloats[85] = AoSamples;
			_uboFloats[86] = AoRadius;
			_uboFloats[87] = Math.Min(snap.LightCount, MaxLocalLights);
			_uboFloats[88] = ReflectionStrength;
			_uboFloats[89] = snap.TlasNodes.Length > 0 && snap.Instances.Length > 0 ? snap.TlasNodes.Length : 0f;
			_uboFloats[90] = MaxTraceDistance;
			_uboFloats[91] = 0f;
			_uboFloats[92] = NormalBias;
			_uboFloats[93] = DistanceBiasScale;
			_uboFloats[94] = LocalLightSamples;
			_uboFloats[95] = LocalLightSoftness;
			_uboFloats[96] = AoFalloffPower;
			_uboFloats[97] = AoMaxDistance;
			_uboFloats[98] = GiSaturation;
			_uboFloats[99] = GiEmissiveBoost;
			_uboFloats[100] = ReflectionRoughnessCutoff;
			_uboFloats[101] = ReflectionMaxDistance;
			_uboFloats[102] = ReflectionRoughnessBlur;
			_uboFloats[103] = ReflectionFresnelPower;
			_uboFloats[105] = GiRadianceClamp;
			_uboFloats[106] = ShadowBias;
			_uboFloats[107] = (float)effPattern;
			_uboFloats[108] = effGiBounces;
			_uboFloats[109] = GiBounceDecay;
			_uboFloats[110] = effReflBounces;
			_uboFloats[111] = ReflectionBounceDecay;
			_uboFloats[112] = effRtgi ? GiStrength : 0f;
			_uboFloats[113] = ShadowMinRayDistance;
			_uboFloats[114] = Math.Clamp(GiFullBouncePaths, 1, 12);
			_uboFloats[115] = 0f;

			var traceUniforms = new Godot.Collections.Array<RDUniform>();
			using var uOut = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 0 };
			uOut.AddId(_rtTexA);
			using var uDepth = new RDUniform { UniformType = RenderingDevice.UniformType.SamplerWithTexture, Binding = 1 };
			uDepth.AddId(_samplerNearest); uDepth.AddId(depthTex);
			using var uNr = new RDUniform { UniformType = RenderingDevice.UniformType.SamplerWithTexture, Binding = 2 };
			uNr.AddId(_samplerNearest); uNr.AddId(nrTex);
			using var uBlas = new RDUniform { UniformType = RenderingDevice.UniformType.StorageBuffer, Binding = 3 };
			uBlas.AddId(_blasBuf);
			using var uTri = new RDUniform { UniformType = RenderingDevice.UniformType.StorageBuffer, Binding = 4 };
			uTri.AddId(_triBuf);
			using var uTlas = new RDUniform { UniformType = RenderingDevice.UniformType.StorageBuffer, Binding = 5 };
			uTlas.AddId(_tlasBuf);
			using var uInst = new RDUniform { UniformType = RenderingDevice.UniformType.StorageBuffer, Binding = 6 };
			uInst.AddId(_instBuf);
			using var uLights = new RDUniform { UniformType = RenderingDevice.UniformType.StorageBuffer, Binding = 7 };
			uLights.AddId(_lightBuf);
			using var uParams = new RDUniform { UniformType = RenderingDevice.UniformType.UniformBuffer, Binding = 8 };
			uParams.AddId(_uboBuf);
			using var uOutGi = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 9 };
			uOutGi.AddId(_rtGiA);
			using var uColorTex = new RDUniform { UniformType = RenderingDevice.UniformType.SamplerWithTexture, Binding = 10 };
			uColorTex.AddId(_samplerLinear); uColorTex.AddId(colorImage);
			using var uTriMat = new RDUniform { UniformType = RenderingDevice.UniformType.StorageBuffer, Binding = 11 };
			uTriMat.AddId(_triMatBuf);
			using var uAtlas = new RDUniform { UniformType = RenderingDevice.UniformType.SamplerWithTexture, Binding = 12 };
			uAtlas.AddId(_samplerAtlas); uAtlas.AddId(_matAtlasTex);

			traceUniforms.Add(uOut);
			traceUniforms.Add(uDepth);
			traceUniforms.Add(uNr);
			traceUniforms.Add(uBlas);
			traceUniforms.Add(uTri);
			traceUniforms.Add(uTlas);
			traceUniforms.Add(uInst);
			traceUniforms.Add(uLights);
			traceUniforms.Add(uParams);
			traceUniforms.Add(uOutGi);
			traceUniforms.Add(uColorTex);
			traceUniforms.Add(uTriMat);
			traceUniforms.Add(uAtlas);

			var traceSet = UniformSetCacheRD.GetCache(_traceShader, 0, traceUniforms);

			if (effPattern == TracePatternMode.Full)
			{
				_uboFloats[104] = baseFlags;
				Buffer.BlockCopy(_uboFloats, 0, _uboBytes, 0, _uboBytes.Length);
				rd.BufferUpdate(_uboBuf, 0, (uint)_uboBytes.Length, _uboBytes);

				long cl = rd.ComputeListBegin();
				rd.ComputeListBindComputePipeline(cl, _tracePipe);
				rd.ComputeListBindUniformSet(cl, traceSet, 0);
				rd.ComputeListDispatch(cl, rtGx, rtGy, 1);
				rd.ComputeListEnd();
			}
			else if (shadowsFullRate)
			{
				_uboFloats[104] = baseFlags | (1u << 8);
				Buffer.BlockCopy(_uboFloats, 0, _uboBytes, 0, _uboBytes.Length);
				rd.BufferUpdate(_uboBuf, 0, (uint)_uboBytes.Length, _uboBytes);

				long clA = rd.ComputeListBegin();
				rd.ComputeListBindComputePipeline(clA, _tracePipe);
				rd.ComputeListBindUniformSet(clA, traceSet, 0);
				rd.ComputeListDispatch(clA, rtGx, rtGy, 1);
				rd.ComputeListEnd();

				if (effRtao || effRtgi || effRefl)
				{
					_uboFloats[104] = baseFlags | (2u << 8);
					Buffer.BlockCopy(_uboFloats, 0, _uboBytes, 0, _uboBytes.Length);
					rd.BufferUpdate(_uboBuf, 0, (uint)_uboBytes.Length, _uboBytes);

					long clB = rd.ComputeListBegin();
					rd.ComputeListBindComputePipeline(clB, _tracePipe);
					rd.ComputeListBindUniformSet(clB, traceSet, 0);
					rd.ComputeListDispatch(clB, gxPacked, gyPacked, 1);
					rd.ComputeListEnd();
				}
			}
			else
			{
				_uboFloats[104] = baseFlags | (3u << 8);
				Buffer.BlockCopy(_uboFloats, 0, _uboBytes, 0, _uboBytes.Length);
				rd.BufferUpdate(_uboBuf, 0, (uint)_uboBytes.Length, _uboBytes);

				long cl = rd.ComputeListBegin();
				rd.ComputeListBindComputePipeline(cl, _tracePipe);
				rd.ComputeListBindUniformSet(cl, traceSet, 0);
				rd.ComputeListDispatch(cl, gxPacked, gyPacked, 1);
				rd.ComputeListEnd();
			}

			if (profiling) rd.CaptureTimestamp(ProfStamp[1]);

			// -----------------------------------------------------------------
			// PASS 2: SVGF Temporal Reprojection + Firefly Rejection at rtSize
			// -----------------------------------------------------------------
			Rid histReadRt = _histParity == 0 ? _histRt0 : _histRt1;
			Rid histWriteRt = _histParity == 0 ? _histRt1 : _histRt0;
			Rid histReadGi = _histParity == 0 ? _histGi0 : _histGi1;
			Rid histWriteGi = _histParity == 0 ? _histGi1 : _histGi0;
			Rid histReadMeta = _histParity == 0 ? _histMeta0 : _histMeta1;
			Rid histWriteMeta = _histParity == 0 ? _histMeta1 : _histMeta0;

			WriteMat4(_tempUboFloats, 0, invProj);
			WriteMat4(_tempUboFloats, 16, camXf);
			WriteMat4(_tempUboFloats, 32, _hasPrevFrame ? _prevViewProj : curViewProj);
			_tempUboFloats[48] = rtSize.X;
			_tempUboFloats[49] = rtSize.Y;
			_tempUboFloats[50] = TemporalBlend;
			_tempUboFloats[51] = (_hasPrevFrame && view == 0) ? 1f : 0f;
			_tempUboFloats[52] = TemporalVarianceClamp;
			_tempUboFloats[53] = TemporalDepthReject;
			_tempUboFloats[54] = TemporalNormalReject;
			_tempUboFloats[55] = effTemporal ? (effPixelPerfect ? 2f : 1f) : 0f;
			_tempUboFloats[56] = frameIdx;
			_tempUboFloats[57] = (float)effPattern;
			_tempUboFloats[58] = shadowsFullRate ? 1f : 0f;
			_tempUboFloats[59] = EnableFireflyFilter ? FireflyClamp : 0f;
			Buffer.BlockCopy(_tempUboFloats, 0, _tempUboBytes, 0, _tempUboBytes.Length);
			rd.BufferUpdate(_tempUboBuf, 0, (uint)_tempUboBytes.Length, _tempUboBytes);

			var tempUniforms = new Godot.Collections.Array<RDUniform>();
			using var tuCurRt = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 0 };
			tuCurRt.AddId(_rtTexA);
			using var tuCurGi = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 1 };
			tuCurGi.AddId(_rtGiA);
			using var tuPrevRt = new RDUniform { UniformType = RenderingDevice.UniformType.SamplerWithTexture, Binding = 2 };
			tuPrevRt.AddId(_samplerLinear); tuPrevRt.AddId(histReadRt);
			using var tuPrevGi = new RDUniform { UniformType = RenderingDevice.UniformType.SamplerWithTexture, Binding = 3 };
			tuPrevGi.AddId(_samplerLinear); tuPrevGi.AddId(histReadGi);
			using var tuPrevMeta = new RDUniform { UniformType = RenderingDevice.UniformType.SamplerWithTexture, Binding = 4 };
			tuPrevMeta.AddId(_samplerNearest); tuPrevMeta.AddId(histReadMeta);
			using var tuDepth = new RDUniform { UniformType = RenderingDevice.UniformType.SamplerWithTexture, Binding = 5 };
			tuDepth.AddId(_samplerNearest); tuDepth.AddId(depthTex);
			using var tuNr = new RDUniform { UniformType = RenderingDevice.UniformType.SamplerWithTexture, Binding = 6 };
			tuNr.AddId(_samplerNearest); tuNr.AddId(nrTex);
			using var tuOutRt = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 7 };
			tuOutRt.AddId(histWriteRt);
			using var tuOutGi = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 8 };
			tuOutGi.AddId(histWriteGi);
			using var tuOutMeta = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 9 };
			tuOutMeta.AddId(histWriteMeta);
			using var tuParams = new RDUniform { UniformType = RenderingDevice.UniformType.UniformBuffer, Binding = 10 };
			tuParams.AddId(_tempUboBuf);

			tempUniforms.Add(tuCurRt);
			tempUniforms.Add(tuCurGi);
			tempUniforms.Add(tuPrevRt);
			tempUniforms.Add(tuPrevGi);
			tempUniforms.Add(tuPrevMeta);
			tempUniforms.Add(tuDepth);
			tempUniforms.Add(tuNr);
			tempUniforms.Add(tuOutRt);
			tempUniforms.Add(tuOutGi);
			tempUniforms.Add(tuOutMeta);
			tempUniforms.Add(tuParams);

			var tempSet = UniformSetCacheRD.GetCache(_tempShader, 0, tempUniforms);
			long tcl = rd.ComputeListBegin();
			rd.ComputeListBindComputePipeline(tcl, _tempPipe);
			rd.ComputeListBindUniformSet(tcl, tempSet, 0);
			rd.ComputeListDispatch(tcl, rtGx, rtGy, 1);
			rd.ComputeListEnd();

			if (view == 0)
			{
				_prevViewProj = curViewProj;
				_hasPrevFrame = true;
				_histParity ^= 1;
				_vs.PrevViewProj = curViewProj;
				_vs.HasPrev = true;
				_vs.Parity = _histParity;
			}

			if (profiling) rd.CaptureTimestamp(ProfStamp[2]);

			// -----------------------------------------------------------------
			// PASS 3A: Fast 13-Tap SVGF À-Trous Denoiser at rtSize
			// -----------------------------------------------------------------
			float compSh = effShadows ? ShadowStrength : 0f;
			float compAo = effRtao ? AoStrength : 0f;
			float compGi = (effRtgi || effRefl) ? 1.0f : 0f;
			int passes = DenoiserMode == DenoiserModeEnum.Off ? 0 : Math.Clamp(DenoisePasses, 0, 5);

			Rid finalRt = histWriteRt;
			Rid finalGi = histWriteGi;

			if (passes == 0)
			{
				if (!needsUpsample)
					RunDenoisePass(rd, colorImage, histWriteRt, _rtTexA, histWriteGi, _rtGiA, nrTex, rtSize, rtGx, rtGy, 0, true, activeDebug, compSh, compAo, compGi, snap);
			}
			else
			{
				Rid srcRt = histWriteRt;
				Rid srcGi = histWriteGi;
				Rid dstRt = _rtTexA;
				Rid dstGi = _rtGiA;

				for (int p = 0; p < passes; p++)
				{
					bool isLast = (p == passes - 1);
					bool compositeHere = isLast && !needsUpsample;
					int stepPx = Math.Max(1, Mathf.RoundToInt((1 << p) * DenoiseKernelScale));
					if (effPixelPerfect) stepPx = -stepPx;
					RunDenoisePass(rd, colorImage, srcRt, dstRt, srcGi, dstGi, nrTex, rtSize, rtGx, rtGy, stepPx, compositeHere, activeDebug, compSh, compAo, compGi, snap);
					finalRt = dstRt;
					finalGi = dstGi;
					srcRt = dstRt;
					srcGi = dstGi;
					dstRt = (dstRt == _rtTexA) ? _rtTexB : _rtTexA;
					dstGi = (dstGi == _rtGiA) ? _rtGiB : _rtGiA;
				}
			}

			if (profiling) rd.CaptureTimestamp(ProfStamp[3]);

			// -----------------------------------------------------------------
			// PASS 3B: Edge-Aware Joint Bilateral Upsample + Composite at fullSize
			// -----------------------------------------------------------------
			if (needsUpsample)
			{
				RunUpsampleComposite(rd, colorImage, finalRt, finalGi, depthTex, nrTex, invProj, fullSize, rtSize, fullGx, fullGy, activeDebug, compSh, compAo, compGi, snap);
			}
			if (profiling) rd.CaptureTimestamp(ProfStamp[4]);
		}
		if (ProfileGpu) ReadGpuProfile(rd);
	}

	static readonly string[] ProfStamp = { "RTFX begin", "RTFX trace", "RTFX temporal", "RTFX denoise", "RTFX end" };
	static readonly string[] ProfLabel = { "trace", "temporal", "denoise", "upsample+composite" };
	readonly double[] _profAccum = new double[4];
	int _profSamples;
	int _profileMaxPixels;
	ulong _profLastPrintMs;

	// Timestamps read here are the ones captured on an earlier frame that the GPU has finished.
	void ReadGpuProfile(RenderingDevice rd)
	{
		uint count = rd.GetCapturedTimestampsCount();
		var t = new ulong[5];
		int found = 0;
		for (uint i = 0; i < count && found < 5; i++)
		{
			if (rd.GetCapturedTimestampName(i) == ProfStamp[found])
				t[found++] = rd.GetCapturedTimestampGpuTime(i);
		}
		if (found == 5)
		{
			for (int k = 0; k < 4; k++) _profAccum[k] += (t[k + 1] - t[k]) / 1e6;
			_profSamples++;
		}
		ulong now = Time.GetTicksMsec();
		if (now - _profLastPrintMs < 2000) return;
		_profLastPrintMs = now;
		if (_profSamples > 0)
		{
			var sb = new System.Text.StringBuilder($"[RayTracedEffects] GPU ms (avg of {_profSamples} frames, {_vs?.Size.X}x{_vs?.Size.Y} rt):");
			double total = 0;
			for (int k = 0; k < 4; k++) { double ms = _profAccum[k] / _profSamples; total += ms; sb.Append($" {ProfLabel[k]} {ms:0.000}"); }
			sb.Append($" | total {total:0.000}");
			GD.Print(sb.ToString());
		}
		Array.Clear(_profAccum);
		_profSamples = 0;
		_profileMaxPixels = 0;
	}

	void RunDenoisePass(RenderingDevice rd, Rid colorImage, Rid srcRt, Rid dstRt, Rid srcGi, Rid dstGi, Rid nrTex, Vector2I size, uint gx, uint gy, int stepPx, bool isFinal, DebugMode activeDebug, float compSh, float compAo, float compGi, in RayTraceScene.Snapshot snap)
	{
		var uniforms = new Godot.Collections.Array<RDUniform>();
		using var uCol = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 0 };
		uCol.AddId(colorImage);
		using var uSrc = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 1 };
		uSrc.AddId(srcRt);
		using var uDst = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 2 };
		uDst.AddId(dstRt);
		using var uNr = new RDUniform { UniformType = RenderingDevice.UniformType.SamplerWithTexture, Binding = 3 };
		uNr.AddId(_samplerNearest); uNr.AddId(nrTex);
		using var uSrcGi = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 4 };
		uSrcGi.AddId(srcGi);
		using var uDstGi = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 5 };
		uDstGi.AddId(dstGi);
		uniforms.Add(uCol);
		uniforms.Add(uSrc);
		uniforms.Add(uDst);
		uniforms.Add(uNr);
		uniforms.Add(uSrcGi);
		uniforms.Add(uDstGi);

		_pushFloats[0] = size.X;
		_pushFloats[1] = size.Y;
		_pushFloats[2] = stepPx;
		_pushFloats[3] = isFinal ? 1f : 0f;
		_pushFloats[4] = compSh;
		_pushFloats[5] = compAo;
		_pushFloats[6] = (float)activeDebug;
		_pushFloats[7] = compGi;
		_pushFloats[8] = DenoiseDepthSensitivity;
		_pushFloats[9] = DenoiseNormalPower;
		_pushFloats[10] = ShadowDarkness;
		_pushFloats[11] = ShadowLitMaskThreshold;
		_pushFloats[12] = SplitPosition;
		_pushFloats[13] = SplitDividerColor.R;
		_pushFloats[14] = SplitDividerColor.G;
		_pushFloats[15] = SplitDividerColor.B;
		_pushFloats[16] = (BlendWithFog && snap.FogEnabled) ? (snap.FogMode == 1 ? 2f : 1f) : 0f;
		_pushFloats[17] = snap.FogDensity;
		_pushFloats[18] = snap.FogDepthBegin;
		_pushFloats[19] = snap.FogDepthEnd;
		_pushFloats[20] = snap.FogDepthCurve;
		_pushFloats[21] = (BlendWithFog && snap.VolFogEnabled) ? snap.VolFogDensity : 0f;
		_pushFloats[22] = snap.VolFogLength;
		_pushFloats[23] = (float)DenoiserMode;
		_pushFloats[24] = DenoiseLumaSensitivity;
		_pushFloats[25] = DisocclusionBlurBoost;
		_pushFloats[26] = ReflectionDenoiseTightness;
		_pushFloats[27] = 0f;
		Buffer.BlockCopy(_pushFloats, 0, _pushBytes, 0, _pushBytes.Length);

		var set = UniformSetCacheRD.GetCache(_denoiseShader, 0, uniforms);
		long cl = rd.ComputeListBegin();
		rd.ComputeListBindComputePipeline(cl, _denoisePipe);
		rd.ComputeListBindUniformSet(cl, set, 0);
		rd.ComputeListSetPushConstant(cl, _pushBytes, (uint)_pushBytes.Length);
		rd.ComputeListDispatch(cl, gx, gy, 1);
		rd.ComputeListEnd();
	}

	void RunUpsampleComposite(RenderingDevice rd, Rid colorImage, Rid srcRt, Rid srcGi, Rid depthTex, Rid nrTex, Projection invProj, Vector2I fullSize, Vector2I rtSize, uint fullGx, uint fullGy, DebugMode activeDebug, float compSh, float compAo, float compGi, in RayTraceScene.Snapshot snap)
	{
		WriteMat4(_upUboFloats, 0, invProj);
		_upUboFloats[16] = fullSize.X;
		_upUboFloats[17] = fullSize.Y;
		_upUboFloats[18] = rtSize.X;
		_upUboFloats[19] = rtSize.Y;
		_upUboFloats[20] = compSh;
		_upUboFloats[21] = compAo;
		_upUboFloats[22] = (float)activeDebug;
		_upUboFloats[23] = compGi;
		_upUboFloats[24] = DenoiseDepthSensitivity;
		_upUboFloats[25] = DenoiseNormalPower;
		_upUboFloats[26] = ShadowDarkness;
		_upUboFloats[27] = ShadowLitMaskThreshold;
		_upUboFloats[28] = SplitPosition;
		_upUboFloats[29] = SplitDividerColor.R;
		_upUboFloats[30] = SplitDividerColor.G;
		_upUboFloats[31] = SplitDividerColor.B;
		_upUboFloats[32] = (BlendWithFog && snap.FogEnabled) ? (snap.FogMode == 1 ? 2f : 1f) : 0f;
		_upUboFloats[33] = snap.FogDensity;
		_upUboFloats[34] = snap.FogDepthBegin;
		_upUboFloats[35] = snap.FogDepthEnd;
		_upUboFloats[36] = snap.FogDepthCurve;
		_upUboFloats[37] = (BlendWithFog && snap.VolFogEnabled) ? snap.VolFogDensity : 0f;
		_upUboFloats[38] = snap.VolFogLength;
		_upUboFloats[39] = 0f;
		Buffer.BlockCopy(_upUboFloats, 0, _upUboBytes, 0, _upUboBytes.Length);
		rd.BufferUpdate(_upUboBuf, 0, (uint)_upUboBytes.Length, _upUboBytes);

		var uniforms = new Godot.Collections.Array<RDUniform>();
		using var uCol = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 0 };
		uCol.AddId(colorImage);
		using var uSrcRt = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 1 };
		uSrcRt.AddId(srcRt);
		using var uSrcGi = new RDUniform { UniformType = RenderingDevice.UniformType.Image, Binding = 2 };
		uSrcGi.AddId(srcGi);
		using var uDepth = new RDUniform { UniformType = RenderingDevice.UniformType.SamplerWithTexture, Binding = 3 };
		uDepth.AddId(_samplerNearest); uDepth.AddId(depthTex);
		using var uNr = new RDUniform { UniformType = RenderingDevice.UniformType.SamplerWithTexture, Binding = 4 };
		uNr.AddId(_samplerNearest); uNr.AddId(nrTex);
		using var uUp = new RDUniform { UniformType = RenderingDevice.UniformType.UniformBuffer, Binding = 5 };
		uUp.AddId(_upUboBuf);

		uniforms.Add(uCol);
		uniforms.Add(uSrcRt);
		uniforms.Add(uSrcGi);
		uniforms.Add(uDepth);
		uniforms.Add(uNr);
		uniforms.Add(uUp);

		var set = UniformSetCacheRD.GetCache(_upsampleShader, 0, uniforms);
		long cl = rd.ComputeListBegin();
		rd.ComputeListBindComputePipeline(cl, _upsamplePipe);
		rd.ComputeListBindUniformSet(cl, set, 0);
		rd.ComputeListDispatch(cl, fullGx, fullGy, 1);
		rd.ComputeListEnd();
	}
}
