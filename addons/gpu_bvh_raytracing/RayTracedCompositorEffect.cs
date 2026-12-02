using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Godot;

namespace GpuBvhRayTracing;

/// <summary>
/// Real-time 3D GPU BVH Ray Tracing pipeline implemented as a pure Godot 4.8 Forward+
/// <see cref="CompositorEffect"/> compute shader (no custom engine fork required).
/// Supports pixel-perfect or soft area-light Ray-Traced Shadows, 3D RTAO, multi-bounce RTGI,
/// multi-bounce Glossy Reflections (RTR), Checkerboard / Interlaced / Quarter-rate tracing,
/// and an SVGF-lite Temporal + multi-pass Edge-Aware À-Trous Denoiser.
/// Runs live in both the Godot Editor 3D viewport and runtime gameplay.
/// </summary>
[Tool]
[GlobalClass]
public partial class RayTracedCompositorEffect : CompositorEffect
{
	public enum QualityPreset
	{
		Custom,
		LowPerformance,
		MediumBalanced,
		HighCrisp,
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

	[ExportGroup("Quality & Performance")]
	/// <summary>Quickly configures sample counts, bounces, checkerboard/interlacing, and denoiser passes. Select Custom (default) to keep manual slider edits untouched.</summary>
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

	/// <summary>Pixel tracing pattern for massive GPU speedups. Checkerboard2x and Interlaced trace 50% of pixels per frame (~2x faster); Quarter2x2 traces 25% (~4x faster). Skipped pixels are seamlessly reconstructed via temporal reprojection + edge-aware fill.</summary>
	[Export] public TracePatternMode TracePattern = TracePatternMode.Checkerboard2x;

	/// <summary>When using Checkerboard, Interlaced, or Quarter2x2 patterns, keep pixel-perfect direct shadows traced at 100% full resolution (only 1 cheap ray) while optimizing expensive RTAO/RTGI/Reflections. Disable for maximum FPS.</summary>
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

	[ExportGroup("Ray-Traced Shadows")]
	/// <summary>Enable true 3D BVH ray-traced shadows from the directional sun and active local lights.</summary>
	[Export] public bool EnableShadows = true;

	/// <summary>Trace razor-sharp, 1-pixel exact hard ray-traced shadows directly from the BVH with zero spatial blur or temporal smear. Disable for soft area-light penumbras.</summary>
	[Export] public bool PixelPerfectShadows = true;

	/// <summary>Overall blend strength of ray-traced direct shadows onto lit surfaces.</summary>
	[Export(PropertyHint.Range, "0,1,0.02")] public float ShadowStrength = 0.85f;

	/// <summary>Maximum darkening depth inside fully occluded ray-traced shadows (higher = darker shadows, lower = brighter ambient fill).</summary>
	[Export(PropertyHint.Range, "0,1,0.02")] public float ShadowDarkness = 0.78f;

	/// <summary>Angular radius of the sun disk in degrees (used when PixelPerfectShadows is OFF). Larger values create softer penumbras away from contact points.</summary>
	[Export(PropertyHint.Range, "0.0,8.0,0.1")] public float SunSoftness = 1.5f;

	/// <summary>Number of stratified area-light shadow rays traced toward the sun per pixel per frame (used when PixelPerfectShadows is OFF; PixelPerfectShadows uses 1 exact pinpoint ray).</summary>
	[Export(PropertyHint.Range, "1,8,1")] public int SunSamples = 3;

	/// <summary>Trace dynamic 3D shadows for nearby SpotLight3D and OmniLight3D sources (flashlight, lantern, wall lamps).</summary>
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

	[ExportGroup("Ray-Traced Ambient Occlusion (RTAO)")]
	/// <summary>Enable true 3D BVH cosine-weighted hemisphere ambient occlusion for realistic crevices and contact shadows.</summary>
	[Export] public bool EnableRtao = true;

	/// <summary>Darkening intensity of 3D ray-traced ambient occlusion in corners, under furniture, and around small props.</summary>
	[Export(PropertyHint.Range, "0,1.5,0.02")] public float AoStrength = 0.85f;

	/// <summary>World-space sampling radius (meters) of RTAO/RTGI hemisphere rays. Smaller = tight micro-contacts; larger = broad room-corner shading.</summary>
	[Export(PropertyHint.Range, "0.1,4.0,0.05")] public float AoRadius = 1.25f;

	/// <summary>Number of stratified hemisphere rays traced per pixel per frame for RTAO and RTGI (multiplied ~6x by Temporal Accumulation).</summary>
	[Export(PropertyHint.Range, "1,12,1")] public int AoSamples = 3;

	/// <summary>Distance falloff exponent for RTAO hits. Higher values concentrate darkening tightly in contact crevices; lower values spread it softly.</summary>
	[Export(PropertyHint.Range, "0.5,3.0,0.05")] public float AoFalloffPower = 1.35f;

	/// <summary>Camera distance (meters) beyond which RTAO & RTGI rays stop tracing to save GPU time.</summary>
	[Export(PropertyHint.Range, "10,100,1")] public float AoMaxDistance = 42.0f;

	// =========================================================================
	// Multi-Bounce Ray-Traced Global Illumination (RTGI)
	// =========================================================================

	[ExportGroup("Global Illumination (RTGI)")]
	/// <summary>Enable shadow-checked ray-traced diffuse color bleeding from sunlit walls, flashlight-lit surfaces, and glowing emissives (zero light bleeding into dark rooms).</summary>
	[Export] public bool EnableRtgi = true;

	/// <summary>Number of diffuse light bounces traced per GI ray (1 = single-bounce color bleed, 2-4 = deeper multi-bounce indirect lighting around corners; higher values cost more GPU).</summary>
	[Export(PropertyHint.Range, "1,4,1")] public int GiBounces = 1;

	/// <summary>Energy retention multiplier for each additional GI bounce (2nd, 3rd, 4th bounce). Keeps multi-bounce lighting physically grounded.</summary>
	[Export(PropertyHint.Range, "0.2,1.0,0.05")] public float GiBounceDecay = 0.75f;

	/// <summary>Overall intensity of ray-traced indirect diffuse color bounce.</summary>
	[Export(PropertyHint.Range, "0,2.0,0.05")] public float GiStrength = 0.45f;

	/// <summary>Color saturation multiplier for bounced indirect light (1.0 = physically neutral, >1.0 = richer color bleed).</summary>
	[Export(PropertyHint.Range, "0,2.0,0.05")] public float GiSaturation = 1.15f;

	/// <summary>Extra indirect bounce multiplier for emissive surfaces (glowing buttons, signs, bulbs).</summary>
	[Export(PropertyHint.Range, "0,3.0,0.05")] public float GiEmissiveBoost = 1.0f;

	/// <summary>Maximum HDR radiance clamp for combined RTGI + reflections to prevent fireflies and excessive bloom.</summary>
	[Export(PropertyHint.Range, "0.2,4.0,0.05")] public float GiRadianceClamp = 1.5f;

	// =========================================================================
	// Multi-Bounce Ray-Traced Glossy Reflections (RTR)
	// =========================================================================

	[ExportGroup("Ray-Traced Reflections (RTR)")]
	/// <summary>Enable 3D BVH glossy reflections on smooth and metallic surfaces (doors, levers, pipes, glass, weapons).</summary>
	[Export] public bool EnableReflections = true;

	/// <summary>Number of specular reflection bounces traced per pixel (1 = direct reflections, 2-4 = reflections inside reflections on glossy/metallic corridors).</summary>
	[Export(PropertyHint.Range, "1,4,1")] public int ReflectionBounces = 1;

	/// <summary>Energy retention per additional reflection bounce (controls how bright secondary reflections appear).</summary>
	[Export(PropertyHint.Range, "0.1,0.95,0.05")] public float ReflectionBounceDecay = 0.65f;

	/// <summary>Overall visibility/intensity of ray-traced glossy reflections (independent of GI Strength).</summary>
	[Export(PropertyHint.Range, "0,2.5,0.05")] public float ReflectionStrength = 0.85f;

	/// <summary>Roughness cutoff above which reflection rays are skipped (0.0 = mirrors only, 1.0 = all surfaces). Keep around 0.45-0.60 so matte walls stay matte while metals/glass reflect cleanly.</summary>
	[Export(PropertyHint.Range, "0.05,1.0,0.02")] public float ReflectionRoughnessCutoff = 0.55f;

	/// <summary>Maximum travel distance (meters) of reflection rays before sampling the procedural horror sky gradient.</summary>
	[Export(PropertyHint.Range, "4,60,1")] public float ReflectionMaxDistance = 22.0f;

	/// <summary>Glossy cone scatter factor scaled by roughness² so rougher metals show softer blurred reflections.</summary>
	[Export(PropertyHint.Range, "0.0,0.6,0.02")] public float ReflectionRoughnessBlur = 0.22f;

	/// <summary>Schlick Fresnel exponent controlling how strongly reflections brighten at grazing viewing angles.</summary>
	[Export(PropertyHint.Range, "1.0,8.0,0.2")] public float ReflectionFresnelPower = 4.0f;

	/// <summary>Trace an extra shadow ray at reflection hit points so reflected surfaces accurately show sun/shadow contrast.</summary>
	[Export] public bool ReflectionShadowCheck = true;

	// =========================================================================
	// Temporal & Spatial Denoiser (SVGF-Lite)
	// =========================================================================

	[ExportGroup("Denoiser (SVGF-Lite)")]
	/// <summary>Reproject and accumulate samples across frames using world-space motion. Essential for Checkerboard/Interlaced modes and eliminates noise (~6x effective samples) at tiny GPU cost.</summary>
	[Export] public bool EnableTemporal = true;

	/// <summary>Temporal history accumulation weight (0.85-0.92 = buttery smooth static noise; lower = snappier response on fast-moving flashlights/doors).</summary>
	[Export(PropertyHint.Range, "0.0,0.96,0.01")] public float TemporalBlend = 0.87f;

	/// <summary>3x3 neighborhood variance clamping factor (SVGF/TAA-style). Lower values kill ghosting/trails faster; higher values allow smoother temporal convergence.</summary>
	[Export(PropertyHint.Range, "0.5,4.0,0.05")] public float TemporalVarianceClamp = 1.4f;

	/// <summary>Relative linear depth difference threshold for disocclusion rejection when moving past foreground edges.</summary>
	[Export(PropertyHint.Range, "0.005,0.15,0.005")] public float TemporalDepthReject = 0.035f;

	/// <summary>Minimum dot product between current and previous world normals required to accept reprojected history.</summary>
	[Export(PropertyHint.Range, "0.5,0.99,0.01")] public float TemporalNormalReject = 0.90f;

	/// <summary>Number of edge-aware À-Trous bilateral spatial filter passes (steps 1, 2, 4, 8, 16). 3 passes cleanly removes remaining noise while keeping edges razor-sharp.</summary>
	[Export(PropertyHint.Range, "0,5,1")] public int DenoisePasses = 3;

	/// <summary>Edge-stopping depth sensitivity for spatial denoising. Higher values prevent shadows/AO from bleeding across depth discontinuities.</summary>
	[Export(PropertyHint.Range, "0.5,10.0,0.1")] public float DenoiseDepthSensitivity = 3.0f;

	/// <summary>Edge-stopping normal sharpness exponent for spatial denoising. Higher values keep 90° room corners crisp.</summary>
	[Export(PropertyHint.Range, "2.0,64.0,1.0")] public float DenoiseNormalPower = 20.0f;

	/// <summary>Multiplier on the À-Trous spatial filter stride (1.0 = standard 1,2,4,8; >1.0 = wider smoothing radius).</summary>
	[Export(PropertyHint.Range, "0.5,2.0,0.05")] public float DenoiseKernelScale = 1.0f;

	// =========================================================================
	// Debug & Visualization
	// =========================================================================

	[ExportGroup("Debug & Visualization")]
	/// <summary>Visualize individual ray-tracing buffers or live Split Compare (Left = RT ON, Right = RT OFF). Also cyclable in-game with F8.</summary>
	[Export] public DebugMode Debug = DebugMode.Final;

	/// <summary>Horizontal divider position (0..1) when Debug is set to SplitCompare.</summary>
	[Export(PropertyHint.Range, "0.05,0.95,0.01")] public float SplitPosition = 0.5f;

	/// <summary>Divider line color used in SplitCompare mode.</summary>
	[Export] public Color SplitDividerColor = new(1.0f, 0.72f, 0.22f);

	/// <summary>Optional runtime debug override toggled via F8 in-game without mutating the .tres resource.</summary>
	public static DebugMode? RuntimeDebugOverride { get; set; }

	/// <summary>True when the RT compute pipeline executed on the most recent rendered frame.</summary>
	public static bool LastFrameActive { get; private set; }

	void ApplyPreset(QualityPreset preset)
	{
		switch (preset)
		{
			case QualityPreset.LowPerformance:
				TracePattern = TracePatternMode.Quarter2x2; KeepShadowsFullRate = true;
				SunSamples = 1; LocalLightSamples = 1; MaxLocalLights = 3;
				AoSamples = 2; AoMaxDistance = 28f; GiBounces = 1;
				EnableReflections = false; ReflectionBounces = 1;
				EnableTemporal = true; TemporalBlend = 0.90f; DenoisePasses = 2;
				break;
			case QualityPreset.MediumBalanced:
				TracePattern = TracePatternMode.Checkerboard2x; KeepShadowsFullRate = true;
				SunSamples = 2; LocalLightSamples = 1; MaxLocalLights = 4;
				AoSamples = 2; AoMaxDistance = 36f; GiBounces = 1;
				EnableReflections = true; ReflectionBounces = 1; ReflectionShadowCheck = false; ReflectionMaxDistance = 16f;
				EnableTemporal = true; TemporalBlend = 0.88f; DenoisePasses = 3;
				break;
			case QualityPreset.HighCrisp:
				TracePattern = TracePatternMode.Checkerboard2x; KeepShadowsFullRate = true;
				SunSamples = 3; LocalLightSamples = 2; MaxLocalLights = 6;
				AoSamples = 4; AoMaxDistance = 45f; GiBounces = 2;
				EnableReflections = true; ReflectionBounces = 2; ReflectionShadowCheck = true; ReflectionMaxDistance = 24f;
				EnableTemporal = true; TemporalBlend = 0.87f; DenoisePasses = 3;
				break;
			case QualityPreset.UltraCinematic:
				TracePattern = TracePatternMode.Full; KeepShadowsFullRate = true;
				SunSamples = 5; LocalLightSamples = 3; MaxLocalLights = 8;
				AoSamples = 6; AoMaxDistance = 65f; GiBounces = 3;
				EnableReflections = true; ReflectionBounces = 3; ReflectionShadowCheck = true; ReflectionMaxDistance = 36f;
				EnableTemporal = true; TemporalBlend = 0.90f; DenoisePasses = 4;
				break;
		}
	}

	// =========================================================================
	// PASS 1: Stratified GPU BVH Ray Trace (Shadows + RTAO + Multi-Bounce RTGI/RTR)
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
	vec4 v0; // xyz = v0, w = linear color R
	vec4 e1; // xyz = e1, w = linear color G
	vec4 e2; // xyz = e2, w = linear color B
};

struct Instance {
	vec4 r0; // world->local inverse matrix rows
	vec4 r1;
	vec4 r2;
	vec4 bmin_blas; // xyz = world min, w = uintBitsToFloat(blas_root)
	vec4 bmax_flags; // xyz = world max, w = uintBitsToFloat(flags)
};

struct Light {
	vec4 pos_range;      // xyz = pos, w = range
	vec4 dir_cos;        // xyz = forward dir, w = cos(outer) or -2 for omni
	vec4 lumens_radius;  // x = physical lumens, w = area radius
};

layout(std430, set = 0, binding = 3) readonly buffer BlasBuf { BvhNode blas_nodes[]; };
layout(std430, set = 0, binding = 4) readonly buffer TriBuf  { Tri triangles[]; };
layout(std430, set = 0, binding = 5) readonly buffer TlasBuf { BvhNode tlas_nodes[]; };
layout(std430, set = 0, binding = 6) readonly buffer InstBuf { Instance instances[]; };
layout(std430, set = 0, binding = 7) readonly buffer LightBuf { Light lights[]; };

layout(std140, set = 0, binding = 8) uniform Params {
	mat4 inv_proj;
	mat4 cam_xf;
	mat4 proj;
	mat4 inv_cam_xf;
	vec4 sun_dir_soft;   // xyz = towards sun, w = tan(softness_rad)
	vec4 p0;             // x = width, y = height, z = frame, w = has_sun
	vec4 p1;             // x = sun_samples, y = ao_samples, z = ao_radius, w = light_count
	vec4 p2;             // x = refl_strength, y = tlas_count, z = max_trace_dist, w = sun_intensity
	vec4 p3;             // x = normal_bias, y = dist_bias_scale, z = local_samples, w = local_softness
	vec4 p4;             // x = ao_falloff_pow, y = ao_max_dist, z = gi_sat, w = gi_emissive_boost
	vec4 p5;             // x = refl_rough_cut, y = refl_max_dist, z = refl_blur, w = refl_fresnel
	vec4 p6;             // x = flags_mask, y = gi_clamp, z = shadow_bias, w = trace_pattern
	vec4 p7;             // x = gi_bounces, y = gi_bounce_decay, z = refl_bounces, w = refl_bounce_decay
	vec4 p8;             // x = gi_strength, y = shadow_min_t, z = unused, w = unused
} u;

layout(rgba16f, set = 0, binding = 9) uniform restrict writeonly image2D out_gi;

// Decodes Godot 4 Forward+'s packed normal_roughness.w channel (folds roughness into [0, 127/255] with upper-half flag bit)
float decode_godot_roughness(float w) {
	if (w > 0.5) w = 1.0 - w;
	return clamp(w / (127.0 / 255.0), 0.02, 1.0);
}

// Interleaved Gradient Noise (blue-noise-like spatial distribution for ultra-low variance)
float ign(vec2 p, float frame) {
	p += 5.588238 * fract(frame * 0.61803399);
	return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

// Stratified R2 low-discrepancy sequence shifted per pixel & frame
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

float hit_aabb_t(vec3 ro, vec3 inv_d, vec3 bmin, vec3 bmax, float t_min, float t_max) {
	vec3 t0 = (bmin - ro) * inv_d;
	vec3 t1 = (bmax - ro) * inv_d;
	vec3 lo = min(t0, t1);
	vec3 hi = max(t0, t1);
	float tn = max(max(lo.x, lo.y), max(lo.z, t_min));
	float tf = min(min(hi.x, hi.y), min(hi.z, t_max));
	return tf >= tn ? tn : 1e30;
}

bool hit_tri(vec3 ro, vec3 rd, Tri tr, float t_min, float t_max, out float out_t) {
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
		return true;
	}
	return false;
}

// Ordered near-child-first BLAS any-hit traversal
bool trace_blas_any(uint blas_root, vec3 ro, vec3 rd, float t_min, float t_max) {
	vec3 inv_d = 1.0 / (rd + vec3(lessThan(abs(rd), vec3(1e-7))) * 1e-7);
	BvhNode root = blas_nodes[blas_root];
	if (hit_aabb_t(ro, inv_d, root.bmin_left.xyz, root.bmax_cnt.xyz, t_min, t_max) > 1e29)
		return false;
	uint stack[24];
	int sp = 0;
	stack[sp++] = blas_root;
	while (sp > 0) {
		BvhNode node = blas_nodes[stack[--sp]];
		uint cnt = floatBitsToUint(node.bmax_cnt.w);
		uint first = floatBitsToUint(node.bmin_left.w);
		if (cnt > 0u) {
			for (uint i = 0u; i < cnt; i++) {
				float t;
				if (hit_tri(ro, rd, triangles[first + i], t_min, t_max, t))
					return true;
			}
		} else if (sp < 22) {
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

// Ordered near-child-first BLAS closest-hit traversal with stack-distance pruning
float trace_blas_closest(uint blas_root, vec3 ro, vec3 rd, float t_min, float t_max, inout vec3 hit_col, inout vec3 hit_local_n, out bool did_hit) {
	did_hit = false;
	vec3 inv_d = 1.0 / (rd + vec3(lessThan(abs(rd), vec3(1e-7))) * 1e-7);
	BvhNode root = blas_nodes[blas_root];
	float best = t_max;
	float rt = hit_aabb_t(ro, inv_d, root.bmin_left.xyz, root.bmax_cnt.xyz, t_min, best);
	if (rt >= best) return best;

	uint stack[24];
	float tstack[24];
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
				float t;
				Tri tr = triangles[first + i];
				if (hit_tri(ro, rd, tr, t_min, best, t)) {
					best = t;
					hit_col = vec3(tr.v0.w, tr.e1.w, tr.e2.w);
					hit_local_n = cross(tr.e1.xyz, tr.e2.xyz);
					did_hit = true;
				}
			}
		} else if (sp < 22) {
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

// Ordered near-child-first TLAS any-hit traversal
bool trace_scene_any(vec3 ro, vec3 rd, float t_min, float t_max) {
	if (u.p2.y < 0.5) return false;
	vec3 inv_d = 1.0 / (rd + vec3(lessThan(abs(rd), vec3(1e-7))) * 1e-7);
	BvhNode root = tlas_nodes[0u];
	if (hit_aabb_t(ro, inv_d, root.bmin_left.xyz, root.bmax_cnt.xyz, t_min, t_max) > 1e29)
		return false;
	uint stack[24];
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
		} else if (sp < 22) {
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

// Ordered near-child-first TLAS closest-hit traversal with stack-distance pruning
float trace_scene_closest(vec3 ro, vec3 rd, float t_min, float t_max, out vec3 hit_col, out vec3 hit_world_n) {
	hit_col = vec3(0.0);
	hit_world_n = vec3(0.0, 1.0, 0.0);
	if (u.p2.y < 0.5) return t_max;
	vec3 inv_d = 1.0 / (rd + vec3(lessThan(abs(rd), vec3(1e-7))) * 1e-7);
	BvhNode root = tlas_nodes[0u];
	float best = t_max;
	float rt = hit_aabb_t(ro, inv_d, root.bmin_left.xyz, root.bmax_cnt.xyz, t_min, best);
	if (rt >= best) return best;

	uint stack[24];
	float tstack[24];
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
				best = trace_blas_closest(floatBitsToUint(inst.bmin_blas.w), lo, ld, t_min, best, hit_col, ln, did_hit);
				if (did_hit) {
					vec3 wn = normalize(inst.r0.xyz * ln.x + inst.r1.xyz * ln.y + inst.r2.xyz * ln.z + vec3(1e-7));
					if (dot(wn, rd) > 0.0) wn = -wn;
					hit_world_n = wn;
				}
			}
		} else if (sp < 22) {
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

// Evaluates true shadow-checked direct illumination (sun + active local lights) at a bounce hit point
float eval_hit_direct_lit(vec3 hit_pos, vec3 hit_n, vec3 sdir, float sun_present, float max_dist, int lcount) {
	float lit = 0.0;
	vec3 hit_ro = hit_pos + hit_n * 0.02;
	if (sun_present > 0.001) {
		float h_ndl = dot(hit_n, sdir);
		if (h_ndl > 0.02 && !trace_scene_any(hit_ro, sdir, 0.015, max_dist)) {
			lit += sun_present * h_ndl * 0.95;
		}
	}
	for (int li = 0; li < lcount; li++) {
		Light L = lights[li];
		vec3 h_to_l = L.pos_range.xyz - hit_pos;
		float hd = length(h_to_l);
		if (hd <= 0.05 || hd >= L.pos_range.w) continue;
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
		float hwin = clamp(1.0 - hdr * hdr * hdr * hdr, 0.0, 1.0);
		float hden = (is_sp ? 3.1415926 : 12.5663706) * (hd * hd + 0.15);
		float hlux = (L.lumens_radius.x / hden) * hwin * hwin * h_ndl * sp_att;
		if (hlux > 8.0 && !trace_scene_any(hit_ro, h_ldir, 0.015, max(hd - 0.08, 0.02))) {
			lit += clamp(hlux / 350.0, 0.0, 1.4);
		}
	}
	return lit;
}

// Maps packed warp-coherent thread ID directly to exact active Checkerboard / Interlaced / Quarter2x2 pixel
ivec2 unpack_pixel(ivec2 tid, int frame_i, int pattern) {
	if (pattern == 1) return ivec2(tid.x * 2 + ((tid.y + frame_i) & 1), tid.y); // Checkerboard 2x (50%)
	if (pattern == 2) return ivec2(tid.x, tid.y * 2 + (frame_i & 1));           // Horizontal Interlacing (50%)
	if (pattern == 3) return ivec2(tid.x * 2 + (frame_i & 1), tid.y);           // Vertical Interlacing (50%)
	if (pattern == 4) {
		int order[4] = int[4](0, 3, 1, 2);
		int c = order[frame_i & 3];
		return ivec2(tid.x * 2 + (c & 1), tid.y * 2 + ((c >> 1) & 1));          // Quarter 2x2 (25%)
	}
	return tid;
}

void main() {
	ivec2 sz = ivec2(u.p0.xy);
	uint flags = uint(u.p6.x + 0.5);
	int frame_i = int(u.p0.z);
	int pattern = int(u.p6.w + 0.5);
	// dispatch_mode encoded in flags bits 8..9:
	// 0 = Full (shadows + AO/GI/RTR at 100%)
	// 1 = ShadowOnlyFullRate (shadows only at 100%)
	// 2 = PackedAoGiOnly (packed 50%/25% dispatch, reads shadow from out_rt, traces AO/GI/RTR only)
	// 3 = PackedAll (packed 50%/25% dispatch, traces shadows + AO/GI/RTR)
	uint dispatch_mode = (flags >> 8u) & 3u;
	ivec2 tid = ivec2(gl_GlobalInvocationID.xy);
	ivec2 uv = (dispatch_mode >= 2u) ? unpack_pixel(tid, frame_i, pattern) : tid;
	if (uv.x >= sz.x || uv.y >= sz.y) return;

	float depth = texelFetch(depth_tex, uv, 0).r;
	if (depth <= 0.00001) {
		imageStore(out_rt, uv, vec4(1.0, 1.0, 1000.0, 0.0));
		imageStore(out_gi, uv, vec4(0.0));
		return;
	}

	vec2 nuv = (vec2(uv) + 0.5) / vec2(sz);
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

	vec3 world_pos = (u.cam_xf * vec4(view_pos, 1.0)).xyz;
	vec3 cam_pos = u.cam_xf[3].xyz;
	vec4 nr = texelFetch(normal_rough_tex, uv, 0);
	vec3 view_n = normalize(nr.xyz * 2.0 - 1.0);
	vec3 world_n = normalize(mat3(u.cam_xf) * view_n);
	float rough = decode_godot_roughness(nr.w);

	float bias = u.p3.x + lin_z * u.p3.y;
	float s_bias_base = u.p6.z + lin_z * u.p3.y;
	float s_t_min = u.p8.y + lin_z * 0.0022;
	vec3 ro = world_pos + world_n * bias;
	float frame = u.p0.z;
	float max_dist = u.p2.z;

	float sun_present = (u.p0.w > 0.5 && u.p2.w > 1.0) ? clamp(u.p2.w / 900.0, 0.0, 1.5) : 0.0;
	vec3 sdir = normalize(u.sun_dir_soft.xyz);

	float direct_vis = 1.0;
	if (dispatch_mode == 2u) {
		// Shadow was already traced at 100% full-rate in pass 1A
		direct_vis = imageLoad(out_rt, uv).x;
	} else {
		// 1. Ray-Traced Sun Shadow (Pixel-Perfect pinpoint ray OR Stratified soft area-light)
		float sun_vis = 1.0;
		float sun_lux = 0.0;
		if (do_shadows && sun_present > 0.001) {
			float ndl = dot(world_n, sdir);
			if (ndl > 0.015) {
				sun_lux = u.p2.w * ndl;
				// Slope-scaled normal bias + min ray distance prevents self-intersection clipping on oblique/vertex-snapped triangles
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
						if (!trace_scene_any(ro_sun, rd, s_t_min, max_dist)) {
							lit += 1.0;
						}
					}
					sun_vis = lit / float(n_sun);
				}
			}
		}

		// 2. Ray-Traced Local Light Shadows (flashlight, lamps, lanterns)
		int lcount = (do_shadows && do_local) ? int(u.p1.w) : 0;
		int n_loc = pixel_perfect ? 1 : max(1, int(u.p3.z));
		float loc_rad = pixel_perfect ? 0.0 : u.p3.w;
		float local_lit_lux = 0.0;
		float local_w_lux = 0.0;
		for (int li = 0; li < lcount; li++) {
			Light L = lights[li];
			vec3 to_l = L.pos_range.xyz - world_pos;
			float dist = length(to_l);
			if (dist <= 0.05 || dist >= L.pos_range.w) continue;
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
			float win = clamp(1.0 - dr * dr * dr * dr, 0.0, 1.0);
			float denom = (is_spot ? 3.1415926 : 12.5663706) * (dist * dist + 0.15);
			float w = (L.lumens_radius.x / denom) * win * win * ndl * spot_att;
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

		// Fast exit for Pass 1A (full-rate shadows only)
		if (dispatch_mode == 1u) {
			imageStore(out_rt, uv, vec4(direct_vis, 1.0, lin_z, 2.0));
			return;
		}
	}

	// 3. Stratified 3D BVH RTAO + TRUE Shadow-Checked Multi-Bounce RTGI
	float ao = 1.0;
	vec3 gi_bounce = vec3(0.0);
	int n_ao = (do_rtao || do_rtgi) ? int(u.p1.y) : 0;
	float ao_rad = u.p1.z;
	float ao_max_dist = u.p4.y;
	int gi_bounces = max(1, int(u.p7.x + 0.5));
	float gi_decay = u.p7.y;
	int gi_lcount = int(u.p1.w);
	if (n_ao > 0 && ao_rad > 0.05 && lin_z < ao_max_dist) {
		vec3 nt, nb;
		build_basis(world_n, nt, nb);
		float occ = 0.0;
		float ao_pow = u.p4.x;
		float em_boost = u.p4.w;
		for (int i = 0; i < n_ao; i++) {
			vec2 xi = stratified_r2(vec2(uv), i, n_ao, frame, 11.9);
			float phi = 6.2831853 * xi.x;
			float sin_t = sqrt(xi.y);
			float cos_t = sqrt(max(0.0, 1.0 - xi.y));
			vec3 rd = normalize(nt * (cos(phi) * sin_t) + nb * (sin(phi) * sin_t) + world_n * cos_t);
			vec3 hit_col, hit_n;
			float hit_t = trace_scene_closest(ro, rd, 0.008, ao_rad, hit_col, hit_n);
			if (hit_t < ao_rad) {
				float f = 1.0 - hit_t / ao_rad;
				if (do_rtao) occ += pow(f, ao_pow);
				if (do_rtgi) {
					vec3 cur_pos = ro + rd * hit_t;
					vec3 cur_n = hit_n;
					vec3 cur_col = hit_col;
					float cur_f = f;
					vec3 throughput = vec3(1.0);

					for (int b = 0; b < gi_bounces; b++) {
						float direct_lit = eval_hit_direct_lit(cur_pos, cur_n, sdir, sun_present, max_dist, gi_lcount);
						vec3 em_part = max(cur_col - vec3(1.0), vec3(0.0)) * em_boost;
						vec3 diff_albedo = min(cur_col, vec3(1.0));
						gi_bounce += throughput * (diff_albedo * direct_lit + em_part) * cur_f;

						if (b + 1 >= gi_bounces) break;
						throughput *= min(diff_albedo, vec3(0.9)) * gi_decay;
						if (max(throughput.r, max(throughput.g, throughput.b)) < 0.03) break;

						vec3 bt, bb;
						build_basis(cur_n, bt, bb);
						vec2 bxi = stratified_r2(vec2(uv), i * 4 + b, n_ao * 4, frame, 41.3 + float(b) * 9.7);
						float bphi = 6.2831853 * bxi.x;
						float bsin = sqrt(bxi.y);
						float bcos = sqrt(max(0.0, 1.0 - bxi.y));
						vec3 brd = normalize(bt * (cos(bphi) * bsin) + bb * (sin(bphi) * bsin) + cur_n * bcos);
						vec3 bro = cur_pos + cur_n * 0.02;
						float bmax = ao_rad * 1.65;
						float bt_hit = trace_scene_closest(bro, brd, 0.015, bmax, cur_col, cur_n);
						if (bt_hit >= bmax) break;
						cur_pos = bro + brd * bt_hit;
						cur_f = 1.0 - bt_hit / bmax;
					}
				}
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

	// 4. Stratified 3D BVH Multi-Bounce Glossy Reflections (RTR) — shadow-checked + local lights + independent strength!
	vec3 refl_rgb = vec3(0.0);
	float refl_strength = u.p2.x;
	float rough_cut = u.p5.x;
	float refl_max = u.p5.y;
	int refl_bounces = max(1, int(u.p7.z + 0.5));
	float refl_decay = u.p7.w;
	if (do_refl && refl_strength > 0.01 && rough < rough_cut && lin_z < ao_max_dist) {
		vec3 view_dir = normalize(cam_pos - world_pos);
		vec3 refl_dir = reflect(-view_dir, world_n);
		vec3 rt, rb;
		build_basis(refl_dir, rt, rb);
		vec2 xi = stratified_r2(vec2(uv), 0, 1, frame, 23.4);
		float cone = rough * rough * u.p5.z;
		float ang = xi.y * 6.2831853;
		vec3 r_rd = normalize(refl_dir + (rt * cos(ang) + rb * sin(ang)) * (sqrt(xi.x) * cone));
		vec3 r_ro = ro;
		vec3 r_thru = vec3(1.0);
		vec3 sample_col = vec3(0.0);

		for (int rb_i = 0; rb_i < refl_bounces; rb_i++) {
			vec3 hit_col, hit_n;
			float hit_t = trace_scene_closest(r_ro, r_rd, 0.025, refl_max, hit_col, hit_n);
			if (hit_t < refl_max) {
				vec3 hit_pos = r_ro + r_rd * hit_t;
				float hit_lit = 0.0;
				if (do_refl_shadow) {
					hit_lit = eval_hit_direct_lit(hit_pos, hit_n, sdir, sun_present, min(max_dist, 40.0), gi_lcount);
				} else if (sun_present > 0.01) {
					hit_lit = 0.65 * sun_present * max(dot(hit_n, sdir), 0.0);
				}
				vec3 em_part = max(hit_col - vec3(1.0), vec3(0.0));
				vec3 diff_albedo = min(hit_col, vec3(1.0));
				sample_col += r_thru * (diff_albedo * hit_lit + em_part);

				if (rb_i + 1 >= refl_bounces) break;
				r_thru *= min(diff_albedo, vec3(0.88)) * refl_decay;
				if (max(r_thru.r, max(r_thru.g, r_thru.b)) < 0.04) break;
				r_ro = hit_pos + hit_n * 0.025;
				r_rd = reflect(r_rd, hit_n);
			} else {
				float sky_t = clamp(r_rd.y * 0.75 + 0.25, 0.0, 1.0);
				vec3 sky_c = mix(vec3(0.18, 0.17, 0.19), vec3(0.45, 0.40, 0.38), sky_t) * max(sun_present, 0.04);
				sample_col += r_thru * sky_c;
				break;
			}
		}

		float ndv = max(dot(world_n, view_dir), 0.0);
		float gloss = smoothstep(rough_cut, 0.05, rough);
		// Physically visible base reflectivity F0 scales up on mirror/metallic smooth surfaces (rough < 0.25)
		float f0 = mix(0.06, 0.72, gloss * gloss);
		float fres = f0 + (1.0 - f0) * pow(1.0 - ndv, u.p5.w);
		refl_rgb = sample_col * fres * gloss * refl_strength;
	}

	// Pre-weight GI by GiStrength*0.35 and keep Reflections at full independent ReflectionStrength!
	vec3 combined_indirect = gi_bounce * (u.p8.x * 0.35) + refl_rgb;
	imageStore(out_rt, uv, vec4(direct_vis, ao, lin_z, 1.0));
	imageStore(out_gi, uv, vec4(clamp(combined_indirect, vec3(0.0), vec3(u.p6.y)), 1.0));
}
";

	// =========================================================================
	// PASS 2: SVGF-Lite Temporal Reprojection + Checkerboard/Interlace Fill
	// =========================================================================

	const string TemporalShaderSrc = @"
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(rgba16f, set = 0, binding = 0) uniform restrict readonly image2D cur_rt;
layout(rgba16f, set = 0, binding = 1) uniform restrict readonly image2D cur_gi;
layout(set = 0, binding = 2) uniform sampler2D prev_rt_tex;
layout(set = 0, binding = 3) uniform sampler2D prev_gi_tex;
layout(set = 0, binding = 4) uniform sampler2D prev_meta_tex; // xyz = prev world normal, w = prev lin_z
layout(set = 0, binding = 5) uniform sampler2D depth_tex;
layout(set = 0, binding = 6) uniform sampler2D normal_rough_tex;
layout(rgba16f, set = 0, binding = 7) uniform restrict writeonly image2D out_rt;      // xy = vis/ao, z = lin_z, w = 1 + hist_weight
layout(rgba16f, set = 0, binding = 8) uniform restrict writeonly image2D out_gi;
layout(rgba16f, set = 0, binding = 9) uniform restrict writeonly image2D out_meta;    // xyz = cur world normal, w = cur lin_z

layout(std140, set = 0, binding = 10) uniform TempParams {
	mat4 inv_proj;
	mat4 cam_xf;
	mat4 prev_view_proj;
	vec4 tp0; // x = width, y = height, z = temporal_blend, w = has_history
	vec4 tp1; // x = variance_clamp, y = depth_reject, z = normal_reject, w = enable_temporal (0=off, 1=soft, 2=pixel_perfect)
	vec4 tp2; // x = frame_i, y = pattern, z = shadows_full_rate, w = unused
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

void main() {
	ivec2 sz = ivec2(tp.tp0.xy);
	ivec2 uv = ivec2(gl_GlobalInvocationID.xy);
	if (uv.x >= sz.x || uv.y >= sz.y) return;

	float depth = texelFetch(depth_tex, uv, 0).r;
	if (depth <= 0.00001) {
		imageStore(out_rt, uv, vec4(1.0, 1.0, 1000.0, 0.0));
		imageStore(out_gi, uv, vec4(0.0));
		imageStore(out_meta, uv, vec4(0.0, 1.0, 0.0, 1000.0));
		return;
	}

	vec2 nuv = (vec2(uv) + 0.5) / vec2(sz);
	vec4 vp = tp.inv_proj * vec4(nuv * 2.0 - 1.0, depth, 1.0);
	vec3 view_pos = vp.xyz / vp.w;
	float lin_z = -view_pos.z;
	vec3 world_pos = (tp.cam_xf * vec4(view_pos, 1.0)).xyz;
	vec3 view_n = normalize(texelFetch(normal_rough_tex, uv, 0).xyz * 2.0 - 1.0);
	vec3 world_n = normalize(mat3(tp.cam_xf) * view_n);

	imageStore(out_meta, uv, vec4(world_n, lin_z));

	int frame_i = int(tp.tp2.x + 0.5);
	int pattern = int(tp.tp2.y + 0.5);
	bool full_sh = tp.tp2.z > 0.5;
	bool aogi_traced = should_trace_pixel(uv, frame_i, pattern);
	bool shadow_traced = full_sh || aogi_traced;

	vec4 c_rt = shadow_traced ? imageLoad(cur_rt, uv) : vec4(1.0, 1.0, lin_z, 0.0);
	vec4 c_gi = aogi_traced ? imageLoad(cur_gi, uv) : vec4(0.0);

	// Edge-aware 3x3 neighborhood stats + fill from adjacent traced pixels (for Checkerboard / Interlacing / Quarter2x2)
	float sh_sum = 0.0, sh_w = 0.0;
	float ao_sum = 0.0, ao_w = 0.0;
	vec3 gi_sum = vec3(0.0);
	vec2 m1_rt = vec2(0.0), m2_rt = vec2(0.0);
	vec3 m1_gi = vec3(0.0), m2_gi = vec3(0.0);
	float stat_cnt_sh = 0.0;
	float stat_cnt_ao = 0.0;

	for (int dy = -1; dy <= 1; dy++) {
		for (int dx = -1; dx <= 1; dx++) {
			ivec2 q = clamp(uv + ivec2(dx, dy), ivec2(0), sz - ivec2(1));
			bool q_aogi = should_trace_pixel(q, frame_i, pattern);
			bool q_sh = full_sh || q_aogi;
			if (!q_sh) continue;
			float q_depth = texelFetch(depth_tex, q, 0).r;
			if (q_depth <= 0.00001) continue;
			vec4 srt = imageLoad(cur_rt, q);
			if (srt.w < 0.5) continue;
			float dz = abs(srt.z - lin_z) / max(lin_z * 0.06, 0.04);
			if (dz > 1.5) continue;
			vec3 qn = normalize(texelFetch(normal_rough_tex, q, 0).xyz * 2.0 - 1.0);
			float nw = pow(max(dot(view_n, qn), 0.0), 12.0);
			float w = exp(-dz * dz * 2.0) * nw * ((dx == 0 || dy == 0) ? 1.0 : 0.65);

			sh_sum += srt.x * w;
			sh_w += w;
			m1_rt.x += srt.x;
			m2_rt.x += srt.x * srt.x;
			stat_cnt_sh += 1.0;

			if (q_aogi) {
				vec3 sgi = imageLoad(cur_gi, q).rgb;
				ao_sum += srt.y * w;
				gi_sum += sgi * w;
				ao_w += w;
				m1_rt.y += srt.y;
				m2_rt.y += srt.y * srt.y;
				m1_gi += sgi;
				m2_gi += sgi * sgi;
				stat_cnt_ao += 1.0;
			}
		}
	}

	float cur_sh = shadow_traced ? c_rt.x : (sh_w > 0.001 ? sh_sum / sh_w : 1.0);
	float cur_ao = aogi_traced ? c_rt.y : (ao_w > 0.001 ? ao_sum / ao_w : 1.0);
	vec3  cur_gi_v = aogi_traced ? c_gi.rgb : (ao_w > 0.001 ? gi_sum / ao_w : vec3(0.0));

	if (tp.tp1.w < 0.5 || tp.tp0.w < 0.5 || tp.tp0.z <= 0.001) {
		imageStore(out_rt, uv, vec4(cur_sh, cur_ao, lin_z, 1.0));
		imageStore(out_gi, uv, vec4(cur_gi_v, 1.0));
		return;
	}

	// Reproject world position into previous frame UV
	vec4 prev_clip = tp.prev_view_proj * vec4(world_pos, 1.0);
	float hist_w = 0.0;
	vec2 h_rt = vec2(cur_sh, cur_ao);
	vec3 h_gi = cur_gi_v;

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
					h_gi = textureLod(prev_gi_tex, prev_uv, 0.0).rgb;
					float conf_z = 1.0 - smoothstep(tp.tp1.y * 0.35, tp.tp1.y, z_diff);
					float conf_n = smoothstep(tp.tp1.z, min(0.999, tp.tp1.z + 0.08), n_dot);
					hist_w = tp.tp0.z * conf_z * conf_n;
				}
			}
		}
	}

	// Variance clamping on traced neighbors to prevent ghosting while keeping skipped checkerboard pixels rock-solid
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
			h_gi = clamp(h_gi, mu_gi - sd_gi * k, mu_gi + sd_gi * k);
		}
	}

	bool keep_sharp_shadow = tp.tp1.w > 1.5;
	// For skipped pixels with valid history, prefer the exact previous-frame traced value (~0.94 weight)
	float w_sh = shadow_traced ? (keep_sharp_shadow ? 0.0 : hist_w) : (hist_w > 0.01 ? max(hist_w, 0.92) : 0.0);
	float w_ao = aogi_traced ? hist_w : (hist_w > 0.01 ? max(hist_w, 0.94) : 0.0);

	vec2 acc_rt = vec2(mix(cur_sh, h_rt.x, w_sh), mix(cur_ao, h_rt.y, w_ao));
	vec3 acc_gi = mix(cur_gi_v, h_gi, w_ao);

	imageStore(out_rt, uv, vec4(acc_rt, lin_z, 1.0 + hist_w));
	imageStore(out_gi, uv, vec4(acc_gi, 1.0));
}
";

	// =========================================================================
	// PASS 3: Multi-Pass Edge-Aware À-Trous Bilateral Denoiser + Composite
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
	vec4 p0; // xy = size, z = step_size (<0 = keep sharp shadows), w = is_final
	vec4 p1; // x = shadow_strength, y = ao_strength, z = debug_mode, w = gi_strength
	vec4 p2; // x = depth_sens, y = normal_pow, z = shadow_darkness, w = lit_mask_thresh
	vec4 p3; // x = split_pos, y = div_r, z = div_g, w = div_b
	vec4 p4; // x = fog_mode_flags (0=off, 1=exp, 2=depth), y = fog_density, z = fog_begin, w = fog_end
	vec4 p5; // x = fog_curve, y = vol_fog_density (>0 = on), z = vol_fog_length, w = unused
} push;

const float KERNEL[3] = float[3](1.0, 0.5, 0.25);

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

vec3 apply_rt_composite(vec3 base_col, vec2 rt_vis_ao, vec3 gi_refl, float lin_z) {
	float surf_vis = compute_fog_transmittance(lin_z);
	float ao_factor = mix(1.0, rt_vis_ao.y, push.p1.y * surf_vis);
	float luma = dot(base_col, vec3(0.2126, 0.7152, 0.0722));
	float lit_mask = smoothstep(push.p2.w, push.p2.w + 0.125, luma);
	float shadow_factor = mix(1.0, mix(1.0 - push.p1.x * push.p2.z, 1.0, rt_vis_ao.x), lit_mask * surf_vis);
	return base_col * ao_factor * shadow_factor + gi_refl * (push.p1.w * surf_vis);
}

void main() {
	ivec2 sz = ivec2(push.p0.xy);
	ivec2 uv = ivec2(gl_GlobalInvocationID.xy);
	if (uv.x >= sz.x || uv.y >= sz.y) return;

	vec4 center = imageLoad(src_rt, uv);
	vec4 center_gi = imageLoad(src_gi, uv);
	if (center.w < 0.5) {
		if (push.p0.w < 0.5) {
			imageStore(dst_rt, uv, center);
			imageStore(dst_gi, uv, center_gi);
		}
		return;
	}

	vec4 nr_c = texelFetch(normal_rough_tex, uv, 0);
	vec3 cn = normalize(nr_c.xyz * 2.0 - 1.0);
	float c_rough = decode_godot_roughness(nr_c.w);
	float cz = center.z;
	bool keep_sharp_shadow = push.p0.z < 0.0;
	int step_px = abs(int(push.p0.z));

	vec2 filtered = center.xy;
	vec3 filtered_gi = center_gi.rgb;

	if (step_px > 0) {
		vec2 sum = center.xy;
		vec3 gi_sum = center_gi.rgb;
		float wsum = 1.0;
		float gi_wsum = 1.0;
		float d_sens = push.p2.x;
		float n_pow = push.p2.y;
		// Preserve razor-sharp reflections on mirrors/chrome (rough < 0.15) while fully denoising rough diffuse GI
		float gi_blur = smoothstep(0.08, 0.32, c_rough);

		for (int dy = -1; dy <= 1; dy++) {
			for (int dx = -1; dx <= 1; dx++) {
				if (dx == 0 && dy == 0) continue;
				ivec2 q = clamp(uv + ivec2(dx, dy) * step_px, ivec2(0), sz - ivec2(1));
				vec4 s = imageLoad(src_rt, q);
				if (s.w < 0.5) continue;
				vec3 sn = normalize(texelFetch(normal_rough_tex, q, 0).xyz * 2.0 - 1.0);
				float dz = abs(s.z - cz) / max(0.022 * cz, 0.015);
				float wz = exp(-dz * dz * d_sens);
				float wn = pow(max(dot(cn, sn), 0.0), n_pow);
				float wk = KERNEL[abs(dx)] * KERNEL[abs(dy)];
				float w = wk * wz * wn;
				sum += s.xy * w;
				wsum += w;
				float gw = w * gi_blur;
				gi_sum += imageLoad(src_gi, q).rgb * gw;
				gi_wsum += gw;
			}
		}

		filtered = sum / max(wsum, 0.0001);
		if (keep_sharp_shadow) filtered.x = center.x;
		filtered_gi = gi_sum / max(gi_wsum, 0.0001);
	}

	if (push.p0.w < 0.5) {
		imageStore(dst_rt, uv, vec4(filtered, cz, center.w));
		imageStore(dst_gi, uv, vec4(filtered_gi, 1.0));
		return;
	}

	vec4 col = imageLoad(color_img, uv);
	int dbg = int(push.p1.z);
	if (dbg == 1) {
		int mid = int(push.p3.x * float(sz.x));
		if (abs(uv.x - mid) <= 1) {
			col.rgb = push.p3.yzw;
		} else if (uv.x < mid) {
			col.rgb = apply_rt_composite(col.rgb, filtered, filtered_gi, cz);
		}
	} else if (dbg == 2) {
		col.rgb = vec3(filtered.x);
	} else if (dbg == 3) {
		col.rgb = vec3(filtered.y);
	} else if (dbg == 4) {
		col.rgb = filtered_gi * 2.5;
	} else if (dbg == 5) {
		float hw = clamp(center.w - 1.0, 0.0, 1.0);
		col.rgb = mix(vec3(0.9, 0.15, 0.1), vec3(0.15, 0.9, 0.35), hw);
	} else if (dbg == 6) {
		col.rgb = cn * 0.5 + 0.5;
	} else {
		col.rgb = apply_rt_composite(col.rgb, filtered, filtered_gi, cz);
	}
	imageStore(color_img, uv, col);
}
";

	static readonly List<RayTracedCompositorEffect> Active = new();

	RenderingDevice _rd;
	Rid _traceShader, _tracePipe;
	Rid _tempShader, _tempPipe;
	Rid _denoiseShader, _denoisePipe;
	Rid _samplerNearest, _samplerLinear;

	Rid _rtTexA, _rtTexB;
	Rid _rtGiA, _rtGiB;
	Rid _histRt0, _histRt1;
	Rid _histGi0, _histGi1;
	Rid _histMeta0, _histMeta1;
	Vector2I _rtSize;
	int _histParity;
	bool _hasPrevFrame;
	Projection _prevViewProj;

	Rid _blasBuf, _triBuf, _tlasBuf, _instBuf, _lightBuf, _uboBuf, _tempUboBuf;
	int _uploadedStaticVer = -1;
	int _uploadedTlasVer = -1;
	int _tlasBufBytes, _instBufBytes;
	bool _compileFailed;
	uint _frame;

	readonly byte[] _uboBytes = new byte[416];     // 4 mat4 (256) + 10 vec4 (160)
	readonly float[] _uboFloats = new float[104];
	readonly byte[] _tempUboBytes = new byte[240]; // 3 mat4 (192) + 3 vec4 (48)
	readonly float[] _tempUboFloats = new float[60];
	readonly byte[] _pushBytes = new byte[96];     // 6 vec4 (96 bytes, within Vulkan 128B guarantee)
	readonly float[] _pushFloats = new float[24];

	public RayTracedCompositorEffect()
	{
		EffectCallbackType = EffectCallbackTypeEnum.PreTransparent;
		AccessResolvedColor = true;
		AccessResolvedDepth = true;
		NeedsNormalRoughness = true;
	}

	public override void _Notification(int what)
	{
		if (what == NotificationPredelete) Release();
	}

	public static void ReleaseAll()
	{
		LastFrameActive = false;
		lock (Active)
		{
			foreach (var e in Active)
				if (IsInstanceValid(e)) e.Release();
			Active.Clear();
		}
	}

	void Release()
	{
		if (_rd == null) return;
		var rd = _rd;
		var rids = new[]
		{
			_rtTexA, _rtTexB, _rtGiA, _rtGiB,
			_histRt0, _histRt1, _histGi0, _histGi1, _histMeta0, _histMeta1,
			_blasBuf, _triBuf, _tlasBuf, _instBuf, _lightBuf, _uboBuf, _tempUboBuf,
			_samplerNearest, _samplerLinear,
			_tracePipe, _traceShader, _tempPipe, _tempShader, _denoisePipe, _denoiseShader,
		};
		_rtTexA = _rtTexB = _rtGiA = _rtGiB = default;
		_histRt0 = _histRt1 = _histGi0 = _histGi1 = _histMeta0 = _histMeta1 = default;
		_blasBuf = _triBuf = _tlasBuf = _instBuf = _lightBuf = _uboBuf = _tempUboBuf = default;
		_samplerNearest = _samplerLinear = default;
		_tracePipe = _traceShader = _tempPipe = _tempShader = _denoisePipe = _denoiseShader = default;
		_uploadedStaticVer = -1;
		_uploadedTlasVer = -1;
		_hasPrevFrame = false;
		RenderingServer.CallOnRenderThread(Callable.From(() =>
		{
			foreach (var rid in rids)
				if (rid.IsValid) rd.FreeRid(rid);
		}));
	}

	bool EnsureCompiled(RenderingDevice rd)
	{
		if (_tracePipe.IsValid && _tempPipe.IsValid && _denoisePipe.IsValid) return true;
		if (_compileFailed) return false;
		_rd = rd;
		lock (Active) Active.Add(this);
		if (!Compile(rd, TraceShaderSrc, out _traceShader, out _tracePipe) ||
			!Compile(rd, TemporalShaderSrc, out _tempShader, out _tempPipe) ||
			!Compile(rd, DenoiseCompShaderSrc, out _denoiseShader, out _denoisePipe))
		{
			_compileFailed = true;
			return false;
		}
		using var ssNear = new RDSamplerState
		{
			MinFilter = RenderingDevice.SamplerFilter.Nearest,
			MagFilter = RenderingDevice.SamplerFilter.Nearest,
			RepeatU = RenderingDevice.SamplerRepeatMode.ClampToEdge,
			RepeatV = RenderingDevice.SamplerRepeatMode.ClampToEdge,
		};
		_samplerNearest = rd.SamplerCreate(ssNear);
		using var ssLin = new RDSamplerState
		{
			MinFilter = RenderingDevice.SamplerFilter.Linear,
			MagFilter = RenderingDevice.SamplerFilter.Linear,
			RepeatU = RenderingDevice.SamplerRepeatMode.ClampToEdge,
			RepeatV = RenderingDevice.SamplerRepeatMode.ClampToEdge,
		};
		_samplerLinear = rd.SamplerCreate(ssLin);
		_uboBuf = rd.UniformBufferCreate((uint)_uboBytes.Length);
		_tempUboBuf = rd.UniformBufferCreate((uint)_tempUboBytes.Length);
		_lightBuf = rd.StorageBufferCreate((uint)(8 * Marshal.SizeOf<RayTraceScene.GpuLight>()));
		return true;
	}

	static bool Compile(RenderingDevice rd, string glsl, out Rid shader, out Rid pipe)
	{
		shader = default;
		pipe = default;
		using var src = new RDShaderSource { Language = RenderingDevice.ShaderLanguage.Glsl, SourceCompute = glsl };
		using var spirv = rd.ShaderCompileSpirVFromSource(src);
		var err = spirv.GetStageCompileError(RenderingDevice.ShaderStage.Compute);
		if (!string.IsNullOrEmpty(err))
		{
			GD.PushError($"RayTracedCompositorEffect: compute compile error:\n{err}");
			return false;
		}
		shader = rd.ShaderCreateFromSpirV(spirv);
		pipe = rd.ComputePipelineCreate(shader);
		return pipe.IsValid;
	}

	void EnsureTargets(RenderingDevice rd, Vector2I size)
	{
		if (_rtTexA.IsValid && _rtSize == size) return;
		foreach (var r in new[] { _rtTexA, _rtTexB, _rtGiA, _rtGiB, _histRt0, _histRt1, _histGi0, _histGi1, _histMeta0, _histMeta1 })
			if (r.IsValid) rd.FreeRid(r);
		using var fmt = new RDTextureFormat
		{
			Width = (uint)size.X,
			Height = (uint)size.Y,
			Format = RenderingDevice.DataFormat.R16G16B16A16Sfloat,
			TextureType = RenderingDevice.TextureType.Type2D,
			UsageBits = RenderingDevice.TextureUsageBits.StorageBit | RenderingDevice.TextureUsageBits.SamplingBit,
		};
		using var view = new RDTextureView();
		_rtTexA = rd.TextureCreate(fmt, view);
		_rtTexB = rd.TextureCreate(fmt, view);
		_rtGiA = rd.TextureCreate(fmt, view);
		_rtGiB = rd.TextureCreate(fmt, view);
		_histRt0 = rd.TextureCreate(fmt, view);
		_histRt1 = rd.TextureCreate(fmt, view);
		_histGi0 = rd.TextureCreate(fmt, view);
		_histGi1 = rd.TextureCreate(fmt, view);
		_histMeta0 = rd.TextureCreate(fmt, view);
		_histMeta1 = rd.TextureCreate(fmt, view);
		_rtSize = size;
		_hasPrevFrame = false;
	}

	static byte[] StructArrayToBytes<T>(T[] arr) where T : struct
	{
		int stride = Marshal.SizeOf<T>();
		var bytes = new byte[Math.Max(1, arr.Length) * stride];
		if (arr.Length > 0)
		{
			var handle = GCHandle.Alloc(arr, GCHandleType.Pinned);
			try { Marshal.Copy(handle.AddrOfPinnedObject(), bytes, 0, arr.Length * stride); }
			finally { handle.Free(); }
		}
		return bytes;
	}

	void SyncBuffers(RenderingDevice rd, in RayTraceScene.Snapshot snap)
	{
		if (snap.StaticVersion != _uploadedStaticVer || !_blasBuf.IsValid || !_triBuf.IsValid)
		{
			if (_blasBuf.IsValid) rd.FreeRid(_blasBuf);
			if (_triBuf.IsValid) rd.FreeRid(_triBuf);
			var blasBytes = StructArrayToBytes(snap.BlasNodes);
			var triBytes = StructArrayToBytes(snap.Triangles);
			_blasBuf = rd.StorageBufferCreate((uint)blasBytes.Length, blasBytes);
			_triBuf = rd.StorageBufferCreate((uint)triBytes.Length, triBytes);
			_uploadedStaticVer = snap.StaticVersion;
			_hasPrevFrame = false;
		}

		if (snap.TlasVersion != _uploadedTlasVer || !_tlasBuf.IsValid || !_instBuf.IsValid)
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
			else
			{
				rd.BufferUpdate(_tlasBuf, 0, (uint)tlasBytes.Length, tlasBytes);
			}

			if (!_instBuf.IsValid || instBytes.Length > _instBufBytes)
			{
				if (_instBuf.IsValid) rd.FreeRid(_instBuf);
				_instBufBytes = Math.Max(instBytes.Length, 256);
				var padded = new byte[_instBufBytes];
				Buffer.BlockCopy(instBytes, 0, padded, 0, instBytes.Length);
				_instBuf = rd.StorageBufferCreate((uint)_instBufBytes, padded);
			}
			else
			{
				rd.BufferUpdate(_instBuf, 0, (uint)instBytes.Length, instBytes);
			}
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

	/// <summary>Master runtime enable toggle (can be toggled from code or F7 without disabling the CompositorEffect resource).</summary>
	public static bool GlobalEnabled { get; set; } = true;

	public override void _RenderCallback(int effectCallbackType, RenderData renderData)
	{
		if (effectCallbackType != (int)EffectCallbackTypeEnum.PreTransparent) return;
		if (!Engine.IsEditorHint() && !GlobalEnabled)
		{
			LastFrameActive = false;
			_hasPrevFrame = false;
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

		// Auto-sync the BVH in BOTH Godot Editor and Runtime with zero autoload required!
		var snap = RayTraceScene.Shared.GetSnapshot();
		if (!Engine.IsEditorHint() || snap.StaticVersion == 0 || (_frame % 45) == 0)
		{
			Callable.From(RayTraceScene.Shared.UpdateFromActiveTree).CallDeferred();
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
		using var sceneData = renderData.GetRenderSceneData();
		if (sceneData is not RenderSceneDataRD sd) return;

		var size = buffers.GetInternalSize();
		if (size.X <= 0 || size.Y <= 0) return;

		var nrTex = buffers.GetTexture("forward_clustered", "normal_roughness");
		if (!nrTex.IsValid) return;

		EnsureTargets(rd, size);
		SyncBuffers(rd, snap);

		uint gx = (uint)((size.X - 1) / 8 + 1);
		uint gy = (uint)((size.Y - 1) / 8 + 1);

		// Compute packed warp-coherent dispatch dimensions (50% or 25% active threads, 0% wasted SIMT lanes!)
		int packedW = effPattern is TracePatternMode.Checkerboard2x or TracePatternMode.InterlacedVertical or TracePatternMode.Quarter2x2
			? (size.X + 1) / 2 : size.X;
		int packedH = effPattern is TracePatternMode.InterlacedHorizontal or TracePatternMode.Quarter2x2
			? (size.Y + 1) / 2 : size.Y;
		uint gxPacked = (uint)((packedW - 1) / 8 + 1);
		uint gyPacked = (uint)((packedH - 1) / 8 + 1);

		uint views = buffers.GetViewCount();
		_frame++;
		int frameIdx = (int)(_frame % 1024);
		LastFrameActive = true;

		var camXf = sd.GetCamTransform();
		var invCamXf = camXf.AffineInverse();

		uint baseFlags = 0u;
		if (effShadows) baseFlags |= 1u;
		if (EnableLocalLightShadows) baseFlags |= 2u;
		if (effRtao) baseFlags |= 4u;
		if (effRtgi) baseFlags |= 8u;
		if (effRefl) baseFlags |= 16u;
		if (ReflectionShadowCheck) baseFlags |= 32u;
		if (effPixelPerfect) baseFlags |= 64u;
		bool shadowsFullRate = effPattern == TracePatternMode.Full || (KeepShadowsFullRate && effShadows);

		for (uint view = 0; view < views; view++)
		{
			var colorImage = buffers.GetColorLayer(view);
			var depthTex = buffers.GetDepthLayer(view);
			if (!colorImage.IsValid || !depthTex.IsValid) continue;

			var proj = sd.GetViewProjection(view);
			var invProj = proj.Inverse();
			var curViewProj = proj * new Projection(invCamXf);

			// -----------------------------------------------------------------
			// PASS 1: Stratified Ordered-BVH Ray Trace (Packed Warp-Coherent!)
			// -----------------------------------------------------------------
			WriteMat4(_uboFloats, 0, invProj);
			WriteMat4(_uboFloats, 16, camXf);
			WriteMat4(_uboFloats, 32, proj);
			WriteMat4(_uboFloats, 48, invCamXf);
			_uboFloats[64] = snap.SunDir.X;
			_uboFloats[65] = snap.SunDir.Y;
			_uboFloats[66] = snap.SunDir.Z;
			_uboFloats[67] = Mathf.Tan(Mathf.DegToRad(SunSoftness));
			_uboFloats[68] = size.X;
			_uboFloats[69] = size.Y;
			_uboFloats[70] = frameIdx;
			_uboFloats[71] = snap.HasSun ? 1f : 0f;
			_uboFloats[72] = SunSamples;
			_uboFloats[73] = AoSamples;
			_uboFloats[74] = AoRadius;
			_uboFloats[75] = Math.Min(snap.LightCount, MaxLocalLights);
			_uboFloats[76] = ReflectionStrength;
			_uboFloats[77] = snap.TlasNodes.Length > 0 && snap.Instances.Length > 0 ? snap.TlasNodes.Length : 0f;
			_uboFloats[78] = MaxTraceDistance;
			_uboFloats[79] = snap.SunIntensity;
			_uboFloats[80] = NormalBias;
			_uboFloats[81] = DistanceBiasScale;
			_uboFloats[82] = LocalLightSamples;
			_uboFloats[83] = LocalLightSoftness;
			_uboFloats[84] = AoFalloffPower;
			_uboFloats[85] = AoMaxDistance;
			_uboFloats[86] = GiSaturation;
			_uboFloats[87] = GiEmissiveBoost;
			_uboFloats[88] = ReflectionRoughnessCutoff;
			_uboFloats[89] = ReflectionMaxDistance;
			_uboFloats[90] = ReflectionRoughnessBlur;
			_uboFloats[91] = ReflectionFresnelPower;
			_uboFloats[93] = GiRadianceClamp;
			_uboFloats[94] = ShadowBias;
			_uboFloats[95] = (float)effPattern;
			_uboFloats[96] = effGiBounces;
			_uboFloats[97] = GiBounceDecay;
			_uboFloats[98] = effReflBounces;
			_uboFloats[99] = ReflectionBounceDecay;
			_uboFloats[100] = effRtgi ? GiStrength : 0f;
			_uboFloats[101] = ShadowMinRayDistance;
			_uboFloats[102] = 0f;
			_uboFloats[103] = 0f;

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

			var traceSet = UniformSetCacheRD.GetCache(_traceShader, 0, traceUniforms);

			if (effPattern == TracePatternMode.Full)
			{
				_uboFloats[92] = baseFlags; // dispatch_mode = 0 (Full)
				Buffer.BlockCopy(_uboFloats, 0, _uboBytes, 0, _uboBytes.Length);
				rd.BufferUpdate(_uboBuf, 0, (uint)_uboBytes.Length, _uboBytes);

				long cl = rd.ComputeListBegin();
				rd.ComputeListBindComputePipeline(cl, _tracePipe);
				rd.ComputeListBindUniformSet(cl, traceSet, 0);
				rd.ComputeListDispatch(cl, gx, gy, 1);
				rd.ComputeListEnd();
			}
			else if (shadowsFullRate)
			{
				// Pass 1A: 100% full-rate pixel-perfect shadow pass (1 cheap any-hit ray)
				_uboFloats[92] = baseFlags | (1u << 8); // dispatch_mode = 1 (ShadowOnlyFullRate)
				Buffer.BlockCopy(_uboFloats, 0, _uboBytes, 0, _uboBytes.Length);
				rd.BufferUpdate(_uboBuf, 0, (uint)_uboBytes.Length, _uboBytes);

				long clA = rd.ComputeListBegin();
				rd.ComputeListBindComputePipeline(clA, _tracePipe);
				rd.ComputeListBindUniformSet(clA, traceSet, 0);
				rd.ComputeListDispatch(clA, gx, gy, 1);
				rd.ComputeListEnd();

				// Pass 1B: Packed 50%/25% warp-coherent RTAO + Multi-Bounce RTGI + RTR pass!
				if (effRtao || effRtgi || effRefl)
				{
					_uboFloats[92] = baseFlags | (2u << 8); // dispatch_mode = 2 (PackedAoGiOnly)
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
				// Single packed 50%/25% warp-coherent pass (maximum possible FPS!)
				_uboFloats[92] = baseFlags | (3u << 8); // dispatch_mode = 3 (PackedAll)
				Buffer.BlockCopy(_uboFloats, 0, _uboBytes, 0, _uboBytes.Length);
				rd.BufferUpdate(_uboBuf, 0, (uint)_uboBytes.Length, _uboBytes);

				long cl = rd.ComputeListBegin();
				rd.ComputeListBindComputePipeline(cl, _tracePipe);
				rd.ComputeListBindUniformSet(cl, traceSet, 0);
				rd.ComputeListDispatch(cl, gxPacked, gyPacked, 1);
				rd.ComputeListEnd();
			}

			// -----------------------------------------------------------------
			// PASS 2: SVGF-Lite Temporal Accumulation + Checkerboard/Interlace Fill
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
			_tempUboFloats[48] = size.X;
			_tempUboFloats[49] = size.Y;
			_tempUboFloats[50] = TemporalBlend;
			_tempUboFloats[51] = (_hasPrevFrame && view == 0) ? 1f : 0f;
			_tempUboFloats[52] = TemporalVarianceClamp;
			_tempUboFloats[53] = TemporalDepthReject;
			_tempUboFloats[54] = TemporalNormalReject;
			_tempUboFloats[55] = effTemporal ? (effPixelPerfect ? 2f : 1f) : 0f;
			_tempUboFloats[56] = frameIdx;
			_tempUboFloats[57] = (float)effPattern;
			_tempUboFloats[58] = shadowsFullRate ? 1f : 0f;
			_tempUboFloats[59] = 0f;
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
			rd.ComputeListDispatch(tcl, gx, gy, 1);
			rd.ComputeListEnd();

			if (view == 0)
			{
				_prevViewProj = curViewProj;
				_hasPrevFrame = true;
				_histParity ^= 1;
			}

			// -----------------------------------------------------------------
			// PASS 3: Multi-Pass Edge-Aware À-Trous Denoiser + Final Composite
			// -----------------------------------------------------------------
			float compSh = effShadows ? ShadowStrength : 0f;
			float compAo = effRtao ? AoStrength : 0f;
			float compGi = (effRtgi || effRefl) ? 1.0f : 0f;
			int passes = Math.Clamp(DenoisePasses, 0, 5);
			if (passes == 0)
			{
				RunDenoisePass(rd, colorImage, histWriteRt, _rtTexA, histWriteGi, _rtGiA, nrTex, size, gx, gy, 0, true, activeDebug, compSh, compAo, compGi, snap);
			}
			else
			{
				Rid srcRt = histWriteRt;
				Rid srcGi = histWriteGi;
				Rid dstRt = _rtTexA;
				Rid dstGi = _rtGiA;

				for (int p = 0; p < passes; p++)
				{
					bool isFinal = (p == passes - 1);
					int stepPx = Math.Max(1, Mathf.RoundToInt((1 << p) * DenoiseKernelScale));
					if (effPixelPerfect) stepPx = -stepPx;
					RunDenoisePass(rd, colorImage, srcRt, dstRt, srcGi, dstGi, nrTex, size, gx, gy, stepPx, isFinal, activeDebug, compSh, compAo, compGi, snap);
					srcRt = dstRt;
					srcGi = dstGi;
					dstRt = (dstRt == _rtTexA) ? _rtTexB : _rtTexA;
					dstGi = (dstGi == _rtGiA) ? _rtGiB : _rtGiA;
				}
			}
		}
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
		_pushFloats[23] = 0f;
		Buffer.BlockCopy(_pushFloats, 0, _pushBytes, 0, _pushBytes.Length);

		var set = UniformSetCacheRD.GetCache(_denoiseShader, 0, uniforms);
		long cl = rd.ComputeListBegin();
		rd.ComputeListBindComputePipeline(cl, _denoisePipe);
		rd.ComputeListBindUniformSet(cl, set, 0);
		rd.ComputeListSetPushConstant(cl, _pushBytes, (uint)_pushBytes.Length);
		rd.ComputeListDispatch(cl, gx, gy, 1);
		rd.ComputeListEnd();
	}
}
