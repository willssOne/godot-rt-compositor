using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Godot;

namespace GpuBvhRayTracing;

/// <summary>
/// Builds and maintains a 2-level GPU BVH (BLAS per unique Mesh + dynamic TLAS over visible instances),
/// a GPU Texture2DArray Material Atlas + per-triangle UV/material buffer, active scene lights (with full RGB color),
/// and sky/fog parameters for <see cref="RayTracedEffects"/>.
/// Runs in vanilla Godot 4.8 Forward+ with zero custom engine forks.
/// </summary>
public sealed class RayTraceScene
{
	public const int MatAtlasSize = 128;
	public const int MaxMatAtlasLayers = 128;

	// GPU structs (std430 aligned, 16-byte multiples)
	[StructLayout(LayoutKind.Sequential)]
	public struct GpuBvhNode // 32 bytes
	{
		public float MinX, MinY, MinZ;
		public uint LeftOrFirst;
		public float MaxX, MaxY, MaxZ;
		public uint Count; // 0 = internal node (children: LeftOrFirst, LeftOrFirst+1), >0 = leaf
	}

	[StructLayout(LayoutKind.Sequential)]
	public struct GpuTriangle // 48 bytes (Möller-Trumbore hot path: v0, e1=v1-v0, e2=v2-v0 + base linear tint in w)
	{
		public float V0X, V0Y, V0Z, ColR;
		public float E1X, E1Y, E1Z, ColG;
		public float E2X, E2Y, E2Z, ColB;
	}

	[StructLayout(LayoutKind.Sequential)]
	public struct GpuTriMat // 48 bytes (read ONCE after BVH closest hit; zero cost inside BVH traversal!)
	{
		// Normal textured/solid: U0,V0,U1,V1 = scaled vertex UVs; U2,V2 = vertex 2 UV; Layer >= 0 (0=white, >=1=atlas layer)
		// Procedural graybox:    Layer < 0 (-tileSize); U0,V0,U1 = linear grout color RGB; V1 = lineWidth
		public float U0, V0, U1, V1;
		public float U2, V2, Layer, Rough;
		public float EmR, EmG, EmB, Metal;
	}

	[StructLayout(LayoutKind.Sequential)]
	public struct GpuInstance // 96 bytes
	{
		// Column-major 3x4 affine inverse transform stored as 3 vec4 rows (world -> local)
		public float R0X, R0Y, R0Z, R0W;
		public float R1X, R1Y, R1Z, R1W;
		public float R2X, R2Y, R2Z, R2W;
		public float MinX, MinY, MinZ;
		public uint BlasRoot;
		public float MaxX, MaxY, MaxZ;
		public uint Flags; // bit 0 = active
	}

	[StructLayout(LayoutKind.Sequential)]
	public struct GpuLight // 48 bytes
	{
		public float PosX, PosY, PosZ, Range;       // world pos + range (m)
		public float DirX, DirY, DirZ, CosOuter;    // spot: forward dir + cos(outer); omni: CosOuter = -2
		public float ColR, ColG, ColB, Radius;      // RGB = linear_color * lumens; Radius > 0 = casts RT shadows, < 0 = bounce/refl illumination only
	}

	struct BlasInfo
	{
		public uint RootNode;
		public Aabb LocalBounds;
	}

	struct MatData
	{
		public Color BaseTintLin;
		public Color EmissionLin;
		public float Layer;       // 0 = untextured, >= 1 = Texture2DArray layer, < 0 = procedural graybox (-tileSize)
		public float Roughness;
		public float Metallic;
		public Vector2 UvScale;
		public Color GroutLin;
		public float GroutWidth;
	}

	sealed class TrackedInstance
	{
		public Node3D Node;
		public uint BlasRoot;
		public Aabb LocalBounds;
		public Transform3D LastTransform;
		public bool LastVisible;
		public bool IsDynamic;
	}

	public static RayTraceScene Shared { get; } = new();

	readonly object _lock = new();
	readonly List<TrackedInstance> _instances = new();
	readonly List<Light3D> _lights = new();
	readonly Dictionary<ulong, BlasInfo> _blasCache = new();

	// CPU-side flat buffers ready for GPU upload
	GpuBvhNode[] _blasNodes = Array.Empty<GpuBvhNode>();
	GpuTriangle[] _triangles = Array.Empty<GpuTriangle>();
	GpuTriMat[] _triMats = Array.Empty<GpuTriMat>();
	byte[][] _atlasLayers = Array.Empty<byte[]>();
	GpuBvhNode[] _tlasNodes = Array.Empty<GpuBvhNode>();
	GpuInstance[] _gpuInstances = Array.Empty<GpuInstance>();
	readonly GpuLight[] _gpuLights = new GpuLight[8];

	ulong _sceneRootId;
	int _staticVersion;
	int _tlasVersion;
	int _lightCount;
	bool _hasSun;
	Vector3 _sunDir = new(0.4f, 0.8f, 0.4f);
	Color _sunColor = Colors.White;
	float _sunIntensity;
	Color _skyTopColor = new(0.26f, 0.44f, 0.72f);
	Color _skyHorizonColor = new(0.76f, 0.72f, 0.66f);
	bool _fogEnabled;
	int _fogMode;
	float _fogDensity;
	float _fogDepthBegin;
	float _fogDepthEnd = 100f;
	float _fogDepthCurve = 1f;
	bool _volFogEnabled;
	float _volFogDensity;
	float _volFogLength = 64f;
	bool _dirtyScene = true;
	Vector3 _activeCamPos;
	bool _hasActiveCamPos;

	// Scratch buffers for fast per-frame TLAS rebuild
	int[] _tlasIndices = Array.Empty<int>();
	Vector3[] _tlasCentroids = Array.Empty<Vector3>();

	static readonly bool UsePhysicalLightUnits = ProjectSettings.GetSetting("rendering/lights_and_shadows/use_physical_light_units", false).AsBool();

	static float GetSunLux(DirectionalLight3D dl) =>
		UsePhysicalLightUnits ? dl.LightIntensityLux * dl.LightEnergy : dl.LightEnergy * 1000f;

	static float GetLocalLumens(Light3D l) =>
		UsePhysicalLightUnits ? l.LightIntensityLumens * l.LightEnergy : l.LightEnergy * 450f;

	public int InstanceCount { get; private set; }
	public int TriangleCount { get; private set; }
	public int AtlasLayerCount { get; private set; }
	ulong _lastEditorRefreshMs;

	/// <summary>Updates the active 3D viewport camera position (works in both Editor and Gameplay) so nearby lights are always prioritized.</summary>
	public void SetActiveCameraPosition(Vector3 camPos)
	{
		lock (_lock)
		{
			_activeCamPos = camPos;
			_hasActiveCamPos = true;
		}
	}

	public void Invalidate()
	{
		lock (_lock)
		{
			_dirtyScene = true;
			_sceneRootId = 0;
			_instances.Clear();
			_lights.Clear();
			_blasCache.Clear();
			InstanceCount = 0;
			TriangleCount = 0;
			AtlasLayerCount = 0;
		}
	}

	/// <summary>Called in Godot Editor mode so RayTracedEffects renders live inside the 3D Editor viewport.</summary>
	public void UpdateFromEditor()
	{
		if (!Engine.IsEditorHint()) return;
		var tree = Engine.GetMainLoop() as SceneTree;
		var root = tree?.EditedSceneRoot;
		if (root == null || !GodotObject.IsInstanceValid(root)) return;

		ulong now = Time.GetTicksMsec();
		ulong rootId = root.GetInstanceId();
		if (_dirtyScene || rootId != _sceneRootId)
		{
			BuildScene(root);
			_sceneRootId = rootId;
			_dirtyScene = false;
			_lastEditorRefreshMs = now;
		}
		else if (now - _lastEditorRefreshMs > 400)
		{
			RefreshDynamicInstances();
			_lastEditorRefreshMs = now;
		}
		RefreshLights(root);
	}

	/// <summary>Called on the main thread each frame (from Process or SceneTree) to keep BVH &amp; lights synced.</summary>
	public void UpdateFromTree(SceneTree tree)
	{
		if (tree == null) return;
		var root = Engine.IsEditorHint() ? tree.EditedSceneRoot : tree.CurrentScene;
		if (root == null || !GodotObject.IsInstanceValid(root)) return;

		ulong rootId = root.GetInstanceId();
		if (_dirtyScene || rootId != _sceneRootId)
		{
			BuildScene(root);
			_sceneRootId = rootId;
			_dirtyScene = false;
		}
		else
		{
			RefreshDynamicInstances();
		}
		RefreshLights(root);
	}

	static byte[] CreateSolidWhiteLayer()
	{
		var data = new byte[MatAtlasSize * MatAtlasSize * 4];
		Array.Fill(data, (byte)255);
		return data;
	}

	void BuildScene(Node root)
	{
		var sw = System.Diagnostics.Stopwatch.StartNew();
		var blasNodeList = new List<GpuBvhNode>(16384);
		var triList = new List<GpuTriangle>(32768);
		var triMatList = new List<GpuTriMat>(32768);
		var newInstances = new List<TrackedInstance>(256);
		var newLights = new List<Light3D>(32);
		var blasMap = new Dictionary<ulong, BlasInfo>();
		var atlasLayers = new List<byte[]> { CreateSolidWhiteLayer() };
		var texLayerMap = new Dictionary<ulong, int>();
		bool anyCsgPending = false;

		var stack = new Stack<Node>();
		stack.Push(root);
		while (stack.Count > 0)
		{
			var n = stack.Pop();
			if (n == null || !GodotObject.IsInstanceValid(n)) continue;

			// Skip camera children (first-person held viewmodels shouldn't shadow the world)
			if (n is Camera3D) continue;

			if (n is Light3D light)
			{
				newLights.Add(light);
			}
			else if (n is CsgShape3D csg && csg.IsRootShape())
			{
				var meshes = csg.GetMeshes();
				if (meshes.Count >= 2 && meshes[1].AsGodotObject() is Mesh csgMesh)
				{
					var blas = GetOrBuildBlas(csgMesh, null, blasMap, texLayerMap, atlasLayers, blasNodeList, triList, triMatList, maxTris: 24000);
					if (blas.RootNode != uint.MaxValue)
					{
						newInstances.Add(new TrackedInstance
						{
							Node = csg,
							BlasRoot = blas.RootNode,
							LocalBounds = blas.LocalBounds,
							LastTransform = csg.GlobalTransform,
							LastVisible = csg.IsVisibleInTree(),
							IsDynamic = false,
						});
					}
				}
				else if (csg.IsVisibleInTree())
				{
					anyCsgPending = true;
				}
				foreach (var c in csg.GetChildren())
					if (c is not CsgShape3D) stack.Push(c);
				continue;
			}
			else if (n is MeshInstance3D mi && mi.Mesh != null && mi.CastShadow != GeometryInstance3D.ShadowCastingSetting.Off)
			{
				if ((mi.Layers & 1u) != 0)
				{
					var blas = GetOrBuildBlas(mi.Mesh, mi, blasMap, texLayerMap, atlasLayers, blasNodeList, triList, triMatList, maxTris: 24000);
					if (blas.RootNode != uint.MaxValue)
					{
						newInstances.Add(new TrackedInstance
						{
							Node = mi,
							BlasRoot = blas.RootNode,
							LocalBounds = blas.LocalBounds,
							LastTransform = mi.GlobalTransform,
							LastVisible = mi.IsVisibleInTree(),
							IsDynamic = IsDynamicNode(mi),
						});
					}
				}
			}

			int cc = n.GetChildCount();
			for (int i = 0; i < cc; i++) stack.Push(n.GetChild(i));
		}

		if (blasNodeList.Count == 0)
			blasNodeList.Add(new GpuBvhNode());
		if (triList.Count == 0)
		{
			triList.Add(new GpuTriangle());
			triMatList.Add(new GpuTriMat());
		}

		lock (_lock)
		{
			_instances.Clear();
			_instances.AddRange(newInstances);
			_lights.Clear();
			_lights.AddRange(newLights);
			_blasCache.Clear();
			foreach (var kv in blasMap) _blasCache[kv.Key] = kv.Value;
			_blasNodes = blasNodeList.ToArray();
			_triangles = triList.ToArray();
			_triMats = triMatList.ToArray();
			_atlasLayers = atlasLayers.ToArray();
			InstanceCount = newInstances.Count;
			TriangleCount = triList.Count;
			AtlasLayerCount = atlasLayers.Count;
			_staticVersion++;
			RebuildTlasLocked();
		}

		sw.Stop();
		if (anyCsgPending) _dirtyScene = true;
		GD.Print($"[RayTraceScene] Built BVH: {newInstances.Count} instances, {blasMap.Count} BLASes, {triList.Count} tris, {blasNodeList.Count} nodes, {atlasLayers.Count} mat-atlas layers in {sw.ElapsedMilliseconds} ms");
	}

	static bool IsDynamicNode(Node n)
	{
		for (Node cur = n; cur != null; cur = cur.GetParent())
		{
			if (cur is RigidBody3D or AnimatableBody3D or CharacterBody3D or Skeleton3D or AnimationPlayer)
				return true;
		}
		return false;
	}

	static Material SafeGetSurfaceMaterial(Mesh mesh, MeshInstance3D ownerMi, int surfIdx)
	{
		if (ownerMi != null)
		{
			if (ownerMi.MaterialOverride != null) return ownerMi.MaterialOverride;
			if (surfIdx >= 0 && surfIdx < ownerMi.GetSurfaceOverrideMaterialCount())
			{
				var ov = ownerMi.GetSurfaceOverrideMaterial(surfIdx);
				if (ov != null) return ov;
			}
		}
		return surfIdx >= 0 && surfIdx < mesh.GetSurfaceCount() ? mesh.SurfaceGetMaterial(surfIdx) : null;
	}

	static Color SrgbToLinear(Color c) => new(
		Mathf.Pow(Mathf.Clamp(c.R, 0f, 1f), 2.2f),
		Mathf.Pow(Mathf.Clamp(c.G, 0f, 1f), 2.2f),
		Mathf.Pow(Mathf.Clamp(c.B, 0f, 1f), 2.2f),
		1f);

	static int GetOrAddAtlasLayer(Texture2D tex, Dictionary<ulong, int> texLayerMap, List<byte[]> atlasLayers)
	{
		if (tex == null) return 0;
		ulong tid = tex.GetInstanceId();
		if (texLayerMap.TryGetValue(tid, out int existing)) return existing;
		if (atlasLayers.Count >= MaxMatAtlasLayers) return 0;

		var img = tex.GetImage();
		if (img == null || img.IsEmpty())
		{
			texLayerMap[tid] = 0;
			return 0;
		}

		img = (Image)img.Duplicate();
		if (img.IsCompressed())
		{
			if (img.Decompress() != Error.Ok)
			{
				texLayerMap[tid] = 0;
				return 0;
			}
		}
		if (img.GetFormat() != Image.Format.Rgba8)
			img.Convert(Image.Format.Rgba8);
		if (img.GetWidth() != MatAtlasSize || img.GetHeight() != MatAtlasSize)
			img.Resize(MatAtlasSize, MatAtlasSize, Image.Interpolation.Bilinear);

		byte[] raw = img.GetData();
		int expected = MatAtlasSize * MatAtlasSize * 4;
		if (raw == null || raw.Length < expected)
		{
			texLayerMap[tid] = 0;
			return 0;
		}
		if (raw.Length > expected)
		{
			var trimmed = new byte[expected];
			Buffer.BlockCopy(raw, 0, trimmed, 0, expected);
			raw = trimmed;
		}

		int layer = atlasLayers.Count;
		atlasLayers.Add(raw);
		texLayerMap[tid] = layer;
		return layer;
	}

	static MatData ExtractMaterialData(Material mat, Dictionary<ulong, int> texLayerMap, List<byte[]> atlasLayers)
	{
		var d = new MatData
		{
			BaseTintLin = SrgbToLinear(new Color(0.55f, 0.53f, 0.50f)),
			EmissionLin = Colors.Black,
			Layer = 0f,
			Roughness = 0.8f,
			Metallic = 0f,
			UvScale = Vector2.One,
			GroutLin = Colors.White,
			GroutWidth = 0.035f,
		};
		if (mat == null) return d;

		Texture2D tex = null;
		Color albedoSrgb = new(0.55f, 0.53f, 0.50f);

		if (mat is ShaderMaterial sm)
		{
			var tc = sm.GetShaderParameter("tile_color");
			if (tc.VariantType == Variant.Type.Color)
			{
				albedoSrgb = tc.AsColor();
				var lc = sm.GetShaderParameter("line_color");
				Color lineSrgb = lc.VariantType == Variant.Type.Color ? lc.AsColor() : new Color(0.93f, 0.89f, 0.84f);
				var ts = sm.GetShaderParameter("tile_size");
				float tileSize = ts.VariantType is Variant.Type.Float or Variant.Type.Int ? Mathf.Clamp(ts.AsSingle(), 0.1f, 8.0f) : 1.0f;
				var lw = sm.GetShaderParameter("line_width");
				float lineWidth = lw.VariantType is Variant.Type.Float or Variant.Type.Int ? Mathf.Clamp(lw.AsSingle(), 0.0f, 0.3f) : 0.035f;
				var rgh = sm.GetShaderParameter("roughness");
				if (rgh.VariantType is Variant.Type.Float or Variant.Type.Int) d.Roughness = Mathf.Clamp(rgh.AsSingle(), 0.02f, 1.0f);

				d.BaseTintLin = SrgbToLinear(albedoSrgb);
				d.GroutLin = SrgbToLinear(lineSrgb);
				d.GroutWidth = lineWidth;
				d.Layer = -tileSize; // Negative layer encodes procedural world-space tile+grout in shader!
				return d;
			}

			var alb = sm.GetShaderParameter("albedo");
			albedoSrgb = alb.VariantType == Variant.Type.Color ? alb.AsColor() : Colors.White;
			var tv = sm.GetShaderParameter("albedo_tex");
			if (tv.VariantType == Variant.Type.Object) tex = tv.AsGodotObject() as Texture2D;
			var uvs = sm.GetShaderParameter("uv_scale");
			if (uvs.VariantType == Variant.Type.Vector2) d.UvScale = uvs.AsVector2();
			var rgh2 = sm.GetShaderParameter("roughness");
			if (rgh2.VariantType is Variant.Type.Float or Variant.Type.Int) d.Roughness = Mathf.Clamp(rgh2.AsSingle(), 0.02f, 1.0f);
			var met = sm.GetShaderParameter("metallic");
			if (met.VariantType is Variant.Type.Float or Variant.Type.Int) d.Metallic = Mathf.Clamp(met.AsSingle(), 0.0f, 1.0f);

			var em = sm.GetShaderParameter("emission");
			if (em.VariantType == Variant.Type.Color)
			{
				var emCol = em.AsColor();
				var ee = sm.GetShaderParameter("emission_energy");
				float energy = ee.VariantType is Variant.Type.Float or Variant.Type.Int ? Mathf.Clamp(ee.AsSingle(), 0f, 4.0f) : 1f;
				if (emCol.R + emCol.G + emCol.B > 0.01f)
				{
					var el = SrgbToLinear(emCol);
					d.EmissionLin = new Color(
						Mathf.Clamp(el.R * energy * 0.75f, 0f, 3.0f),
						Mathf.Clamp(el.G * energy * 0.75f, 0f, 3.0f),
						Mathf.Clamp(el.B * energy * 0.75f, 0f, 3.0f));
				}
			}
		}
		else if (mat is BaseMaterial3D bm)
		{
			albedoSrgb = bm.AlbedoColor;
			tex = bm.AlbedoTexture;
			d.UvScale = new Vector2(bm.Uv1Scale.X, bm.Uv1Scale.Y);
			d.Roughness = Mathf.Clamp(bm.Roughness, 0.02f, 1.0f);
			d.Metallic = Mathf.Clamp(bm.Metallic, 0.0f, 1.0f);
			if (bm.EmissionEnabled)
			{
				float energy = Mathf.Clamp(bm.EmissionEnergyMultiplier, 0f, 4.0f);
				var el = SrgbToLinear(bm.Emission);
				d.EmissionLin = new Color(
					Mathf.Clamp(el.R * energy * 0.75f, 0f, 3.0f),
					Mathf.Clamp(el.G * energy * 0.75f, 0f, 3.0f),
					Mathf.Clamp(el.B * energy * 0.75f, 0f, 3.0f));
			}
		}

		d.BaseTintLin = SrgbToLinear(albedoSrgb);
		d.Layer = GetOrAddAtlasLayer(tex, texLayerMap, atlasLayers);
		return d;
	}

	static BlasInfo GetOrBuildBlas(
		Mesh mesh,
		MeshInstance3D ownerMi,
		Dictionary<ulong, BlasInfo> cache,
		Dictionary<ulong, int> texLayerMap,
		List<byte[]> atlasLayers,
		List<GpuBvhNode> nodes,
		List<GpuTriangle> tris,
		List<GpuTriMat> triMats,
		int maxTris)
	{
		ulong matKey = 0UL;
		if (ownerMi != null)
		{
			if (ownerMi.MaterialOverride != null)
			{
				matKey = ownerMi.MaterialOverride.GetInstanceId();
			}
			else
			{
				int ovCnt = ownerMi.GetSurfaceOverrideMaterialCount();
				for (int i = 0; i < ovCnt; i++)
				{
					var ov = ownerMi.GetSurfaceOverrideMaterial(i);
					if (ov != null) matKey = (matKey * 1315423911UL) ^ ov.GetInstanceId();
				}
			}
		}
		ulong id = mesh.GetInstanceId() ^ (matKey * 0x9E3779B97F4A7C15UL);
		if (cache.TryGetValue(id, out var existing)) return existing;

		var localTris = new List<(GpuTriangle tri, GpuTriMat mat, Vector3 c, Vector3 bmin, Vector3 bmax)>(256);
		int surfCount = mesh.GetSurfaceCount();
		int rawTriCount = 0;

		for (int s = 0; s < surfCount; s++)
		{
			var arrays = mesh.SurfaceGetArrays(s);
			if (arrays.Count == 0) continue;
			var verts = arrays[(int)Mesh.ArrayType.Vertex].AsVector3Array();
			var indices = arrays[(int)Mesh.ArrayType.Index].AsInt32Array();
			rawTriCount += indices.Length > 0 ? indices.Length / 3 : verts.Length / 3;
		}
		if (rawTriCount == 0)
		{
			var empty = new BlasInfo { RootNode = uint.MaxValue };
			cache[id] = empty;
			return empty;
		}

		int step = rawTriCount > maxTris ? Math.Max(1, rawTriCount / maxTris) : 1;
		int triCursor = 0;

		for (int s = 0; s < surfCount; s++)
		{
			var arrays = mesh.SurfaceGetArrays(s);
			if (arrays.Count == 0) continue;
			var verts = arrays[(int)Mesh.ArrayType.Vertex].AsVector3Array();
			if (verts.Length < 3) continue;
			var uvs = arrays[(int)Mesh.ArrayType.TexUV].AsVector2Array();
			bool hasUvs = uvs.Length == verts.Length;
			var indices = arrays[(int)Mesh.ArrayType.Index].AsInt32Array();
			bool indexed = indices.Length >= 3;
			int count = indexed ? indices.Length / 3 : verts.Length / 3;

			Material surfMat = SafeGetSurfaceMaterial(mesh, ownerMi, s);
			MatData md = ExtractMaterialData(surfMat, texLayerMap, atlasLayers);
			bool isProcedural = md.Layer < -0.001f;

			for (int t = 0; t < count; t++)
			{
				if (step > 1 && (triCursor++ % step) != 0) continue;
				int i0 = indexed ? indices[t * 3] : t * 3;
				int i1 = indexed ? indices[t * 3 + 1] : t * 3 + 1;
				int i2 = indexed ? indices[t * 3 + 2] : t * 3 + 2;
				if ((uint)i0 >= (uint)verts.Length || (uint)i1 >= (uint)verts.Length || (uint)i2 >= (uint)verts.Length) continue;
				Vector3 v0 = verts[i0], v1 = verts[i1], v2 = verts[i2];
				Vector3 e1 = v1 - v0, e2 = v2 - v0;
				if (e1.Cross(e2).LengthSquared() < 1e-10f) continue;

				GpuTriMat gmat;
				if (isProcedural)
				{
					gmat = new GpuTriMat
					{
						U0 = md.GroutLin.R, V0 = md.GroutLin.G, U1 = md.GroutLin.B, V1 = md.GroutWidth,
						U2 = 0f, V2 = 0f, Layer = md.Layer, Rough = md.Roughness,
						EmR = md.EmissionLin.R, EmG = md.EmissionLin.G, EmB = md.EmissionLin.B, Metal = md.Metallic,
					};
				}
				else
				{
					Vector2 uv0 = hasUvs ? uvs[i0] * md.UvScale : Vector2.Zero;
					Vector2 uv1 = hasUvs ? uvs[i1] * md.UvScale : Vector2.Zero;
					Vector2 uv2 = hasUvs ? uvs[i2] * md.UvScale : Vector2.Zero;
					gmat = new GpuTriMat
					{
						U0 = uv0.X, V0 = uv0.Y, U1 = uv1.X, V1 = uv1.Y,
						U2 = uv2.X, V2 = uv2.Y, Layer = hasUvs ? md.Layer : 0f, Rough = md.Roughness,
						EmR = md.EmissionLin.R, EmG = md.EmissionLin.G, EmB = md.EmissionLin.B, Metal = md.Metallic,
					};
				}

				Vector3 bmin = v0.Min(v1).Min(v2);
				Vector3 bmax = v0.Max(v1).Max(v2);
				localTris.Add((new GpuTriangle
				{
					V0X = v0.X, V0Y = v0.Y, V0Z = v0.Z, ColR = md.BaseTintLin.R,
					E1X = e1.X, E1Y = e1.Y, E1Z = e1.Z, ColG = md.BaseTintLin.G,
					E2X = e2.X, E2Y = e2.Y, E2Z = e2.Z, ColB = md.BaseTintLin.B,
				}, gmat, (v0 + v1 + v2) * (1f / 3f), bmin, bmax));
			}
		}

		if (localTris.Count == 0)
		{
			var empty = new BlasInfo { RootNode = uint.MaxValue };
			cache[id] = empty;
			return empty;
		}

		uint rootIdx = (uint)nodes.Count;
		int n = localTris.Count;
		var order = new int[n];
		for (int i = 0; i < n; i++) order[i] = i;

		nodes.Add(new GpuBvhNode());
		BuildBlasRecursive(nodes, tris, triMats, localTris, order, (int)rootIdx, 0, n);

		var rootNode = nodes[(int)rootIdx];
		var bounds = new Aabb(
			new Vector3(rootNode.MinX, rootNode.MinY, rootNode.MinZ),
			new Vector3(rootNode.MaxX - rootNode.MinX, rootNode.MaxY - rootNode.MinY, rootNode.MaxZ - rootNode.MinZ));

		var info = new BlasInfo { RootNode = rootIdx, LocalBounds = bounds };
		cache[id] = info;
		return info;
	}

	static float HalfArea(Vector3 bmin, Vector3 bmax)
	{
		Vector3 e = bmax - bmin;
		return MathF.Max(0f, e.X * e.Y + e.Y * e.Z + e.Z * e.X);
	}

	struct SahBin
	{
		public Vector3 Min, Max;
		public int Count;
	}

	static void BuildBlasRecursive(
		List<GpuBvhNode> nodes,
		List<GpuTriangle> outTris,
		List<GpuTriMat> outMats,
		List<(GpuTriangle tri, GpuTriMat mat, Vector3 c, Vector3 bmin, Vector3 bmax)> src,
		int[] order,
		int nodeIdx,
		int start,
		int count)
	{
		Vector3 bmin = new(float.PositiveInfinity, float.PositiveInfinity, float.PositiveInfinity);
		Vector3 bmax = new(float.NegativeInfinity, float.NegativeInfinity, float.NegativeInfinity);
		Vector3 cmin = bmin, cmax = bmax;

		for (int i = start; i < start + count; i++)
		{
			var item = src[order[i]];
			bmin = bmin.Min(item.bmin);
			bmax = bmax.Max(item.bmax);
			cmin = cmin.Min(item.c);
			cmax = cmax.Max(item.c);
		}

		if (count <= 4)
		{
			uint firstTri = (uint)outTris.Count;
			for (int i = start; i < start + count; i++)
			{
				var item = src[order[i]];
				outTris.Add(item.tri);
				outMats.Add(item.mat);
			}
			nodes[nodeIdx] = new GpuBvhNode
			{
				MinX = bmin.X, MinY = bmin.Y, MinZ = bmin.Z, LeftOrFirst = firstTri,
				MaxX = bmax.X, MaxY = bmax.Y, MaxZ = bmax.Z, Count = (uint)count,
			};
			return;
		}

		const int NumBins = 8;
		Span<SahBin> bins = stackalloc SahBin[NumBins];
		Span<float> leftArea = stackalloc float[NumBins - 1];
		Span<int> leftCount = stackalloc int[NumBins - 1];

		int bestAxis = -1;
		float bestPos = 0f;
		float bestCost = float.PositiveInfinity;
		Vector3 cext = cmax - cmin;

		for (int axis = 0; axis < 3; axis++)
		{
			float ext = cext[axis];
			if (ext < 1e-6f) continue;

			for (int b = 0; b < NumBins; b++)
			{
				bins[b].Min = new Vector3(float.PositiveInfinity, float.PositiveInfinity, float.PositiveInfinity);
				bins[b].Max = new Vector3(float.NegativeInfinity, float.NegativeInfinity, float.NegativeInfinity);
				bins[b].Count = 0;
			}

			float invExt = NumBins / ext;
			float c0 = cmin[axis];
			for (int i = start; i < start + count; i++)
			{
				var item = src[order[i]];
				int bi = Math.Clamp((int)((item.c[axis] - c0) * invExt), 0, NumBins - 1);
				bins[bi].Count++;
				bins[bi].Min = bins[bi].Min.Min(item.bmin);
				bins[bi].Max = bins[bi].Max.Max(item.bmax);
			}

			Vector3 lmin = new(float.PositiveInfinity, float.PositiveInfinity, float.PositiveInfinity);
			Vector3 lmax = new(float.NegativeInfinity, float.NegativeInfinity, float.NegativeInfinity);
			int lcnt = 0;
			for (int b = 0; b < NumBins - 1; b++)
			{
				if (bins[b].Count > 0)
				{
					lmin = lmin.Min(bins[b].Min);
					lmax = lmax.Max(bins[b].Max);
					lcnt += bins[b].Count;
				}
				leftCount[b] = lcnt;
				leftArea[b] = lcnt > 0 ? HalfArea(lmin, lmax) : 0f;
			}

			Vector3 rmin = new(float.PositiveInfinity, float.PositiveInfinity, float.PositiveInfinity);
			Vector3 rmax = new(float.NegativeInfinity, float.NegativeInfinity, float.NegativeInfinity);
			int rcnt = 0;
			float binWidth = ext / NumBins;
			for (int b = NumBins - 1; b >= 1; b--)
			{
				if (bins[b].Count > 0)
				{
					rmin = rmin.Min(bins[b].Min);
					rmax = rmax.Max(bins[b].Max);
					rcnt += bins[b].Count;
				}
				int lc = leftCount[b - 1];
				if (lc == 0 || rcnt == 0) continue;
				float cost = lc * leftArea[b - 1] + rcnt * HalfArea(rmin, rmax);
				if (cost < bestCost)
				{
					bestCost = cost;
					bestAxis = axis;
					bestPos = c0 + b * binWidth;
				}
			}
		}

		int mid = start;
		int end = start + count;
		if (bestAxis >= 0)
		{
			for (int i = start; i < end; i++)
			{
				if (src[order[i]].c[bestAxis] < bestPos)
				{
					(order[i], order[mid]) = (order[mid], order[i]);
					mid++;
				}
			}
		}

		if (mid == start || mid == end)
			mid = start + (count >> 1);

		int leftIdx = nodes.Count;
		nodes.Add(new GpuBvhNode());
		nodes.Add(new GpuBvhNode());

		nodes[nodeIdx] = new GpuBvhNode
		{
			MinX = bmin.X, MinY = bmin.Y, MinZ = bmin.Z, LeftOrFirst = (uint)leftIdx,
			MaxX = bmax.X, MaxY = bmax.Y, MaxZ = bmax.Z, Count = 0,
		};

		BuildBlasRecursive(nodes, outTris, outMats, src, order, leftIdx, start, mid - start);
		BuildBlasRecursive(nodes, outTris, outMats, src, order, leftIdx + 1, mid, end - mid);
	}

	void RefreshDynamicInstances()
	{
		bool changed = false;
		lock (_lock)
		{
			for (int i = 0; i < _instances.Count; i++)
			{
				var inst = _instances[i];
				if (inst.Node == null || !GodotObject.IsInstanceValid(inst.Node) || !inst.Node.IsInsideTree())
				{
					if (inst.LastVisible) { inst.LastVisible = false; changed = true; }
					continue;
				}
				bool vis = inst.Node.IsVisibleInTree();
				if (vis != inst.LastVisible)
				{
					inst.LastVisible = vis;
					if (vis) inst.LastTransform = inst.Node.GlobalTransform;
					changed = true;
					continue;
				}
				if (!vis || !inst.IsDynamic) continue;
				var xf = inst.Node.GlobalTransform;
				if (!xf.IsEqualApprox(inst.LastTransform))
				{
					inst.LastTransform = xf;
					changed = true;
				}
			}
			if (changed) RebuildTlasLocked();
		}
	}

	void RebuildTlasLocked()
	{
		int count = _instances.Count;
		var gpuList = new List<GpuInstance>(count);

		for (int i = 0; i < count; i++)
		{
			var inst = _instances[i];
			if (!inst.LastVisible) continue;

			var xf = inst.LastTransform;
			var inv = xf.AffineInverse();
			var wb = TransformAabb(xf, inst.LocalBounds);

			gpuList.Add(new GpuInstance
			{
				R0X = inv.Basis.Row0.X, R0Y = inv.Basis.Row0.Y, R0Z = inv.Basis.Row0.Z, R0W = inv.Origin.X,
				R1X = inv.Basis.Row1.X, R1Y = inv.Basis.Row1.Y, R1Z = inv.Basis.Row1.Z, R1W = inv.Origin.Y,
				R2X = inv.Basis.Row2.X, R2Y = inv.Basis.Row2.Y, R2Z = inv.Basis.Row2.Z, R2W = inv.Origin.Z,
				MinX = wb.Position.X, MinY = wb.Position.Y, MinZ = wb.Position.Z,
				BlasRoot = inst.BlasRoot,
				MaxX = wb.End.X, MaxY = wb.End.Y, MaxZ = wb.End.Z,
				Flags = 1u,
			});
		}

		if (gpuList.Count == 0)
		{
			_gpuInstances = new[] { new GpuInstance() };
			_tlasNodes = new[] { new GpuBvhNode() };
			_tlasVersion++;
			return;
		}

		_gpuInstances = gpuList.ToArray();
		int n = _gpuInstances.Length;
		if (_tlasIndices.Length < n) _tlasIndices = new int[n];
		if (_tlasCentroids.Length < n) _tlasCentroids = new Vector3[n];
		for (int i = 0; i < n; i++)
		{
			_tlasIndices[i] = i;
			var g = _gpuInstances[i];
			_tlasCentroids[i] = new Vector3((g.MinX + g.MaxX) * 0.5f, (g.MinY + g.MaxY) * 0.5f, (g.MinZ + g.MaxZ) * 0.5f);
		}

		var tlasList = new List<GpuBvhNode>(n * 2);
		tlasList.Add(new GpuBvhNode());
		BuildTlasRecursive(tlasList, _gpuInstances, _tlasIndices, _tlasCentroids, 0, 0, n);
		_tlasNodes = tlasList.ToArray();
		_tlasVersion++;
	}

	static void BuildTlasRecursive(
		List<GpuBvhNode> nodes,
		GpuInstance[] insts,
		int[] order,
		Vector3[] centroids,
		int nodeIdx,
		int start,
		int count)
	{
		Vector3 bmin = new(float.PositiveInfinity, float.PositiveInfinity, float.PositiveInfinity);
		Vector3 bmax = new(float.NegativeInfinity, float.NegativeInfinity, float.NegativeInfinity);
		Vector3 cmin = bmin, cmax = bmax;

		for (int i = start; i < start + count; i++)
		{
			int idx = order[i];
			var g = insts[idx];
			bmin = bmin.Min(new Vector3(g.MinX, g.MinY, g.MinZ));
			bmax = bmax.Max(new Vector3(g.MaxX, g.MaxY, g.MaxZ));
			cmin = cmin.Min(centroids[idx]);
			cmax = cmax.Max(centroids[idx]);
		}

		if (count == 1)
		{
			nodes[nodeIdx] = new GpuBvhNode
			{
				MinX = bmin.X, MinY = bmin.Y, MinZ = bmin.Z, LeftOrFirst = (uint)order[start],
				MaxX = bmax.X, MaxY = bmax.Y, MaxZ = bmax.Z, Count = 1u,
			};
			return;
		}

		const int NumBins = 8;
		Span<SahBin> bins = stackalloc SahBin[NumBins];
		Span<float> leftArea = stackalloc float[NumBins - 1];
		Span<int> leftCount = stackalloc int[NumBins - 1];

		int bestAxis = -1;
		float bestPos = 0f;
		float bestCost = float.PositiveInfinity;
		Vector3 cext = cmax - cmin;

		for (int axis = 0; axis < 3; axis++)
		{
			float ext = cext[axis];
			if (ext < 1e-6f) continue;

			for (int b = 0; b < NumBins; b++)
			{
				bins[b].Min = new Vector3(float.PositiveInfinity, float.PositiveInfinity, float.PositiveInfinity);
				bins[b].Max = new Vector3(float.NegativeInfinity, float.NegativeInfinity, float.NegativeInfinity);
				bins[b].Count = 0;
			}

			float invExt = NumBins / ext;
			float c0 = cmin[axis];
			for (int i = start; i < start + count; i++)
			{
				int idx = order[i];
				var g = insts[idx];
				int bi = Math.Clamp((int)((centroids[idx][axis] - c0) * invExt), 0, NumBins - 1);
				bins[bi].Count++;
				bins[bi].Min = bins[bi].Min.Min(new Vector3(g.MinX, g.MinY, g.MinZ));
				bins[bi].Max = bins[bi].Max.Max(new Vector3(g.MaxX, g.MaxY, g.MaxZ));
			}

			Vector3 lmin = new(float.PositiveInfinity, float.PositiveInfinity, float.PositiveInfinity);
			Vector3 lmax = new(float.NegativeInfinity, float.NegativeInfinity, float.NegativeInfinity);
			int lcnt = 0;
			for (int b = 0; b < NumBins - 1; b++)
			{
				if (bins[b].Count > 0)
				{
					lmin = lmin.Min(bins[b].Min);
					lmax = lmax.Max(bins[b].Max);
					lcnt += bins[b].Count;
				}
				leftCount[b] = lcnt;
				leftArea[b] = lcnt > 0 ? HalfArea(lmin, lmax) : 0f;
			}

			Vector3 rmin = new(float.PositiveInfinity, float.PositiveInfinity, float.PositiveInfinity);
			Vector3 rmax = new(float.NegativeInfinity, float.NegativeInfinity, float.NegativeInfinity);
			int rcnt = 0;
			float binWidth = ext / NumBins;
			for (int b = NumBins - 1; b >= 1; b--)
			{
				if (bins[b].Count > 0)
				{
					rmin = rmin.Min(bins[b].Min);
					rmax = rmax.Max(bins[b].Max);
					rcnt += bins[b].Count;
				}
				int lc = leftCount[b - 1];
				if (lc == 0 || rcnt == 0) continue;
				float cost = lc * leftArea[b - 1] + rcnt * HalfArea(rmin, rmax);
				if (cost < bestCost)
				{
					bestCost = cost;
					bestAxis = axis;
					bestPos = c0 + b * binWidth;
				}
			}
		}

		int mid = start;
		int end = start + count;
		if (bestAxis >= 0)
		{
			for (int i = start; i < end; i++)
			{
				if (centroids[order[i]][bestAxis] < bestPos)
				{
					(order[i], order[mid]) = (order[mid], order[i]);
					mid++;
				}
			}
		}
		if (mid == start || mid == end) mid = start + (count >> 1);

		int leftIdx = nodes.Count;
		nodes.Add(new GpuBvhNode());
		nodes.Add(new GpuBvhNode());
		nodes[nodeIdx] = new GpuBvhNode
		{
			MinX = bmin.X, MinY = bmin.Y, MinZ = bmin.Z, LeftOrFirst = (uint)leftIdx,
			MaxX = bmax.X, MaxY = bmax.Y, MaxZ = bmax.Z, Count = 0u,
		};

		BuildTlasRecursive(nodes, insts, order, centroids, leftIdx, start, mid - start);
		BuildTlasRecursive(nodes, insts, order, centroids, leftIdx + 1, mid, end - mid);
	}

	static Aabb TransformAabb(Transform3D xf, Aabb aabb)
	{
		Vector3 p0 = aabb.Position;
		Vector3 sz = aabb.Size;
		Vector3 bmin = new(float.PositiveInfinity, float.PositiveInfinity, float.PositiveInfinity);
		Vector3 bmax = new(float.NegativeInfinity, float.NegativeInfinity, float.NegativeInfinity);
		for (int i = 0; i < 8; i++)
		{
			Vector3 corner = new(
				p0.X + ((i & 1) != 0 ? sz.X : 0f),
				p0.Y + ((i & 2) != 0 ? sz.Y : 0f),
				p0.Z + ((i & 4) != 0 ? sz.Z : 0f));
			Vector3 w = xf * corner;
			bmin = bmin.Min(w);
			bmax = bmax.Max(w);
		}
		return new Aabb(bmin, bmax - bmin);
	}

	void RefreshLights(Node root)
	{
		var cam = root.GetViewport()?.GetCamera3D();
		Vector3 camPos;
		lock (_lock)
		{
			camPos = _hasActiveCamPos ? _activeCamPos : (cam != null ? cam.GlobalPosition : Vector3.Zero);
		}

		var candidates = new List<(Light3D light, float score)>(16);
		DirectionalLight3D bestSun = null;

		for (int i = 0; i < _lights.Count; i++)
		{
			var l = _lights[i];
			if (l == null || !GodotObject.IsInstanceValid(l) || !l.IsInsideTree() || !l.IsVisibleInTree())
				continue;
			if (l is DirectionalLight3D dl)
			{
				if (dl.ShadowEnabled && (bestSun == null || GetSunLux(dl) > GetSunLux(bestSun)))
					bestSun = dl;
			}
			else
			{
				float range = l is SpotLight3D sl ? sl.SpotRange : l is OmniLight3D ol ? ol.OmniRange : 8f;
				float lumens = GetLocalLumens(l);
				// Ignore disabled/zero-energy or stray unconfigured lights (e.g. Blender default 4096m lamps)
				if (range <= 0.1f || range > 45f || lumens <= 1f || l.LightEnergy <= 0.01f) continue;
				float d = camPos.DistanceTo(l.GlobalPosition);
				if (d < range + 16f)
					candidates.Add((l, d + (l.ShadowEnabled ? 0f : 4f)));
			}
		}

		// Grab active held lights under player camera (flashlight, lantern, candle, weapon light)
		if (cam != null && GodotObject.IsInstanceValid(cam))
		{
			foreach (var n in cam.FindChildren("*", "Light3D", true, false))
			{
				if (n is Light3D hl && hl.IsVisibleInTree() && hl.LightEnergy > 0.01f && GetLocalLumens(hl) > 1f)
					candidates.Add((hl, -10f));
			}
		}

		candidates.Sort((a, b) => a.score.CompareTo(b.score));

		// Read active WorldEnvironment fog, volumetric fog, and sky colors
		Godot.Environment activeEnv = null;
		foreach (var n in root.FindChildren("*", "WorldEnvironment", true, false))
		{
			if (n is WorldEnvironment we && we.Environment != null) { activeEnv = we.Environment; break; }
		}

		lock (_lock)
		{
			if (activeEnv != null)
			{
				_fogEnabled = activeEnv.FogEnabled;
				_fogMode = (int)activeEnv.FogMode;
				_fogDensity = activeEnv.FogDensity;
				_fogDepthBegin = activeEnv.FogDepthBegin;
				_fogDepthEnd = activeEnv.FogDepthEnd;
				_fogDepthCurve = activeEnv.FogDepthCurve;
				_volFogEnabled = activeEnv.VolumetricFogEnabled;
				_volFogDensity = activeEnv.VolumetricFogDensity;
				_volFogLength = activeEnv.VolumetricFogLength;

				if (activeEnv.Sky?.SkyMaterial is ProceduralSkyMaterial psm)
				{
					_skyTopColor = SrgbToLinear(psm.SkyTopColor);
					_skyHorizonColor = SrgbToLinear(psm.SkyHorizonColor);
				}
			}
			else
			{
				_fogEnabled = false;
				_volFogEnabled = false;
			}

			if (bestSun != null)
			{
				_hasSun = true;
				_sunDir = bestSun.GlobalTransform.Basis.Z.Normalized();
				_sunIntensity = GetSunLux(bestSun);
				_sunColor = SrgbToLinear(bestSun.LightColor);
			}
			else
			{
				_hasSun = false;
				_sunIntensity = 0f;
				_sunColor = Colors.White;
			}

			int n = Math.Min(candidates.Count, _gpuLights.Length);
			_lightCount = n;
			for (int i = 0; i < n; i++)
			{
				var l = candidates[i].light;
				Vector3 pos = l.GlobalPosition;
				Vector3 fwd = (-l.GlobalTransform.Basis.Z).Normalized();
				float range = l is SpotLight3D sl ? sl.SpotRange : l is OmniLight3D ol ? ol.OmniRange : 10f;
				float cosOuter = l is SpotLight3D sl2 ? Mathf.Cos(Mathf.DegToRad(sl2.SpotAngle)) : -2f;
				float lumens = GetLocalLumens(l);
				Color lc = SrgbToLinear(l.LightColor);
				_gpuLights[i] = new GpuLight
				{
					PosX = pos.X, PosY = pos.Y, PosZ = pos.Z, Range = range,
					DirX = fwd.X, DirY = fwd.Y, DirZ = fwd.Z, CosOuter = cosOuter,
					ColR = lc.R * lumens, ColG = lc.G * lumens, ColB = lc.B * lumens,
					Radius = l.ShadowEnabled ? 0.045f : -0.045f,
				};
			}
		}
	}

	public struct Snapshot
	{
		public int StaticVersion;
		public int TlasVersion;
		public GpuBvhNode[] BlasNodes;
		public GpuTriangle[] Triangles;
		public GpuTriMat[] TriMats;
		public byte[][] AtlasLayers;
		public GpuBvhNode[] TlasNodes;
		public GpuInstance[] Instances;
		public GpuLight[] Lights;
		public int LightCount;
		public bool HasSun;
		public Vector3 SunDir;
		public Color SunColor;
		public float SunIntensity;
		public Color SkyTopColor;
		public Color SkyHorizonColor;
		public bool FogEnabled;
		public int FogMode;
		public float FogDensity;
		public float FogDepthBegin;
		public float FogDepthEnd;
		public float FogDepthCurve;
		public bool VolFogEnabled;
		public float VolFogDensity;
		public float VolFogLength;
	}

	public Snapshot GetSnapshot()
	{
		lock (_lock)
		{
			var lightsCopy = new GpuLight[8];
			Array.Copy(_gpuLights, lightsCopy, 8);
			return new Snapshot
			{
				StaticVersion = _staticVersion,
				TlasVersion = _tlasVersion,
				BlasNodes = _blasNodes,
				Triangles = _triangles,
				TriMats = _triMats,
				AtlasLayers = _atlasLayers,
				TlasNodes = _tlasNodes,
				Instances = _gpuInstances,
				Lights = lightsCopy,
				LightCount = _lightCount,
				HasSun = _hasSun,
				SunDir = _sunDir,
				SunColor = _sunColor,
				SunIntensity = _sunIntensity,
				SkyTopColor = _skyTopColor,
				SkyHorizonColor = _skyHorizonColor,
				FogEnabled = _fogEnabled,
				FogMode = _fogMode,
				FogDensity = _fogDensity,
				FogDepthBegin = _fogDepthBegin,
				FogDepthEnd = _fogDepthEnd,
				FogDepthCurve = _fogDepthCurve,
				VolFogEnabled = _volFogEnabled,
				VolFogDensity = _volFogDensity,
				VolFogLength = _volFogLength,
			};
		}
	}
}
