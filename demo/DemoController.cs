using Godot;
using GpuBvhRayTracing;

namespace GpuBvhRayTracing.Demo;

/// <summary>
/// Interactive showcase controller for the standalone GPU BVH Ray Tracing CompositorEffect demo.
/// Hold RMB + WASD/QE to fly, F7 toggle RT, F8 cycle debug/split views, 1-5 trace patterns,
/// P pixel-perfect shadows, G/R cycle GI/Reflection bounces, F flashlight.
/// </summary>
public partial class DemoController : Node3D
{
	[Export] public Camera3D Camera;
	[Export] public WorldEnvironment WorldEnv;
	[Export] public SpotLight3D Flashlight;
	[Export] public Node3D SpinningCube;
	[Export] public Label HudLabel;

	RayTracedCompositorEffect _rt;
	bool _looking;
	float _yaw;
	float _pitch;

	public override void _Ready()
	{
		if (Camera != null)
		{
			_yaw = Camera.Rotation.Y;
			_pitch = Camera.Rotation.X;
		}
		if (WorldEnv?.Compositor != null)
		{
			foreach (var eff in WorldEnv.Compositor.CompositorEffects)
			{
				if (eff is RayTracedCompositorEffect rt)
				{
					_rt = rt;
					break;
				}
			}
		}
	}

	public override void _ExitTree()
	{
		RayTracedCompositorEffect.ReleaseAll();
		RayTraceScene.Shared.Invalidate();
	}

	public override void _Process(double delta)
	{
		float dt = (float)delta;
		if (SpinningCube != null)
		{
			SpinningCube.RotateY(dt * 0.75f);
			SpinningCube.RotateX(dt * 0.45f);
		}

		if (Camera != null)
		{
			Vector3 move = Vector3.Zero;
			if (Input.IsKeyPressed(Key.W)) move -= Camera.GlobalTransform.Basis.Z;
			if (Input.IsKeyPressed(Key.S)) move += Camera.GlobalTransform.Basis.Z;
			if (Input.IsKeyPressed(Key.A)) move -= Camera.GlobalTransform.Basis.X;
			if (Input.IsKeyPressed(Key.D)) move += Camera.GlobalTransform.Basis.X;
			if (Input.IsKeyPressed(Key.E)) move += Vector3.Up;
			if (Input.IsKeyPressed(Key.Q)) move -= Vector3.Up;
			if (move.LengthSquared() > 0.001f)
			{
				float speed = Input.IsKeyPressed(Key.Shift) ? 8.5f : 4.2f;
				Camera.GlobalPosition += move.Normalized() * speed * dt;
			}
		}

		if (HudLabel != null)
		{
			string dbg = (RayTracedCompositorEffect.RuntimeDebugOverride ?? _rt?.Debug ?? RayTracedCompositorEffect.DebugMode.Final).ToString();
			string pat = _rt != null ? _rt.TracePattern.ToString() : "-";
			string sh = _rt != null && _rt.PixelPerfectShadows ? "Pixel-Perfect" : "Soft Penumbra";
			int giB = _rt?.GiBounces ?? 1;
			int rfB = _rt?.ReflectionBounces ?? 1;
			string state = RayTracedCompositorEffect.LastFrameActive ? "ON" : "OFF";
			HudLabel.Text =
				$"GPU BVH Ray Tracing: {state}  |  {Engine.GetFramesPerSecond()} FPS  |  BVH: {RayTraceScene.Shared.InstanceCount} inst / {RayTraceScene.Shared.TriangleCount} tris\n" +
				$"Pattern: {pat}  |  Shadows: {sh}  |  GI Bounces: {giB}  |  Refl Bounces: {rfB}  |  View: {dbg}\n" +
				"[RMB+WASD] Fly   [F7] Toggle RT   [F8] Debug/Split   [1-5] Pattern   [P] Shadow Mode   [G/R] Bounces   [F] Flashlight";
		}
	}

	public override void _Input(InputEvent e)
	{
		if (e is InputEventMouseButton mb && mb.ButtonIndex == MouseButton.Right)
		{
			_looking = mb.Pressed;
			Input.MouseMode = _looking ? Input.MouseModeEnum.Captured : Input.MouseModeEnum.Visible;
		}
		else if (_looking && e is InputEventMouseMotion mm && Camera != null)
		{
			_yaw -= mm.Relative.X * 0.003f;
			_pitch = Mathf.Clamp(_pitch - mm.Relative.Y * 0.003f, -1.45f, 1.45f);
			Camera.Rotation = new Vector3(_pitch, _yaw, 0f);
		}
		else if (e is InputEventKey k && k.Pressed && !k.Echo)
		{
			switch (k.Keycode)
			{
				case Key.F7:
					RayTracedCompositorEffect.GlobalEnabled = !RayTracedCompositorEffect.GlobalEnabled;
					break;
				case Key.F8:
					var cur = RayTracedCompositorEffect.RuntimeDebugOverride ?? _rt?.Debug ?? RayTracedCompositorEffect.DebugMode.Final;
					var next = (RayTracedCompositorEffect.DebugMode)(((int)cur + 1) % 7);
					RayTracedCompositorEffect.RuntimeDebugOverride = next == RayTracedCompositorEffect.DebugMode.Final ? null : next;
					break;
				case Key.Key1: if (_rt != null) _rt.TracePattern = RayTracedCompositorEffect.TracePatternMode.Full; break;
				case Key.Key2: if (_rt != null) _rt.TracePattern = RayTracedCompositorEffect.TracePatternMode.Checkerboard2x; break;
				case Key.Key3: if (_rt != null) _rt.TracePattern = RayTracedCompositorEffect.TracePatternMode.InterlacedHorizontal; break;
				case Key.Key4: if (_rt != null) _rt.TracePattern = RayTracedCompositorEffect.TracePatternMode.InterlacedVertical; break;
				case Key.Key5: if (_rt != null) _rt.TracePattern = RayTracedCompositorEffect.TracePatternMode.Quarter2x2; break;
				case Key.P: if (_rt != null) _rt.PixelPerfectShadows = !_rt.PixelPerfectShadows; break;
				case Key.G: if (_rt != null) _rt.GiBounces = (_rt.GiBounces % 4) + 1; break;
				case Key.R: if (_rt != null) _rt.ReflectionBounces = (_rt.ReflectionBounces % 4) + 1; break;
				case Key.F: if (Flashlight != null) Flashlight.Visible = !Flashlight.Visible; break;
			}
		}
	}
}
