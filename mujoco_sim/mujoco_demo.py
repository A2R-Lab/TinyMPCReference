"""
MuJoCo Crazyflie 2 Demo  —  Hover + Figure-8
TinyMPC controller  ×  MuJoCo Crazyflie 2 model
Visualization techniques adapted from run_crazyflie_figure8.py:
  • glowing position-trail rendered as MuJoCo capsule geometry
  • sphere marker at the current drone position
  • floor reflections (mjRND_REFLECTION)
  • free MjvCamera with azimuth / elevation / distance / lookat
  • raw-RGB pipe directly into ffmpeg subprocess (no imageio overhead)

Source model:
  https://github.com/google-deepmind/mujoco_menagerie/tree/main/bitcraze_crazyflie_2
"""
import os, subprocess
os.environ.setdefault("MUJOCO_GL", "egl")

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation as spRot

from src.quadrotor import QuadrotorDynamics
from src.tinympc import TinyMPC
from utils.hover_simulation import simulate_with_controller as hover_simulate
from utils.traj_simulation import simulate_with_controller as traj_simulate
from utils.reference_trajectories import Figure8Reference

# ─────────────────────────────────────────────────────────────────────────────
# Paths & global constants
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
OUTPUT_DIR = SCRIPT_DIR / "videos"
OUTPUT_DIR.mkdir(exist_ok=True)

VIDEO_FPS = 60
VIDEO_W   = 1280
VIDEO_H   = 720

HOVER_Z    = 1.2    # m above ground, hover target
FIGURE8_Z  = 1.2   # m above ground, figure-8 centre height

# Trail / sphere visual params  (from reference script)
TRAIL_LEN   = 400
TRAIL_RGBA  = np.array([1.0, 0.50, 0.10, 0.90], dtype=np.float32)  # warm orange
TRAIL_WIDTH = 0.004                                                   # capsule radius [m]
SPHERE_RGBA = np.array([1.0, 0.85, 0.10, 1.00], dtype=np.float32)  # bright gold
SPHERE_SIZE = 0.016                                                   # radius [m]

# Reference-path ghost trail
REF_RGBA  = np.array([0.20, 0.70, 1.00, 0.45], dtype=np.float32)   # cyan ghost
REF_WIDTH = 0.003

# ─────────────────────────────────────────────────────────────────────────────
# Visualization primitives  (ported from run_crazyflie_figure8.py)
# ─────────────────────────────────────────────────────────────────────────────
def add_trail_to_scene(scene, trail: list[np.ndarray],
                       rgba: np.ndarray, width: float = TRAIL_WIDTH):
    """Draw a coloured capsule trail connecting consecutive 3-D positions."""
    for i in range(len(trail) - 1):
        if scene.ngeom >= scene.maxgeom:
            break
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3), np.zeros(3),
            np.eye(3).flatten(), rgba,
        )
        mujoco.mjv_connector(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            width, trail[i], trail[i + 1],
        )
        scene.geoms[scene.ngeom].rgba[:] = rgba
        scene.ngeom += 1


def add_sphere_to_scene(scene, pos: np.ndarray,
                        rgba: np.ndarray, size: float = SPHERE_SIZE):
    """Draw a single coloured sphere at *pos*."""
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([size, 0.0, 0.0]),
        pos, np.eye(3).flatten(), rgba,
    )
    scene.ngeom += 1


# ─────────────────────────────────────────────────────────────────────────────
# Free camera factory
# ─────────────────────────────────────────────────────────────────────────────
def make_camera(azimuth: float, elevation: float,
                distance: float, lookat: list[float]) -> mujoco.MjvCamera:
    cam           = mujoco.MjvCamera()
    cam.type      = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth   = azimuth
    cam.elevation = elevation
    cam.distance  = distance
    cam.lookat[:] = lookat
    return cam


# ─────────────────────────────────────────────────────────────────────────────
# ffmpeg raw-pipe writer  (from reference script)
# ─────────────────────────────────────────────────────────────────────────────
def open_ffmpeg(path: Path, w: int, h: int, fps: int) -> subprocess.Popen:
    path.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24",
            "-r", str(fps), "-i", "-",
            "-vcodec", "libx264", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-crf", "18",
            str(path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )


# ─────────────────────────────────────────────────────────────────────────────
# PIL text overlay (kept from previous version)
# ─────────────────────────────────────────────────────────────────────────────
try:
    _FONT    = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
    _FONT_SM = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
except Exception:
    _FONT = _FONT_SM = ImageFont.load_default()


def add_overlay(frame: np.ndarray, title: str, subtitle: str,
                step: int, total: int, fps: int = VIDEO_FPS,
                legend: list[tuple[tuple[int,int,int], str]] | None = None,
                ) -> np.ndarray:
    """
    Burn HUD onto *frame*.

    legend  – optional list of (RGB-tuple, label) pairs drawn as a
              colour-swatch legend box in the bottom-left corner.
              e.g. [((255,140,30), "Actual path"), ((50,180,255), "Reference")]
    """
    img  = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")

    # ── Dark top bar ──────────────────────────────────────────────────────
    draw.rectangle([(0, 0), (VIDEO_W, 68)], fill=(0, 0, 0, 200))
    draw.text((18, 8),  title,    font=_FONT,    fill=(255, 255, 255, 255))
    draw.text((18, 48), subtitle, font=_FONT_SM, fill=(190, 225, 255, 220))

    # ── Progress bar  (top-right) ─────────────────────────────────────────
    bx, by, bw, bh = VIDEO_W - 225, 14, 190, 10
    draw.rectangle([(bx, by), (bx + bw, by + bh)], fill=(40, 40, 40, 220))
    frac = step / max(total - 1, 1)
    draw.rectangle([(bx, by), (bx + int(bw * frac), by + bh)],
                   fill=(70, 210, 110, 230))
    draw.text((bx, by + bh + 3),
              f"t = {step / fps:.2f} s  ({step}/{total})",
              font=_FONT_SM, fill=(160, 215, 165, 220))

    # ── Legend box  (bottom-left) ─────────────────────────────────────────
    if legend:
        pad      = 10          # inner padding
        swatch_w = 32          # coloured rectangle width
        swatch_h = 14          # coloured rectangle height
        gap      = 8           # gap between swatch and text
        row_h    = 28          # height per legend row
        margin   = 16          # distance from frame edge

        # Measure widest label
        max_text_w = max(
            draw.textlength(label, font=_FONT_SM) for _, label in legend
        )
        box_w = pad + swatch_w + gap + int(max_text_w) + pad
        box_h = pad + len(legend) * row_h + pad - (row_h - swatch_h)

        lx = margin
        ly = VIDEO_H - margin - box_h

        # Dark semi-transparent background
        draw.rounded_rectangle(
            [(lx, ly), (lx + box_w, ly + box_h)],
            radius=6, fill=(0, 0, 0, 175)
        )

        for idx, (rgb, label) in enumerate(legend):
            sx = lx + pad
            sy = ly + pad + idx * row_h
            # Coloured swatch
            draw.rounded_rectangle(
                [(sx, sy), (sx + swatch_w, sy + swatch_h)],
                radius=3, fill=(*rgb, 230)
            )
            # Label text
            draw.text((sx + swatch_w + gap, sy - 3),
                      label, font=_FONT_SM, fill=(240, 240, 240, 240))

    return np.array(img.convert("RGB"))


# ─────────────────────────────────────────────────────────────────────────────
# Scene XML builders
# ─────────────────────────────────────────────────────────────────────────────
_SCENE_TEMPLATE = """\
<mujoco model="{name}">
  <include file="cf2.xml"/>
  <statistic center="{cx} {cy} {cz}" extent="{ext}" meansize=".05"/>

  <visual>
    <headlight diffuse="0.65 0.65 0.65" ambient="0.30 0.30 0.30" specular="0 0 0"/>
    <rgba haze="0.12 0.22 0.32 1"/>
    <global offwidth="1280" offheight="720"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient"
             rgb1="0.28 0.48 0.68" rgb2="0.0 0.0 0.05"
             width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge"
             rgb1="0.22 0.32 0.42" rgb2="0.10 0.18 0.28"
             markrgb="0.75 0.75 0.75" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true"
              texrepeat="10 10" reflectance="0.35"/>
  </asset>

  <worldbody>
    <light pos="0 0 4"   dir="0 0 -1" directional="true"  diffuse="0.75 0.75 0.75"/>
    <light pos="2 -2 3"  dir="-1 1 -1" directional="false" diffuse="0.35 0.35 0.40"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
  </worldbody>
</mujoco>
"""


def write_scene(name: str, center: list, extent: float) -> Path:
    cx, cy, cz = center
    xml  = _SCENE_TEMPLATE.format(
        name=name, cx=cx, cy=cy, cz=cz, ext=extent)
    path = SCRIPT_DIR / "crazyflie2" / f"{name.replace(' ','_')}.xml"
    path.write_text(xml)
    return path


def load_model(xml_path: Path):
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    return m, d


# ─────────────────────────────────────────────────────────────────────────────
# Core renderer  (all reference-script techniques applied here)
# ─────────────────────────────────────────────────────────────────────────────
def render_and_encode(
    model, data, states: list[np.ndarray],
    out_path: Path, cam: mujoco.MjvCamera,
    title: str, subtitle: str,
    ref_positions: list[np.ndarray] | None = None,
    legend: list[tuple[tuple[int,int,int], str]] | None = None,
):
    """
    Kinematically replay *states* through MuJoCo, add trail + sphere overlays,
    enable reflections, then pipe raw RGB → ffmpeg.

    states:         list of 13-d state vectors [pos(3), quat_wxyz(4), …]
    ref_positions:  optional list of 3-d reference positions (ghosted trail)
    """
    n         = len(states)
    pos_trail: list[np.ndarray] = []

    renderer = mujoco.Renderer(model, height=VIDEO_H, width=VIDEO_W)
    ff       = open_ffmpeg(out_path, VIDEO_W, VIDEO_H, VIDEO_FPS)

    for i, x in enumerate(states):
        # ── set drone pose ────────────────────────────────────────────
        pos  = x[0:3].copy()
        quat = x[3:7].copy();  quat /= np.linalg.norm(quat)
        data.qpos[0:3] = pos
        data.qpos[3:7] = quat
        data.qvel[:]   = 0.0
        mujoco.mj_forward(model, data)

        # ── update position trail ─────────────────────────────────────
        pos_trail.append(pos.copy())
        if len(pos_trail) > TRAIL_LEN:
            pos_trail.pop(0)

        # ── render base scene ─────────────────────────────────────────
        renderer.update_scene(data, camera=cam)

        # ── enable floor reflections  (reference technique) ───────────
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1

        # ── draw reference ghost trail (if provided) ──────────────────
        if ref_positions is not None:
            ghost = ref_positions[max(0, i - TRAIL_LEN): i + 1]
            add_trail_to_scene(renderer.scene, ghost, REF_RGBA, REF_WIDTH)

        # ── draw drone's actual trail  (reference technique) ──────────
        add_trail_to_scene(renderer.scene, pos_trail, TRAIL_RGBA, TRAIL_WIDTH)

        # ── draw current-position sphere  (reference technique) ───────
        add_sphere_to_scene(renderer.scene, pos, SPHERE_RGBA, SPHERE_SIZE)

        # ── render pixels ─────────────────────────────────────────────
        frame = renderer.render()                  # H×W×3 uint8

        # ── PIL text overlay ──────────────────────────────────────────
        frame = add_overlay(frame, title, subtitle, i, n, VIDEO_FPS,
                            legend=legend)

        # ── pipe raw RGB to ffmpeg ────────────────────────────────────
        ff.stdin.write(frame.tobytes())

        if i % 60 == 0:
            print(f"  [{i:4d}/{n}]  pos=[{pos[0]:+.2f},{pos[1]:+.2f},{pos[2]:+.2f}]",
                  end="\r")

    print()
    ff.stdin.close()
    ff.wait()
    renderer.close()

    size_kb = out_path.stat().st_size // 1024
    print(f"  saved  → {out_path.name}  "
          f"({n} frames, {n/VIDEO_FPS:.1f}s, {size_kb} KB)")


# ─────────────────────────────────────────────────────────────────────────────
# TinyMPC  —  Hover simulation
# ─────────────────────────────────────────────────────────────────────────────
def run_hover_tinympc(nsim: int = 360) -> list[np.ndarray]:
    print("\n[Hover] Running TinyMPC simulation …")
    quad = QuadrotorDynamics()

    qg = np.array([1.0, 0., 0., 0.])
    xg = np.hstack([np.zeros(3), qg, np.zeros(6)])
    ug = quad.hover_thrust
    A, B = quad.get_linearized_dynamics(xg, ug)

    x0       = np.copy(xg)
    x0[0:3] += np.array([0.25, 0.25, -0.25])
    x0[3:7]  = quad.rptoq(np.array([1.0, 0.0, 0.0]))

    Q = np.diag(1. / np.array([0.1,0.1,0.1, 0.5,0.5,0.05, 0.5,0.5,0.5, 0.7,0.7,0.2])**2)
    R = np.diag(1. / np.array([0.5,0.5,0.5,0.5])**2)

    mpc = TinyMPC(A=A, B=B, Q=Q, R=R, Nsteps=10, rho=85.0, mode='hover')
    mpc.set_bounds([1.0-ug[0]]*quad.nu, [-ug[0]]*quad.nu,
                   [1000.]*quad.nx, [-1000.]*quad.nx)

    euler  = spRot.from_quat(qg[[1,2,3,0]]).as_euler('zxy')
    x_nom  = np.tile(np.zeros(12), (10, 1)).T
    u_nom  = np.tile(ug, (9, 1)).T

    x_all, *_ = hover_simulate(x0=x0, x_nom=x_nom, u_nom=u_nom,
                               mpc=mpc, quad=quad, NSIM=nsim, use_wind=False)

    states = [np.array([*x[:2], x[2] + HOVER_Z, *x[3:]]) for x in x_all]
    print(f"[Hover] {len(states)} states  |  final pos = {states[-1][:3].round(3)}")
    return states


# ─────────────────────────────────────────────────────────────────────────────
# TinyMPC  —  Figure-8 simulation
# ─────────────────────────────────────────────────────────────────────────────
def run_figure8_tinympc(nsim: int = 600) -> tuple[list[np.ndarray], list[np.ndarray]]:
    print("\n[Figure-8] Running TinyMPC simulation …")
    quad = QuadrotorDynamics()

    qg = np.array([1.0, 0., 0., 0.])
    xg = np.hstack([np.zeros(3), qg, np.zeros(6)])
    ug = quad.hover_thrust
    A, B = quad.get_linearized_dynamics(xg, ug)

    amplitude  = 0.5
    w          = 2*np.pi / 3.7
    trajectory = Figure8Reference(A=amplitude, w=w, segment_type='full')

    x_ref_0   = trajectory.generate_reference(0.0)
    x0         = np.copy(xg)
    x0[0:3]    = x_ref_0[0:3]
    x0[3:7]    = qg
    x0[7:10]   = x_ref_0[6:9]
    x0[10:13]  = np.zeros(3)

    Q = np.diag(1. / np.array([0.01,0.01,0.01, 0.5,0.5,0.05, 0.5,0.5,0.5, 0.7,0.7,0.5])**2)
    R = np.diag(1. / np.array([0.1,0.1,0.1,0.1])**2)

    mpc = TinyMPC(A=A, B=B, Q=Q, R=R, Nsteps=15, rho=5.0, mode='traj')
    mpc.set_bounds(np.full(quad.nu, 0.3), np.full(quad.nu, -0.3),
                   [2.]*3+[1.]*3+[2.]*3+[2.]*3,
                   [-2.]*3+[-1.]*3+[-2.]*3+[-2.]*3)

    x_nom = np.zeros((quad.nx, mpc.N))
    u_nom = np.tile(ug.reshape(-1, 1), (1, mpc.N - 1))
    for i in range(mpc.N):
        x_nom[:, i] = trajectory.generate_reference(i * quad.dt)

    x_all, *_ = traj_simulate(x0=x0, x_nom=x_nom, u_nom=u_nom,
                               mpc=mpc, quad=quad, trajectory=trajectory,
                               dt_sim=0.01, dt_mpc=0.02,
                               NSIM=nsim, use_wind=False)

    # Lift to FIGURE8_Z; reference ghost positions
    states    = [np.array([*x[:2], x[2] + FIGURE8_Z, *x[3:]]) for x in x_all]
    ref_pts   = []
    for k in range(len(x_all)):
        t   = k * quad.dt
        ref = trajectory.generate_reference(t)
        ref_pts.append(np.array([ref[0], ref[1], ref[2] + FIGURE8_Z]))

    zs = [s[2] for s in states]
    print(f"[Figure-8] {len(states)} states  |  "
          f"z ∈ [{min(zs):.2f}, {max(zs):.2f}] m")
    return states, ref_pts


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # ═══════════════════════════════════════════════════════════════════════
    #  HOVER DEMO
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "═"*64)
    print("  HOVER DEMO  —  TinyMPC × MuJoCo Crazyflie 2")
    print("═"*64)

    hover_states = run_hover_tinympc(nsim=360)

    hover_xml    = write_scene("hover_scene", [0, 0, HOVER_Z], extent=0.9)
    model_h, data_h = load_model(hover_xml)

    # Free camera:  angled view looking at the hover point
    cam_hover = make_camera(azimuth=135, elevation=-30,
                            distance=1.0, lookat=[0, 0, HOVER_Z])

    print("[Hover] Rendering …")
    render_and_encode(
        model_h, data_h, hover_states,
        out_path  = OUTPUT_DIR / "hover_demo.mp4",
        cam       = cam_hover,
        title     = "Crazyflie 2  ·  Hover  (TinyMPC)",
        subtitle  = f"Target (0, 0, {HOVER_Z} m)   start offset (+0.25, +0.25, −0.25) m",
        legend    = [
            ((255, 130,  30), "Drone trajectory"),
            ((255, 220,  30), "Current position"),
        ],
    )

    # ═══════════════════════════════════════════════════════════════════════
    #  FIGURE-8 DEMO
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "═"*64)
    print("  FIGURE-8 DEMO  —  TinyMPC × MuJoCo Crazyflie 2")
    print("═"*64)

    fig8_states, fig8_ref = run_figure8_tinympc(nsim=600)

    fig8_xml     = write_scene("figure8_scene", [0, 0, FIGURE8_Z], extent=1.3)
    model_f, data_f = load_model(fig8_xml)

    # Free camera:  side view (azimuth=90) sees the x-z figure-8 plane perfectly
    cam_fig8 = make_camera(azimuth=90, elevation=-18,
                           distance=2.0, lookat=[0, 0, FIGURE8_Z])

    print("[Figure-8] Rendering …")
    render_and_encode(
        model_f, data_f, fig8_states,
        out_path      = OUTPUT_DIR / "figure8_demo.mp4",
        cam           = cam_fig8,
        title         = "Crazyflie 2  ·  Figure-8  (TinyMPC)",
        subtitle       = f"Amplitude 0.5 m   period 3.7 s   height {FIGURE8_Z} m",
        ref_positions  = fig8_ref,
        legend        = [
            ((255, 130,  30), "Actual trajectory  (TinyMPC)"),
            ((255, 220,  30), "Current position"),
            (( 50, 180, 255), "Reference path  (ideal figure-8)"),
        ],
    )

    print("\n" + "═"*64)
    print("  All done!")
    print("═"*64)
    print(f"  {OUTPUT_DIR / 'hover_demo.mp4'}")
    print(f"  {OUTPUT_DIR / 'figure8_demo.mp4'}")
