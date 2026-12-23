"""A Franka Panda (MuJoCo Menagerie) uses two of these objects. Scripted poses, inverse kinematics, ordinary contacts: once the clock runs, nothing is attached or
moved by hand.

    pip install mujoco mink daqp imageio imageio-ffmpeg
    git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
    MUJOCO_GL=egl python examples/franka_demo.py cells        # puts two loose 4680 cells into the tray
    MUJOCO_GL=egl python examples/franka_demo.py plug         # plugs the grounded plug into the wall outlet

Each run writes an mp4 and prints the measured result. Gravity is compensated on the arm, and the gripper closes with up to about 60 N (the real one holds 70 N)."""
import argparse, math, os
import numpy as np, mujoco as mj, mink, imageio
A = argparse.ArgumentParser(); A.add_argument("what", choices=("cells", "plug")); A.add_argument("--objects", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "objects"), help="folder that holds the object folders")
A.add_argument("--menagerie", default="mujoco_menagerie", help="a clone of github.com/google-deepmind/mujoco_menagerie"); A.add_argument("--out", default="."); A = A.parse_args()
OBJ, OUT, WHAT = A.objects, A.out, A.what; PANDA = os.path.join(A.menagerie, "franka_emika_panda", "panda.xml"); os.makedirs(OUT, exist_ok=True)
R = math.radians


def quat(M): q = np.zeros(4); mj.mju_mat2Quat(q, np.array(M, float).reshape(-1)); return q
def rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def down(yaw=0.0): return rz(yaw)@np.diag([1.0, -1.0, -1.0])                                        # hand pointing down
def forward(pitch): c, s = math.cos(pitch), math.sin(pitch); return np.array([[-s, 0, c], [0, 1, 0], [-c, 0, -s]])   # hand pointing to +X, tilted down


def panda(base=(0, 0, 0)):
    sp = mj.MjSpec.from_file(PANDA); sp.body("link0").pos = base; sp.body("hand").add_site(name="tcp", pos=[0, 0, 0.1034], size=[0.002]*3, rgba=[0, 0, 0, 0])
    for b in sp.bodies:
        if b.name and b.name != "world": b.gravcomp = 1
    g = sp.actuator("actuator8"); g.gainprm[0] = 5000*0.04/255; g.biasprm[1] = -5000; g.biasprm[2] = -150      # firm grip; the real hand holds up to 70 N
    return sp


def stage(sp, floor=(0.80, 0.80, 0.79)):
    sp.option.timestep = 0.001; sp.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST; sp.option.cone = mj.mjtCone.mjCONE_ELLIPTIC; sp.option.impratio = 10
    sp.add_texture(name="sky", type=mj.mjtTexture.mjTEXTURE_SKYBOX, builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.93, 0.94, 0.95], rgb2=[0.72, 0.74, 0.77], width=512, height=3072)
    sp.add_material(name="table", rgba=[*floor, 1], specular=0.1, shininess=0.1, reflectance=0.0); sp.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[3, 3, .1], material="table", friction=[0.8, .005, .0001], solref=[0.004, 1])
    for p, d, k in (([-0.6, -1.6, 2.4], [0.4, 0.75, -1], 0.50), ([1.8, 1.2, 2.0], [-0.7, -0.5, -1], 0.22)): sp.worldbody.add_light(pos=p, dir=d, type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=k > 0.5, diffuse=[k]*3, specular=[k*0.4]*3)
    v = sp.visual; v.global_.offwidth, v.global_.offheight = 1920, 1080; v.quality.shadowsize = 8192; v.quality.offsamples = 8; v.headlight.ambient = [0.36]*3; v.headlight.diffuse = [0.22]*3; v.headlight.specular = [0.05]*3; v.map.shadowscale = 0.5; v.map.znear = 0.005


def put(sp, name, prefix, pos, q=(1, 0, 0, 0)):
    c = mj.MjSpec.from_file(f"{OBJ}/{name}/{name}.xml"); return sp.worldbody.add_frame(pos=pos, quat=q).attach_body(c.worldbody.first_body(), prefix, "")


class Run:
    def __init__(s, sp, cam, q0, size=(1440, 810), fps=30, speed=1.0):
        s.m = sp.compile(); s.d = mj.MjData(s.m); s.j = [s.m.joint(f"joint{i}").qposadr[0] for i in range(1, 8)]; s.f = [s.m.joint(f"finger_joint{i}").qposadr[0] for i in (1, 2)]; s.act = [s.m.actuator(f"actuator{i}").id for i in range(1, 9)]
        ik = panda(tuple(s.m.body("link0").pos)); s.im = ik.compile(); s.c = mink.Configuration(s.im); s.task = mink.FrameTask("tcp", "site", position_cost=1.0, orientation_cost=0.6, lm_damping=1e-6); s.post = mink.PostureTask(s.im, cost=1e-3); q = np.zeros(s.im.nq); q[:7] = q0; s.c.update(q); s.post.set_target_from_configuration(s.c)
        s.d.qpos[s.j] = q0; s.d.ctrl[s.act[:7]] = q0; s.r = mj.Renderer(s.m, size[1], size[0]); s.cam = cam; s.every = max(1, int(round(speed/fps/s.m.opt.timestep))); s.n = 0; s.w = imageio.get_writer(f"{OUT}/{WHAT}.mp4", fps=fps, codec="libx264", quality=None, bitrate="8M", macro_block_size=2, ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    def pose(s): return s.c.get_transform_frame_to_world("tcp", "site")
    def solve(s, p, M, n=1):
        s.task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(quat(M)), np.array(p, float)))
        for _ in range(n): s.c.integrate_inplace(mink.solve_ik(s.c, [s.task, s.post], 0.01, "daqp", 1e-3), 0.01)
    def jump(s, p, M, grip):                                     # start pose, before the clock runs
        s.solve(p, M, 800); q = s.c.q[:7]; s.d.qpos[s.j] = q; s.d.ctrl[s.act[:7]] = q; s.d.qpos[s.f] = grip; s.d.ctrl[s.act[7]] = 255*grip/0.04; mj.mj_forward(s.m, s.d); s.p, s.M, s.g = np.array(p, float), np.array(M, float), grip
    def go(s, p=None, M=None, grip=None, t=1.0, watch=None):
        p1 = s.p if p is None else np.array(p, float); M1 = s.M if M is None else np.array(M, float); g1 = s.g if grip is None else grip; p0, M0, g0 = s.p, s.M, s.g; a, b = mink.SO3(quat(M0)), mink.SO3(quat(M1)); w = (a.inverse()@b).log() if hasattr(a.inverse()@b, "log") else (a.inverse().multiply(b)).log(); N = int(round(t/s.m.opt.timestep))
        for i in range(N):
            x = (i + 1)/N; e = x*x*x*(10 - 15*x + 6*x*x)
            if i % 5 == 0: q = a.multiply(mink.SO3.exp(w*e)); M_ = q.as_matrix(); s.solve(p0 + (p1 - p0)*e, M_, 2); s.d.ctrl[s.act[:7]] = s.c.q[:7]
            s.d.ctrl[s.act[7]] = 255*(g0 + (g1 - g0)*min(1, x*2.0))/0.04; mj.mj_step(s.m, s.d)
            if watch: watch()
            if s.n % s.every == 0: s.r.update_scene(s.d, s.cam(s.d.time) if callable(s.cam) else s.cam); s.w.append_data(s.r.render())
            s.n += 1
        s.p, s.M, s.g = p1, M1, g1
    def close(s): s.w.close(); assert np.isfinite(s.d.qpos).all(), "simulation blew up"


def camera(look, dist, az, el):
    c = mj.MjvCamera(); c.type = mj.mjtCamera.mjCAMERA_FREE; c.lookat[:] = look; c.distance, c.azimuth, c.elevation = dist, az, el; return c
HOME = np.array([0, -0.4, 0, -2.2, 0, 1.8, 0.785])

if WHAT == "cells":
    sp = panda(); stage(sp); P = 0.0525; T = np.array([0.54, 0.0]); yaw = math.pi/2; q = [math.cos(yaw/2), 0, 0, math.sin(yaw/2)]; put(sp, "cell_tray_20", "tray_", [*T, 0.0], q); slot = lambda i, j: T + (rz(yaw)[:2, :2]@np.array([(i - 2)*P, (j - 1.5)*P])); empty = [(3, 3), (1, 2)]
    for i in range(5):
        for j in range(4):
            if (i, j) not in empty: put(sp, "battery_cell_4680", f"c{i}{j}_", [*slot(i, j), 0.0083])
    loose = [np.array([0.40, 0.27]), np.array([0.50, 0.30])]
    for k, l in enumerate(loose): put(sp, "battery_cell_4680", f"l{k}_", [*l, 0.0003])
    r = Run(sp, (lambda t: camera([0.485, 0.095, 0.095], 0.84, 138 - 0.9*t, -22)), HOME, speed=1.6); up = 0.26; r.jump([0.42, 0.10, 0.34], down(math.pi/2), 0.04); r.go(t=0.4); g = 0.0232
    for k, (l, e) in enumerate(zip(loose, empty)):
        x = slot(*e); r.go([*l, 0.17], t=1.3, grip=0.036); r.go([*l, 0.062], t=1.0); r.go(grip=0.016, t=0.5); r.go([*l, up], t=0.9); r.go([*x, up], t=1.3); r.go([*x, 0.062 + 0.030], t=1.0); r.go([*x, 0.062 + 0.0085], t=1.1); r.go(grip=0.030, t=0.5); r.go([*x, up], t=0.9)
    r.go([0.42, 0.10, 0.34], t=1.0); z = [float(r.d.body(f"l{k}_cell").xpos[2])*1000 for k in range(2)]; off = [float(np.linalg.norm(r.d.body(f"l{k}_cell").xpos[:2] - slot(*e)))*1000 for k, e in enumerate(empty)]; r.close(); print("RESULT cells seated at", np.round(z, 2), "mm (8 is seated), off centre", np.round(off, 2), "mm", "OK" if max(abs(v - 8) for v in z) < 1.2 else "NOT SEATED")
elif WHAT == "plug":
    sp = panda(); stage(sp); X, Z = 0.72, 0.42; q = [math.cos(-math.pi/4), 0, 0, math.sin(-math.pi/4)]; put(sp, "outlet_duplex_5_15", "wall_", [X, 0, Z], q); sp.add_material(name="wall", rgba=[0.77, 0.79, 0.785, 1])
    for s_ in (-1, 1): sp.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[0.0065, 0.5, 0.5], pos=[X + 0.0065, s_*0.61, Z], material="wall"); sp.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[0.0065, 0.11, 0.2], pos=[X + 0.0065, 0, Z + s_*0.31], material="wall")
    zs = Z + 0.01905 + 0.0035; start = [X - 0.17, 0.0, zs]; b = put(sp, "plug_nema_5_15", "p_", start, q); M = forward(R(48)); tcp = lambda x: [x - 0.017, 0.0, zs - 0.004]
    r = Run(sp, (lambda t: camera([X - 0.075 + 0.020*min(1, t/4), 0, zs + 0.012], 0.46 - 0.08*min(1, t/4), 74, -7)), np.array([0, 0.2, 0, -2.2, 0, 2.6, 0.785]), speed=1.0); r.jump(tcp(start[0]), M, 0.0126); r.g = 0.0; r.d.ctrl[r.act[7]] = 0
    face = X - 0.006; pid = r.m.body("p_plug").id; r.go(t=0.35)
    r.go(tcp(face - 0.030), t=1.6); r.go(tcp(face - 0.017), t=0.9); r.go(tcp(face + 0.004), t=2.4);
    depth = (float(r.d.xpos[pid][0]) - (face - 0.0165))*1000; r.go(t=0.3); r.go(grip=0.030, t=0.7); r.go([X - 0.075, 0.0, zs + 0.055], t=0.9); r.go([X - 0.20, 0.0, zs + 0.13], t=1.2); r.go(t=0.8)
    end = (float(r.d.xpos[pid][0]) - (face - 0.0165))*1000; r.close(); print("RESULT plug", round(depth, 2), "mm of blade in before letting go,", round(end, 2), "mm after (16.5 is fully in)", "OK" if end > 15 else "NOT SEATED")
