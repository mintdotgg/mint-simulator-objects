"""A Franka Panda (MuJoCo Menagerie) loads a camshaft: out of a tray of eight, into the fixture on the conveyor. Scripted poses, inverse kinematics, ordinary contacts: once the clock runs, nothing
is attached or moved by hand.

    pip install mujoco mink daqp imageio imageio-ffmpeg
    git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
    MUJOCO_GL=egl python load_demo.py load

It writes an mp4 and prints where the shaft ended. Gravity is compensated on the arm, and the gripper closes with about 45 N (the real one holds 70 N)."""
import argparse, math, os
import numpy as np, mujoco as mj, mink, imageio
A = argparse.ArgumentParser(); A.add_argument("what", choices=("load",)); A.add_argument("--objects", default=os.path.dirname(os.path.abspath(__file__)), help="folder that holds the three object folders")
A.add_argument("--menagerie", default="mujoco_menagerie", help="a clone of github.com/google-deepmind/mujoco_menagerie"); A.add_argument("--out", default="."); A.add_argument("--off", type=float, default=0.0); A.add_argument("--size", default="1440x810"); A = A.parse_args()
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
        s.d.qpos[s.j] = q0; s.d.ctrl[s.act[:7]] = q0; s.r = mj.Renderer(s.m, size[1], size[0]); s.cam = cam; s.every = max(1, int(round(speed/fps/s.m.opt.timestep))); s.n = 0; s.w = imageio.get_writer(f"{OUT}/{WHAT}.mp4", fps=fps, codec="libx264", quality=None, bitrate="8M", macro_block_size=2, ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"]); pass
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

from sizes import AX_F, AX_T, CYL, MID, PITCH
sp = panda(); stage(sp, (0.74, 0.75, 0.75)); T = np.array([0.50, 0.29]); F = np.array([0.50, -0.27]); COM = [float(x) for x in __import__("json").load(open(f"{OBJ}/camshaft_i4/asset.json"))["links"][0]["com"]][0]; pick = 2
CONV = 0.060                                                    # height of the belt
for n, c, rough in (("belt", [0.16, 0.17, 0.18, 1], 0.02), ("rail", [0.80, 0.81, 0.82, 1], 0.4)): sp.add_material(name=n, rgba=c, specular=rough, shininess=rough)
sp.worldbody.add_geom(name="belt", type=mj.mjtGeom.mjGEOM_BOX, size=[0.85, 0.105, CONV/2], pos=[F[0], F[1], CONV/2], material="belt", friction=[0.7, 0.005, 0.0001], solref=[0.004, 1])
for k in (-1, 1): sp.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[0.85, 0.010, CONV/2 + 0.006], pos=[F[0], F[1] + k*0.117, CONV/2 + 0.006], material="rail", solref=[0.004, 1])
put(sp, "camshaft_tray_8", "tray_", [*T, 0]); put(sp, "camshaft_fixture", "fix_", [*F, CONV]); ys = [T[1] + (i - 3.5)*PITCH for i in range(8)]
for i, y in enumerate(ys): put(sp, "camshaft_i4", f"s{i}_", [T[0] - MID, y, AX_T + 0.0004])
W, H = (int(v) for v in A.size.split("x")); gx = T[0] - MID + COM; fx = F[0] - MID + COM + A.off/1000; M = down(0.0); Y = ys[pick]
r = Run(sp, (lambda t: (lambda k: camera([0.50, 0.17 - 0.33*k, 0.09 + 0.05*k], 0.98 - 0.12*k, 146 - 14*k, -30 + 6*k))((lambda x: x*x*(3 - 2*x))(min(1, max(0, (t - 3.9)/2.2))))), HOME, size=(W, H), speed=1.35)
r.jump([gx, 0.02, 0.36], M, 0.030); r.go(t=0.3); r.go([gx, Y, 0.17], t=1.2); r.go([gx, Y, AX_T + 0.001], t=1.0); r.go(grip=0.002, t=0.5); r.go([gx, Y, 0.25], t=1.2); r.go([fx, F[1], 0.25], t=1.5); r.go(t=0.35)
part = r.d.body(f"s{pick}_camshaft"); c = np.array([F[0] - MID + A.off/1000, F[1], 0.249]) - part.xpos    # 1.9 kg make the arm sag: it looks once where the shaft really hangs, and corrects that
print("correction after one look", [round(float(v)*1000, 2) for v in c], "mm")
r.go(np.array([fx, F[1], CONV + AX_F + 0.028]) + c, t=0.9); r.go(np.array([fx, F[1], CONV + AX_F + 0.0005]) + c, t=1.4); print("before letting go, along", round(float(part.xpos[0] - (F[0] - MID))*1000, 2), "mm"); r.go(grip=0.030, t=0.5); r.go([fx, F[1], 0.29], t=0.8); r.go([gx, -0.05, 0.36], t=0.9); r.go(t=0.5)
b = r.d.body(f"s{pick}_camshaft"); e = [b.xpos + b.xmat.reshape(3, 3)@np.array([x, 0, 0]) for x in (CYL[0], CYL[3])]; hz = [abs(v[2] - CONV - AX_F)*1000 for v in e]; rest = max(abs(float(r.d.body(f"s{i}_camshaft").xpos[2]) - AX_T)*1000 for i in range(8) if i != pick)
r.close(); print("RESULT height error at the two cradles", [round(float(v), 2) for v in hz], "mm; along", round(float(b.xpos[0] - (F[0] - MID))*1000, 2), "mm;", "SEATED" if max(hz) < 0.3 else "NOT SEATED", "| the other seven moved", round(rest, 2), "mm in height")
