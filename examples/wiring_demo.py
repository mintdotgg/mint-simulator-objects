"""Three short scenes with the loose receptacle, the driver bit and the wire. Everything moves through contact: a screwdriver turns the terminal screw, pliers bend
the side tab, and a pusher bends the wire round a post. (In Isaac Sim the tab snaps off at 0.15 N m; plain MJCF cannot say that, so here it bends.)

    pip install mujoco pillow imageio imageio-ffmpeg
    MUJOCO_GL=egl python examples/wiring_demo.py
"""
import argparse, math, os
import numpy as np, mujoco as mj, imageio
from PIL import Image, ImageDraw, ImageFont
A = argparse.ArgumentParser(); A.add_argument("--objects", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "objects"), help="folder that holds the object folders"); A.add_argument("--out", default="."); A = A.parse_args(); OBJ, OUT = A.objects, A.out
os.makedirs(OUT, exist_ok=True); FONT = ImageFont.load_default(34); R = math.radians


def stage(sp, floor=(0.80, 0.80, 0.79)):
    sp.option.timestep = 0.001; sp.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST; sp.option.cone = mj.mjtCone.mjCONE_ELLIPTIC; sp.option.impratio = 10
    sp.add_texture(name="sky", type=mj.mjtTexture.mjTEXTURE_SKYBOX, builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.93, 0.94, 0.95], rgb2=[0.72, 0.74, 0.77], width=512, height=3072)
    sp.add_material(name="table", rgba=[*floor, 1], specular=0.1, shininess=0.1, reflectance=0.0); sp.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[3, 3, .1], material="table", friction=[0.8, .005, .0001], solref=[0.004, 1])
    for p, d, k in (([-0.6, -1.6, 2.4], [0.4, 0.75, -1], 0.50), ([1.8, 1.2, 2.0], [-0.7, -0.5, -1], 0.22)): sp.worldbody.add_light(pos=p, dir=d, type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=k > 0.5, diffuse=[k]*3, specular=[k*0.4]*3)
    v = sp.visual; v.global_.offwidth, v.global_.offheight = 1920, 1080; v.quality.shadowsize = 8192; v.quality.offsamples = 8; v.headlight.ambient = [0.36]*3; v.headlight.diffuse = [0.22]*3; v.headlight.specular = [0.05]*3; v.map.shadowscale = 0.5; v.map.znear = 0.005


def camera(look, dist, az, el):
    c = mj.MjvCamera(); c.type = mj.mjtCamera.mjCAMERA_FREE; c.lookat[:] = look; c.distance, c.azimuth, c.elevation = dist, az, el; return c


W = imageio.get_writer(f"{OUT}/wiring.mp4", fps=30, codec="libx264", quality=None, bitrate="8M", macro_block_size=2, ffmpeg_params=["-movflags", "+faststart"])
def load(n): return mj.MjSpec.from_file(f"{OBJ}/{n}/{n}.xml")
def scene(): sp = mj.MjSpec(); stage(sp, floor=(0.70, 0.71, 0.71)); sp.visual.headlight.ambient = [0.40]*3; sp.visual.headlight.diffuse = [0.30]*3; sp.visual.map.znear = 0.02; return sp
def fix(sp, body): j = [x for x in sp.body(body).joints]; sp.delete(j[0])                          # clamp a loose part in place
class Film:
    def __init__(s, sp, cam, label, dt=0.0005): sp.option.timestep = dt; s.m = sp.compile(); s.d = mj.MjData(s.m); mj.mj_forward(s.m, s.d); s.r = mj.Renderer(s.m, 810, 1440); s.cam, s.label, s.n, s.every = cam, label, 0, int(round(1/30/dt))
    def q(s, j): return float(s.d.qpos[s.m.joint(j).qposadr[0]])
    def dof(s, j): return s.m.joint(j).dofadr[0]
    def run(s, t, each=None, text=None):
        for _ in range(int(round(t/s.m.opt.timestep))):
            s.d.qfrc_applied[:] = 0
            if each: each()
            mj.mj_step(s.m, s.d)
            if s.n % s.every == 0:
                s.r.update_scene(s.d, s.cam(s.d.time)); im = Image.fromarray(s.r.render()); g = ImageDraw.Draw(im); t_ = s.label + (("   " + text()) if text else ""); g.rounded_rectangle((36, 726, 36 + g.textlength(t_, FONT) + 44, 782), 10, fill=(20, 21, 23)); g.text((58, 734), t_, font=FONT, fill=(240, 238, 232)); W.append_data(np.asarray(im))
            s.n += 1
def receptacle(sp, z=0.052): sp.worldbody.add_frame(pos=[0, 0, z]).attach_body(load("receptacle_5_15_loose").body("receptacle"), "", ""); fix(sp, "receptacle"); return z

# 1. screw driving
sp = scene(); z = receptacle(sp); a0 = R(35); c, k = math.cos(math.pi/4), math.sin(math.pi/4); q = np.zeros(4); mj.mju_mulQuat(q, np.array([math.cos(a0/2), math.sin(a0/2), 0, 0]), np.array([c, 0, k, 0])); at = [0.0186 + 0.0024 + 0.0200, 0.0130, z + 0.0132]
sp.worldbody.add_frame(pos=at, quat=q).attach_body(load("driver_bit_cross").body("bit"), "b_", ""); h = sp.worldbody.add_body(name="driver", pos=at, quat=q, gravcomp=1); h.add_joint(name="dx", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], damping=25); h.add_joint(name="dt", type=mj.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=0.0005)
for r_, z0, z1, col in ((0.0060, 0.028, 0.062, [0.62, 0.64, 0.66, 1]), (0.0115, 0.062, 0.150, [0.78, 0.17, 0.12, 1])): h.add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER, size=[r_, (z1 - z0)/2, 0], pos=[0, 0, (z0 + z1)/2], mass=0.15, contype=0, conaffinity=0, rgba=col)
for i in range(6): h.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[0.0012, 0.0012, 0.040], pos=[0.0112*math.cos(R(60*i)), 0.0112*math.sin(R(60*i)), 0.106], mass=0.001, contype=0, conaffinity=0, rgba=[0.12, 0.12, 0.13, 1])
e = sp.add_equality(type=mj.mjtEq.mjEQ_WELD, objtype=mj.mjtObj.mjOBJ_BODY, name1="driver", name2="b_bit", solref=np.array([0.004, 1.0]), solimp=np.array([0.95, 0.99, 0.001, 0.5, 2.0])); e.data = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1.0, 0], float)
f = Film(sp, lambda t: camera([0.024, 0.008, z + 0.008], 0.185, 120 + 3*t, -18), "Screw driving"); X, T = f.dof("dx"), f.dof("dt"); go = [0.0]
def drive(): f.d.qfrc_applied[X] = -8.0; f.d.qfrc_applied[T] = np.clip(0.05*(go[0] - f.d.qvel[T]), -0.45, 0.45)
say = lambda: f"{abs(f.q('screw_1_turn'))/(2*math.pi):.1f} turns, {abs(f.q('screw_1_travel'))*1000:.2f} mm out"
f.run(0.6, drive, say); go[0] = 9.0; f.run(4.2, drive, say); print("RESULT screw", say())
# 2. tab breaking: pliers with a 1.1 mm gap turn about the root of the tab
sp = scene(); z = receptacle(sp); p = sp.worldbody.add_body(name="pliers", pos=[0.0186, 0.0130, z], gravcomp=1); p.add_joint(name="pt", type=mj.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=0.02, armature=0.002)
for s_ in (-1, 1): p.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[0.0070, 0.0011, 0.0020], pos=[0.0085, s_*(0.00055 + 0.0011), 0], mass=0.02, rgba=[0.45, 0.47, 0.49, 1], friction=[0.5, .005, .0001], solref=[0.003, 1]); p.add_geom(type=mj.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0150, s_*0.0020, 0, 0.0420, s_*0.0040, 0], size=[0.0019, 0, 0], mass=0.02, contype=0, conaffinity=0, rgba=[0.45, 0.47, 0.49, 1]); p.add_geom(type=mj.mjtGeom.mjGEOM_CAPSULE, fromto=[0.0420, s_*0.0040, 0, 0.1100, s_*0.0100, -0.004], size=[0.0036, 0, 0], mass=0.02, contype=0, conaffinity=0, rgba=[0.14, 0.33, 0.60, 1])
f = Film(sp, lambda t: camera([0.022, 0.012, z + 0.001], 0.150, 128 + 3*t, -30), "Tab breaking"); P = f.dof("pt"); goal = [0.0]
def bend(): f.d.qfrc_applied[P] = np.clip(6.0*(goal[0] - f.q("pt")) - 0.12*f.d.qvel[P], -0.6, 0.6)
say = lambda: f"side tab bent to {abs(math.degrees(f.q('tab_hot_snap'))):.0f} degrees"
f.run(0.4, bend, say)
for g_, t_ in ((R(62), 1.1), (R(-50), 1.3), (R(58), 1.2)):
    a_ = goal[0]; N = int(t_/f.m.opt.timestep); it = iter(range(N))
    def step_(): goal[0] = a_ + (g_ - a_)*min(1, (next(it, N) + 1)/(0.85*N)); bend()
    f.run(t_, step_, say)
print("RESULT tab", say())
# 3. wire bending: clamped at one end, a pusher bends it round a post
sp = scene(); z = 0.020; sp.worldbody.add_frame(pos=[-0.090, 0, z]).attach_body(load("wire_12awg_300mm").body("w00"), "", ""); fix(sp, "w00"); g0 = [0.36, 0.38, 0.40, 1]
for s_ in (-1, 1): sp.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[0.022, 0.010, 0.016], pos=[-0.075, s_*0.0125, z - 0.002], rgba=g0, contype=0, conaffinity=0)
sp.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER, size=[0.0090, 0.017, 0], pos=[-0.018, 0.0090 + 0.0020, 0.017], rgba=[0.70, 0.72, 0.74, 1], friction=[0.3, .005, .0001], solref=[0.004, 1])
u = sp.worldbody.add_body(name="pusher", pos=[0.020, -0.012, 0.022], gravcomp=1); u.add_joint(name="ux", type=mj.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], damping=5); u.add_joint(name="uy", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], damping=5); u.add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER, size=[0.0055, 0.018, 0], mass=0.4, rgba=[0.78, 0.17, 0.12, 1], friction=[0.2, .005, .0001], solref=[0.004, 1])
f = Film(sp, lambda t: camera([0.010, 0.050, 0.010], 0.36, 106 - 4*t, -46), "Wire bending"); ux, uy = f.dof("ux"), f.dof("uy"); tgt = [0.0, 0.0]
def push(): f.d.qfrc_applied[ux] = np.clip(9000*(tgt[0] - f.q("ux")) - 110*f.d.qvel[ux], -90, 90); f.d.qfrc_applied[uy] = np.clip(9000*(tgt[1] - f.q("uy")) - 110*f.d.qvel[uy], -90, 90)
def ang(): v = f.d.body("w55").xpos - f.d.body("w45").xpos; return math.degrees(math.atan2(v[1], v[0]))
say = lambda: f"bent to {abs(ang()):.0f} degrees"
f.run(0.4, push, say); rad = 0.040; ce = np.array([-0.018, 0.011]); p0 = np.array([0.020, -0.012]); st = math.atan2(*(p0 - ce)[::-1])
N = int(3.0/f.m.opt.timestep); it2 = iter(range(N))
def sweep():
    x = min(1, (next(it2, N) + 1)/N); th = st + (R(74) - st)*(3*x*x - 2*x*x*x); rr = np.linalg.norm(p0 - ce)*(1 - x) + 0.030*x if x < 1 else 0.030; pt = ce + rr*np.array([math.cos(th), math.sin(th)]); tgt[0], tgt[1] = pt - p0; push()
f.run(3.0, sweep, say); b0 = ang(); e0 = list(tgt); N3 = int(0.7/f.m.opt.timestep); it3 = iter(range(N3))
def back(): x = min(1, (next(it3, N3) + 1)/N3); tgt[0], tgt[1] = e0[0] + 0.055*x, e0[1] - 0.030*x; push()
f.run(0.7, back, say); f.run(1.2, push, say); print("RESULT wire", round(b0, 1), "deg under the pusher,", round(ang(), 1), "deg after it left"); W.close()
