"""python picture.py: ycb_hollow.png. Left the mug cut open, its shapes in colour; right how many of 1,000 places report a wrong touch, for the usual ways and for ours (compare.json)."""
import json, os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco as mj, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from shape import Body
from ycb_hollow import shapes, place, quat, TOL

g = lambda x: " ".join("%.6g" % q for q in x)
PAL = [(0.13, 0.42, 0.69), (0.96, 0.62, 0.18), (0.20, 0.62, 0.52), (0.80, 0.33, 0.30), (0.52, 0.44, 0.73), (0.38, 0.68, 0.86), (0.93, 0.79, 0.29)]


def scene(name, cut, shift):
    B = Body(name); S, path = shapes(B, TOL); r = np.random.default_rng(2); x = []
    for i, (k, s, p, R, w) in enumerate(S):
        a = np.degrees(np.arctan2(p[1], p[0])) % 360
        if cut and w != "handle" and w != "floor" and cut[0] < a < cut[1]: continue
        c = np.clip(np.array(PAL[int(r.integers(7))]) * r.uniform(0.9, 1.08), 0, 1); x.append(f'<geom type="{k}" size="{g(np.array(s) / 1000)}" pos="{g(p / 1000 + shift)}" quat="{g(quat(R))}" rgba="{g(c)} 1"/>')
    return "".join(x)


def render(xml, eye, target, w, h, fov=24):
    m = mj.MjModel.from_xml_string(f'<mujoco><visual><global offwidth="{w}" offheight="{h}" fovy="{fov}"/><quality shadowsize="8192" offsamples="8"/><headlight ambient="0.42 0.42 0.42" diffuse="0.36 0.36 0.36" specular="0.1 0.1 0.1"/></visual><asset><texture name="s" type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="64" height="64"/><material name="w" rgba="0.97 0.97 0.975 1"/></asset><worldbody><light pos="0.25 -0.35 0.7" dir="-0.35 0.45 -0.85" diffuse="0.5 0.5 0.5" castshadow="true"/><geom type="plane" size="2 2 0.1" pos="0 0 -0.0006" material="w"/>{xml}</worldbody></mujoco>'); d = mj.MjData(m); mj.mj_forward(m, d)
    c = mj.MjvCamera(); e, t = np.array(eye), np.array(target); v = t - e; c.lookat[:] = t; c.distance = np.linalg.norm(v); c.azimuth = np.degrees(np.arctan2(v[1], v[0])); c.elevation = np.degrees(np.arcsin(v[2] / c.distance))
    with mj.Renderer(m, h, w) as R: R.update_scene(d, c); return R.render()


eye, look = (0.055, -0.50, 0.30), (-0.071, 0.030, 0.028)
im = render(scene("mug", (232, 338), np.array([0.0, 0, 0])) + scene("bowl", (200, 340), np.array([-0.155, 0.075, 0])), eye, look, 1300, 1060, 22.5)
bare = render("", eye, look, 1300, 1060, 22.5).astype(float); q = np.clip(im / np.maximum(bare, 1), 0, 1); same = np.abs(im.astype(float) - bare).max(2) < 60; grey = (im.max(2).astype(int) - im.min(2)) < 9          # the floor becomes white, its shadows stay
im = np.where((grey & (same | (im.mean(2) > 95)))[..., None], (255 * (0.35 + 0.65 * q)).astype(np.uint8), im); im[(grey & same)] = 255
C = json.load(open("compare.json")); F = plt.figure(figsize=(16, 8.6), dpi=100); a = F.add_axes([0.0, 0.0, 0.565, 0.865]); a.imshow(im); a.axis("off"); F.text(0.022, 0.945, "The YCB mug and bowl as MuJoCo collides them", fontsize=21, weight="bold", color="#1c2329", va="center")
F.text(0.022, 0.897, "Cut open. Every color is one box, capsule or cylinder: 145 for the mug, 167 for the bowl.", fontsize=14, color="#4a545d", va="center")
b = F.add_axes([0.765, 0.115, 0.205, 0.69]); names = [w["way"] + (" on the " + w["made_from"] if w["made_from"] else "") for w in C["mug"]["ways"]]; y = np.arange(len(names))[::-1]
wrong = lambda w: (w["false_1mm_away"], w["missed_1mm_deep"])
for k, (o, col, col2) in enumerate((("mug", "#2f6fae", "#a9c8e6"), ("bowl", "#d98a24", "#f0cf9d"))):
    v = np.array([wrong(w) for w in C[o]["ways"]]); h = 0.36; p = y + (0.19 if k == 0 else -0.19); b.barh(p, v[:, 0], h, color=col, label=f"{o}: touch reported 1 mm away"); b.barh(p, v[:, 1], h, left=v[:, 0], color=col2, label=f"{o}: touch missed 1 mm deep")
    for q, (m, n) in zip(p, v): b.text(m + n + 12, q, str(m + n), va="center", fontsize=12.5, color="#1c2329", weight="bold" if m + n == 0 else "normal")
b.set_yticks(y); b.set_yticklabels([n.replace(" on the ", "\non the ").replace("ours", "these shapes") for n in names], fontsize=12.5); b.get_yticklabels()[-1].set_weight("bold"); b.set_xlim(0, 1000); b.set_xticks([0, 250, 500, 750]); b.tick_params(length=0, labelsize=12); b.spines[["top", "right", "left"]].set_visible(False); b.xaxis.grid(True, color="#e3e7ea"); b.set_axisbelow(True); F.legend(*b.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.588, 0.0), ncol=2, frameon=False, fontsize=11, columnspacing=1.4)
F.text(0.60, 0.945, "Wrong answers at 1,000 places", fontsize=21, weight="bold", color="#1c2329", va="center"); F.text(0.60, 0.884, "A 16 mm fingertip 1 mm from the surface, and 1 mm deep in it.\nMuJoCo 4.2, contact margin 0. Simulated, not measured on a real mug.", fontsize=12.5, color="#4a545d", va="center")
F.savefig("ycb_hollow.png", facecolor="white"); print("ycb_hollow.png")
