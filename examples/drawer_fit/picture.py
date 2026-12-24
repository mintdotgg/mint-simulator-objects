"""python picture.py: drawer_fit.png, the drawer beside one pull that the fit has not seen."""
import json, numpy as np, mujoco as mj, drawer
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
s = json.load(open("sample.json")); T = json.load(open("tests.json"))["summary"]
x = drawer.mjcf(drawer.P0).replace("<worldbody>", '<statistic extent="1" center="0 0 0"/><visual><map znear="0.02"/><global offwidth="1500" offheight="1500"/><quality shadowsize="8192"/><headlight ambient="0.45 0.45 0.45" diffuse="0.35 0.35 0.35" specular="0 0 0"/></visual>\n  <worldbody><light pos="1.2 -1.0 1.8" dir="-0.6 0.5 -0.9" diffuse="0.55 0.55 0.55" castshadow="true"/><geom name="bench" type="box" size="30 30 0.01" pos="0 0 -0.03" rgba="0.97 0.97 0.96 1" contype="0" conaffinity="0"/>')
m = mj.MjModel.from_xml_string(x); d = mj.MjData(m); d.qpos[0] = 0.27; mj.mj_forward(m, d); c = mj.MjvCamera(); c.lookat[:] = [-0.08, 0, 0.08]; c.distance = 1.25; c.azimuth = 215; c.elevation = -32
o = mj.MjvOption(); o.sitegroup[:] = 0
with mj.Renderer(m, 1500, 1500) as r: r.update_scene(d, c, o); im = r.render()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12}); f, a = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(width_ratios=[0.8, 1.2]), facecolor="white")
a[0].imshow(im); a[0].axis("off"); b = a[1]; t = np.array(s["t"]); 
b.plot(t, s["f_before"], color="#b9bec4", lw=2, label=f"Our drawer before fitting ({s['before_rms']:.1f} N off)"); b.plot(t, s["f"], color="#111417", lw=5, alpha=.28, label="The hidden drawer, a pull not used for the fit"); b.plot(t, s["f_fit"], color="#1f6fd1", lw=2, label=f"Our drawer after fitting ({s['unseen_rms']:.1f} N off)")
b.set_xlabel("Seconds"); b.set_ylabel("Pull at the handle, N"); b.spines[["top", "right"]].set_visible(False); b.grid(axis="y", color="#e9ebee"); b.set_axisbelow(True); lo, hi = b.get_ylim(); b.set_ylim(lo, hi + (hi - lo)*.32); b.legend(frameon=False, loc="upper right")
b.set_title("Force on a pull the fit had not seen", loc="left", fontsize=14, fontweight="bold")
f.text(0.995, 0.012, "Test drawers are simulated with hidden values and sensor noise. No real drawer was measured.", ha="right", fontsize=9, color="#5b626a"); f.tight_layout(rect=(0, .03, 1, 1)); f.savefig("drawer_fit.png", dpi=120)
