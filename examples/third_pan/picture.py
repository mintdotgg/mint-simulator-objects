"""third_pan.png: the pan with 320 diced pieces in it, and its collision shapes."""
import numpy as np, mujoco as mj, pan, re
from PIL import Image
s = mj.MjSpec(); s.option.timestep = 0.002; s.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST; s.stat.extent = 0.4; s.stat.center = [0, 0, 0]; s.visual.map.znear = 0.02; s.visual.global_.offwidth = 1100; s.visual.global_.offheight = 900; s.visual.quality.shadowsize = 8192; s.visual.headlight.ambient = [.42]*3; s.visual.headlight.diffuse = [.35]*3; s.visual.headlight.specular = [.2]*3
s.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[8, 8, .01], pos=[0, 0, -.01], rgba=[.95, .95, .94, 1]); s.worldbody.add_light(pos=[.5, -.6, 1], dir=[-.45, .5, -.9], diffuse=[.55]*3)
c = mj.MjSpec.from_file("third_pan.xml"); s.worldbody.add_frame(pos=[0, 0, .0008]).attach_body(c.worldbody.first_body(), "p_", ""); rng = np.random.default_rng(3); col = [[.93, .55, .16, 1], [.86, .70, .30, 1], [.55, .66, .25, 1]]
for i in range(320): u = rng.normal(size=4); b = s.worldbody.add_body(pos=[-0.099 + 0.022*(i % 10) + rng.uniform(-.0015, .0015), -0.033 + 0.022*((i//10) % 4) + rng.uniform(-.0015, .0015), 0.03 + 0.026*(i//40)], quat=u/np.linalg.norm(u)); b.add_freejoint(); b.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[.006]*3, mass=.002, friction=[.5, .005, .0001], rgba=col[rng.integers(3)])
m = s.compile(); d = mj.MjData(m); [mj.mj_step(m, d) for _ in range(1200)]; I = []
for only in (False, True):
    o = mj.MjvOption(); o.geomgroup[:] = 0; o.geomgroup[0] = 1; o.geomgroup[3 if only else 2] = 1; cam = mj.MjvCamera(); cam.lookat[:] = [0, 0, .04]; cam.distance = .62; cam.azimuth = 55; cam.elevation = -38
    if only: d.qpos[7+2::7] = -5; mj.mj_forward(m, d)
    with mj.Renderer(m, 900, 1100) as r: r.update_scene(d, cam, o); I.append(r.render())
Image.fromarray(np.hstack(I)).resize((1600, 655), Image.LANCZOS).save("third_pan.png")
