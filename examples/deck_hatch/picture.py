import numpy as np, mujoco as mj, hatch, math
from PIL import Image
x = hatch.mjcf().replace("<worldbody>", '<statistic extent="1" center="0 0 0"/><visual><map znear="0.02"/><global offwidth="1200" offheight="1100"/><quality shadowsize="8192"/><headlight ambient="0.42 0.42 0.42" diffuse="0.35 0.35 0.35" specular="0.1 0.1 0.1"/></visual>\n  <worldbody><light pos="1.5 -1.6 2.6" dir="-0.5 0.5 -0.9" diffuse="0.6 0.6 0.6" castshadow="true"/><geom type="box" size="30 30 0.01" pos="0 0 -0.02" rgba="0.96 0.96 0.95 1" contype="0" conaffinity="0"/>', 1)
m = mj.MjModel.from_xml_string(x); I = []
for lid, w in ((0, 0), (math.radians(62), hatch.TURN)):
    d = mj.MjData(m); d.qpos[m.joint("hinge").qposadr[0]] = lid; d.qpos[m.joint("wheel").qposadr[0]] = w
    for n in ("front", "l", "r"): d.qpos[m.joint("dog_" + n).qposadr[0]] = hatch.STROKE*w/hatch.TURN
    mj.mj_forward(m, d); c = mj.MjvCamera(); c.lookat[:] = [0, 0.02, 0.26]; c.distance = 1.7; c.azimuth = 128; c.elevation = -27
    with mj.Renderer(m, 1100, 1200) as r: r.update_scene(d, c); I.append(r.render())
Image.fromarray(np.hstack(I)).resize((1600, 733), Image.LANCZOS).save("deck_hatch.png")
