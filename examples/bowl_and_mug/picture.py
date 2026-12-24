"""python picture.py: bowl_and_mug.jpg, what you see on the left and what the simulator touches on the right."""
import math, numpy as np, mujoco as mj, warnings
from PIL import Image, ImageDraw, ImageFont
warnings.filterwarnings("ignore"); W, H = 960, 810


def view(solid):
    s = mj.MjSpec(); s.add_texture(name="sky", type=mj.mjtTexture.mjTEXTURE_SKYBOX, builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.95, .955, .96], rgb2=[.80, .82, .84], width=512, height=3072); s.add_material(name="table", rgba=[.80, .80, .79, 1], specular=.1, shininess=.1)
    s.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[3, 3, .1], material="table"); s.visual.global_.offwidth, s.visual.global_.offheight = W, H; s.visual.quality.shadowsize = 8192; s.visual.quality.offsamples = 8; s.visual.headlight.ambient = [.36]*3; s.visual.headlight.diffuse = [.22]*3; s.visual.headlight.specular = [.05]*3
    for p, d, k in (([-.6, -1.2, 1.6], [.4, .75, -1], .55), ([1.0, .6, 1.2], [-.7, -.5, -1], .22)): s.worldbody.add_light(pos=p, dir=d, type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=k > .5, diffuse=[k]*3, specular=[.12]*3)
    for n, pos, yaw in (("bowl", [-.060, 0, 0], 0), ("mug", [.092, -.012, 0], -35)): s.worldbody.add_frame(pos=pos, quat=[math.cos(math.radians(yaw)/2), 0, 0, math.sin(math.radians(yaw)/2)]).attach_body(mj.MjSpec.from_file(f"{n}/{n}.xml").worldbody.first_body(), n + "_", "")
    m = s.compile(); d = mj.MjData(m); rng = np.random.default_rng(4); pal = np.array([[.16, .47, .84], [.25, .58, .92], [.40, .69, .96], [.12, .38, .72]])
    for g in range(m.ngeom):
        if m.geom_group[g] == 3: m.geom_rgba[g] = [*pal[rng.integers(4)], 1]
    mj.mj_forward(m, d); o = mj.MjvOption(); o.geomgroup[:] = [1, 1, 0 if solid else 1, 1 if solid else 0, 0, 0]; c = mj.MjvCamera(); c.type = mj.mjtCamera.mjCAMERA_FREE; c.lookat[:] = [.012, 0, .036]; c.distance, c.azimuth, c.elevation = .46, 100, -34
    r = mj.Renderer(m, H, W); r.update_scene(d, c, scene_option=o); return Image.fromarray(r.render())


im = Image.new("RGB", (2*W, H)); im.paste(view(False), (0, 0)); im.paste(view(True), (W, 0)); d = ImageDraw.Draw(im)
f = next((ImageFont.truetype(x, 34) for x in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",) if __import__("os").path.exists(x)), ImageFont.load_default(34))
for x, t in ((36, "What you see"), (W + 36, "What the simulator touches: 218 and 43 shapes")): d.text((x, H - 66), t, font=f, fill="#1b1c1f")
im.save("bowl_and_mug.jpg", quality=90); print(im.size)
