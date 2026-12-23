// Runs the MJCF files of this repository in MuJoCo's own WebAssembly build. Nothing is animated by hand: every motion comes from mj_step.
// MuJoCo is Z up, three.js is Y up: (x, y, z) in MuJoCo is (x, z, -y) here.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { ConvexGeometry } from "three/addons/geometries/ConvexGeometry.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const MUJOCO = "https://cdn.jsdelivr.net/npm/@mujoco/mujoco@4.2.0/mujoco.js";
// pull: the strongest force of the pointer in newtons. from: where the camera stands (right, up, front) if not at the front. blocks: loose cubes to put inside. floor: false for things on a wall or a worktop.
const OBJECTS = {
  door_lever_36x80: { label: "Entry door", say: "Pull the door: its bolt holds it. Then press the lever down and pull the door open.", pull: 60, from: [-0.55, 0.36, -1] },
  tool_cabinet_5drawer: { label: "Tool cabinet", say: "Open a drawer and drop a block in. Pull the side handle and the cabinet rolls.", pull: 90, blocks: 0.05 },
  microwave_countertop: { label: "Microwave", say: "Open the door, put a block on the plate and turn it.", pull: 40, blocks: 0.03 },
  exit_door_push_bar: { label: "Exit door", say: "Hold still on the bar to push it. The bolt lets go and the door swings away.", pull: 140 },
  control_panel_estop: { label: "Control panel", say: "Hold still on the red button. The door opens only after you turn its latch.", pull: 30, floor: false },
  refrigerator_top_freezer: { label: "Refrigerator", say: "Open a door and put a block on a shelf. The crisper drawer comes out only while the door is open.", pull: 60, blocks: 0.05 },
  toaster_2slice: { label: "Toaster", say: "Drag the lever down: it takes the bread along. Let go and it springs back.", pull: 30, bread: true },
  dishwasher_24in: { label: "Dishwasher", say: "Pull the door down first. The racks come out only then.", pull: 80, blocks: 0.05 },
  oven_range_30in: { label: "Oven", say: "Pull the oven door down, then slide the rack out. Turn a knob.", pull: 80, blocks: 0.05 },
  washer_front_load: { label: "Washing machine", say: "Open the door, throw a block in and spin the drum.", pull: 60, blocks: 0.05 },
  toolbox_19in: { label: "Toolbox", say: "The lid stays shut until both latches are up.", pull: 60, blocks: 0.03 },
  breaker_panel: { label: "Breaker panel", say: "Flip a breaker. The main one is stiffer.", pull: 40, floor: false },
  valve_station: { label: "Pipe valves", say: "The blue lever is a quarter turn. Four turns of the red wheel lift the stem.", pull: 60, floor: false },
  bench_vise: { label: "Bench vise", say: "Turn the handle: one turn moves the jaw 6 mm.", pull: 60, floor: false },
  kitchen_base_cabinet: { label: "Kitchen cabinet", say: "Pull the drawer out with a block inside.", pull: 60, blocks: 0.05 },
  kitchen_tap: { label: "Kitchen tap", say: "Tilt the lever, swing the spout. Both stay where you leave them.", pull: 20, floor: false },
  window_double_hung_36x60: { label: "Double-hung window", say: "Locked, the sash does not lift. Turn the lock, then push it up.", pull: 90, floor: false },
  sliding_window: { label: "Sliding window", say: "Turn the latch a quarter turn, then slide the sash.", pull: 90, floor: false },
  office_chair: { label: "Office chair", say: "Turn the seat, lean the backrest, or pull it by its foot: every caster swivels and rolls.", pull: 90 },
  parts_rack_9bin: { label: "Parts rack", say: "Pull a bin out. The other eight stay in.", pull: 50, blocks: 0.03 },
  tote_attached_lid: { label: "Tote", say: "Fold the lids back and put the blocks in.", pull: 40, blocks: 0.05 },
  parcel_box_12x9x6: { label: "Shipping box", say: "Fold the flaps shut, the short ones first.", pull: 8, blocks: 0.03 },
  pedal_bin_30l: { label: "Pedal bin", say: "Hold still on the pedal and the lid opens.", pull: 60, blocks: 0.03 },
  wheelie_bin_120l: { label: "Wheeled bin", say: "Open the lid. Pull the handle and the bin tips on its wheels.", pull: 90, blocks: 0.05 },
  electric_kettle: { label: "Kettle", say: "Pick it up by the handle, or open the lid.", pull: 25 },
  laptop_14in: { label: "Laptop", say: "Lift the front edge. The screen stays at any angle.", pull: 12 },
};

const $ = id => document.getElementById(id), said = text => { $("said").textContent = text; };
const toScene = (v, out = new THREE.Vector3()) => out.set(v[0], v[2], -v[1]);
const toSim = (v, out = new THREE.Vector3()) => out.set(v.x, -v.z, v.y);

let renderer;
try { renderer = new THREE.WebGLRenderer({ canvas: $("view"), antialias: true }); } catch { said("This browser can’t show 3D here. The files on GitHub are complete."); throw new Error("no WebGL"); }
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.NeutralToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(32, 1, 0.01, 100), controls = new OrbitControls(camera, renderer.domElement);
scene.background = new THREE.Color("#d9dadb");
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.03).texture;
scene.environmentIntensity = 0.75;
controls.enableDamping = true;
const key = new THREE.DirectionalLight("#ffffff", 2.4), ground = new THREE.Mesh(new THREE.CircleGeometry(1, 96), new THREE.MeshStandardMaterial({ color: "#cfd0d1", roughness: 0.9 }));
key.castShadow = true; key.shadow.mapSize.set(2048, 2048); key.shadow.radius = 6;
ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true;
scene.add(key, key.target, ground);

let mujoco, world, turn = 0;
const loader = new GLTFLoader();

/** The object's own MJCF without its pictures, which three.js draws, plus a floor and a few loose things. */
function physics(xml, extras, floor) {
  const doc = new DOMParser().parseFromString(xml, "text/xml"), body = doc.querySelector("worldbody");
  doc.querySelectorAll("geom[class=visual], material, texture, mesh[file]").forEach(node => node.remove());
  const add = (parent, tag, attributes) => { const node = doc.createElement(tag); for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value); parent.append(node); return node; };
  if (floor) add(body, "geom", { name: "demo_floor", type: "plane", size: "20 20 0.1", friction: "0.8 0.005 0.0001", solref: "0.004 1" });
  for (const item of extras) {
    const loose = add(body, "body", { name: item.name, pos: item.at.join(" ") });
    add(loose, "freejoint", {});
    add(loose, "geom", { type: "box", size: item.half.join(" "), mass: item.mass, friction: "0.6 0.005 0.0001", condim: 4, solref: "0.004 1" });
  }
  return new XMLSerializer().serializeToString(doc);
}

async function open(name) {
  const mine = ++turn, spec = OBJECTS[name], folder = `objects/${name}/${name}`;
  for (const button of $("list").children) button.setAttribute("aria-pressed", String(button.dataset.name === name));
  said("Loading"); letGo();
  const text = async url => { const answer = await fetch(url); if (!answer.ok) throw new Error(`${url}: ${answer.status}`); return answer.text(); };
  const [xml, gltf, asset] = await Promise.all([text(`${folder}.xml`), loader.loadAsync(`${folder}.glb`), text(`objects/${name}/asset.json`).then(JSON.parse)]);
  if (mine !== turn) return;
  const box = new THREE.Box3().setFromObject(gltf.scene), extras = [];
  if (spec.blocks) for (let i = 0; i < 3; i++) { const h = spec.blocks; extras.push({ name: `block_${i}`, half: [h, h, h], mass: 0.4, at: [box.max.x + 0.06 + 2 * h, -(box.min.z + box.max.z) / 2 + (1 - i) * 2.6 * h, h], color: ["#e0533d", "#3d7fe0", "#f0b429"][i] }); }
  if (spec.bread) for (const side of [-1, 1]) extras.push({ name: `slice_${side}`, half: [0.05, 0.005, 0.05], mass: 0.035, at: [0, side * 0.031, 0.168], color: "#d9a662" });
  const model = mujoco.MjModel.from_xml_string(physics(xml, extras, spec.floor !== false)), data = new mujoco.MjData(model);
  world?.group.removeFromParent(); world?.data.delete(); world?.model.delete(); jacobian?.delete(); jacobian = new mujoco.DoubleBuffer(3 * model.nv);

  const group = new THREE.Group(), parts = [], id = body => mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY.value, body);
  scene.add(group); group.add(gltf.scene); gltf.scene.updateMatrixWorld(true);
  const nodes = asset.links.map(link => gltf.scene.getObjectByName(THREE.PropertyBinding.sanitizeNodeName(link.name)));
  asset.links.forEach((link, i) => { group.attach(nodes[i]); nodes[i].userData.body = id(link.name); parts.push(nodes[i]); });
  for (const item of extras) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(item.half[0] * 2, item.half[2] * 2, item.half[1] * 2), new THREE.MeshStandardMaterial({ color: item.color, roughness: 0.6 }));
    mesh.userData.body = id(item.name); group.add(mesh); parts.push(mesh);
  }
  group.traverse(node => { if (node.isMesh) { node.castShadow = !node.material.transparent; node.receiveShadow = true; } });
  world = { name, spec, model, data, group, parts, shapes: collisionShapes(asset, nodes), dt: model.opt.timestep, owed: 0 };
  mujoco.mj_forward(model, data); draw();

  const size = box.getSize(new THREE.Vector3()), mid = box.getCenter(new THREE.Vector3()), r = size.length() / 2;
  ground.visible = spec.floor !== false; ground.scale.setScalar(r * 16); scene.fog = new THREE.Fog("#d9dadb", r * 8, r * 15);
  const side = Math.sign((spec.from ?? [0, 0, 1])[2]); key.position.set(mid.x - r * 2 * side, mid.y + r * 4, mid.z + r * 3 * side); key.target.position.copy(mid); key.shadow.normalBias = r * 0.004;
  Object.assign(key.shadow.camera, { left: -r * 2.4, right: r * 2.4, top: r * 2.4, bottom: -r * 2.4, near: r * 0.1, far: r * 12 }); key.shadow.camera.updateProjectionMatrix();
  camera.near = r * 0.02; camera.far = r * 40; world.home = () => { camera.position.copy(mid).add(new THREE.Vector3(...spec.from ?? [0.62, 0.42, 1]).normalize().multiplyScalar(r * 4.6 / Math.min(1, camera.aspect * 0.95))); controls.target.copy(mid); controls.minDistance = r * 0.5; controls.maxDistance = r * 9; controls.update(); };
  world.home();
  const moving = asset.links.filter(link => link.joint && !["fixed", "free", "snap"].includes(link.joint.kind)).length;
  $("title").textContent = asset.title; $("hint").textContent = spec.say;
  $("facts").textContent = `${asset.size.map(side => Math.round(side * 1000).toLocaleString("en-US")).join(" × ")} mm · ${asset.mass.toFixed(asset.mass < 10 ? 2 : 1)} kg · ${moving} joints · MuJoCo 4.2, steps of ${world.dt * 1000} ms`;
  showShapes(); said(""); document.body.dataset.ready = name;
}

function collisionShapes(asset, nodes) {
  const fill = new THREE.MeshBasicMaterial({ color: "#1f7ae0", transparent: true, opacity: 0.22, depthWrite: false }), edge = new THREE.LineBasicMaterial({ color: "#1f7ae0" });
  return asset.links.map((link, i) => {
    const group = new THREE.Group(); group.rotation.x = -Math.PI / 2; nodes[i].add(group);
    for (const { kind, dims, pos, quat } of link.colliders) {
      const shape = kind === "box" ? new THREE.BoxGeometry(...dims) : kind === "hull" ? new ConvexGeometry(dims.map(point => new THREE.Vector3(...point)))
        : (kind === "capsule" ? new THREE.CapsuleGeometry(dims[0], dims[1], 6, 24) : new THREE.CylinderGeometry(dims[0], dims[0], dims[1], 28)).rotateX(Math.PI / 2);
      for (const node of [new THREE.Mesh(shape, fill), new THREE.LineSegments(new THREE.EdgesGeometry(shape, 25), edge)]) {
        if (pos) node.position.set(...pos);
        if (quat) node.quaternion.set(quat[1], quat[2], quat[3], quat[0]);
        node.raycast = () => {}; group.add(node);
      }
    }
    return group;
  });
}
const showShapes = () => world.shapes.forEach(group => { group.visible = $("shapes").getAttribute("aria-pressed") === "true"; });

/** Puts every part where MuJoCo says it is. */
function draw() {
  const { xpos, xquat } = world.data;
  for (const part of world.parts) {
    const b = part.userData.body;
    part.position.set(xpos[3 * b], xpos[3 * b + 2], -xpos[3 * b + 1]);
    part.quaternion.set(xquat[4 * b + 1], xquat[4 * b + 3], -xquat[4 * b + 2], xquat[4 * b]);
  }
}

// The pointer. Moved, it pulls the grabbed point with a spring; held still, it pushes away from the viewer, harder and harder.
let hand = null, jacobian = null;
const ray = new THREE.Raycaster(), at = new THREE.Vector2(), q = new THREE.Quaternion(), p = new THREE.Vector3(), v = new THREE.Vector3(), f = new THREE.Vector3(), arm = new THREE.Vector3();
const point = event => { const r = renderer.domElement.getBoundingClientRect(); at.set((event.clientX - r.left) / r.width * 2 - 1, 1 - (event.clientY - r.top) / r.height * 2); ray.setFromCamera(at, camera); };
function grab(event) {
  if (!world || !event.isPrimary || event.button) return;
  point(event); const hit = ray.intersectObjects(world.parts, true)[0]; if (!hit) return;
  let part = hit.object; while (part.userData.body === undefined) part = part.parent;
  hand = { b: part.userData.body, local: toSim(part.worldToLocal(hit.point.clone())), x: event.clientX, y: event.clientY, cursor: at.clone(), moved: false, push: 0, target: toSim(hit.point), away: toSim(ray.ray.direction), last: null, force: 0 };
  controls.enabled = false; renderer.domElement.setPointerCapture(event.pointerId); event.stopImmediatePropagation();
}
function drag(event) {
  if (!hand) return;
  if (Math.hypot(event.clientX - hand.x, event.clientY - hand.y) > 6) hand.moved = true;
  point(event); hand.cursor?.copy(at);
}
function letGo() { hand = null; controls.enabled = true; $("rope").hidden = true; $("force").textContent = ""; }
renderer.domElement.addEventListener("pointerdown", grab, { capture: true });
renderer.domElement.addEventListener("pointermove", drag);
for (const type of ["pointerup", "pointercancel"]) renderer.domElement.addEventListener(type, letGo);

/** Where the grabbed point is now, in MuJoCo's world. */
function grabbed(out) {
  const { b, local } = hand, { xpos, xquat } = world.data;
  q.set(xquat[4 * b + 1], xquat[4 * b + 2], xquat[4 * b + 3], xquat[4 * b]);
  return out.copy(local).applyQuaternion(q).add(arm.set(xpos[3 * b], xpos[3 * b + 1], xpos[3 * b + 2]));
}

/**
 * Turns the way from the grabbed point to the cursor, which is flat, into a way in space: along the directions in which the
 * part can move at that point (MuJoCo's Jacobian). So a drawer follows the cursor out of its cabinet from any side, a lever
 * turns, and a loose thing moves in the plane of the picture.
 */
const view = new THREE.Matrix4(), axes = new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1);
function aim() {
  if (!hand?.moved || !hand.cursor) return;
  const { model, data } = world, { nv } = model; grabbed(p);
  view.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(axes);
  const m = view.elements, row = i => [m[i], m[i + 4], m[i + 8], m[i + 12]], [mx, my, mw] = [row(0), row(1), row(3)], dot = (r, x) => r[0] * x.x + r[1] * x.y + r[2] * x.z;
  const w = dot(mw, p) + mw[3], x = (dot(mx, p) + mx[3]) / w, y = (dot(my, p) + my[3]) / w, wide = camera.aspect;
  // How the picture of the point moves with the point: both rows in units of half the picture's height.
  const right = [0, 1, 2].map(i => (mx[i] - x * mw[i]) / w * wide), up = [0, 1, 2].map(i => (my[i] - y * mw[i]) / w), scale = (right.reduce((sum, a) => sum + a * a, 0) + up.reduce((sum, a) => sum + a * a, 0)) / 2;
  const ex = (hand.cursor.x - x) * wide, ey = hand.cursor.y - y;
  mujoco.mj_jac(model, data, jacobian, null, [p.x, p.y, p.z], hand.b);
  const J = jacobian.GetView(), ways = [];
  for (let i = 0; i < nv; i++) {
    const t = [J[i], J[nv + i], J[2 * nv + i]], length = Math.hypot(...t); if (length < 2e-3) continue;
    const loose = model.jnt_type[model.dof_jntid[i]] === 0 ? 0.35 : 1, unit = t.map(a => a / length * loose);
    ways.push({ unit, x: right[0] * unit[0] + right[1] * unit[1] + right[2] * unit[2], y: up[0] * unit[0] + up[1] * unit[1] + up[2] * unit[2] });
  }
  // Least squares with a little damping, so a movement straight into the picture does not run away.
  let a = 0.02 * scale, b = 0, c = 0.02 * scale; for (const way of ways) { a += way.x * way.x; b += way.x * way.y; c += way.y * way.y; }
  const det = a * c - b * b, lx = (c * ex - b * ey) / det, ly = (a * ey - b * ex) / det;
  hand.target.copy(p); for (const { unit, x: wx, y: wy } of ways) { const k = wx * lx + wy * ly; hand.target.x += unit[0] * k; hand.target.y += unit[1] * k; hand.target.z += unit[2] * k; }
}

/** Before each step: the hand's force on the grabbed point, as a force and a torque at the part's center of mass. */
function pull() {
  const { data, model, spec, dt } = world, wrench = data.xfrc_applied; wrench.fill(0); if (!hand) return;
  const { b } = hand, { xipos } = data; grabbed(p);
  hand.last ? v.copy(p).sub(hand.last).divideScalar(dt) : v.set(0, 0, 0); hand.last = (hand.last ?? new THREE.Vector3()).copy(p);
  const stiff = spec.pull * 4;
  if (hand.moved) f.copy(hand.target).sub(p).multiplyScalar(stiff); else { hand.push = Math.min(1, hand.push + dt / 1.2); f.copy(hand.away).multiplyScalar(spec.pull * hand.push ** 2); }
  f.clampLength(0, spec.pull); hand.force = f.length();
  f.addScaledVector(v, -Math.min(stiff * 0.1, 0.4 * model.body_mass[b] / dt));
  arm.set(p.x - xipos[3 * b], p.y - xipos[3 * b + 1], p.z - xipos[3 * b + 2]).cross(f);
  wrench.set([f.x, f.y, f.z, arm.x, arm.y, arm.z], 6 * b);
}

/** Runs whole steps for this much time; a slow computer falls behind instead of skipping. */
function advance(seconds) {
  world.owed = Math.min(world.owed + seconds, 1 / 20);
  while (world.owed >= world.dt) { pull(); mujoco.mj_step(world.model, world.data); world.owed -= world.dt; }
}

function showHand() {
  if (!hand?.last) return;
  const seen = toScene([hand.last.x, hand.last.y, hand.last.z]).project(camera), x = (seen.x + 1) / 2 * innerWidth, y = (1 - seen.y) / 2 * innerHeight, rope = $("rope");
  $("force").textContent = `${hand.force < 10 ? hand.force.toFixed(1) : Math.round(hand.force)} N`;
  $("force").style.transform = `translate(${x + 14}px, ${y - 34}px)`;
  rope.hidden = !hand.moved || !hand.cursor; if (rope.hidden) return;
  const dx = (hand.cursor.x + 1) / 2 * innerWidth - x, dy = (1 - hand.cursor.y) / 2 * innerHeight - y;
  rope.style.width = `${Math.hypot(dx, dy)}px`; rope.style.transform = `translate(${x}px, ${y}px) rotate(${Math.atan2(dy, dx)}rad)`;
}

const fit = () => { renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); world?.home(); };
addEventListener("resize", fit); fit();
const start = name => open(name).catch(error => { console.error(error); said("This object could not be loaded. Please try another one, or reload the page."); });
for (const [name, { label }] of Object.entries(OBJECTS)) {
  const button = document.createElement("button"), picture = document.createElement("img");
  picture.src = `images/${name}.webp`; picture.alt = label; picture.loading = "lazy";
  button.dataset.name = name; button.title = label; button.append(picture); button.onclick = () => { location.hash = name; }; $("list").append(button);
}
const wanted = () => { const name = location.hash.slice(1); return name in OBJECTS ? name : "door_lever_36x80"; };
addEventListener("hashchange", () => start(wanted()));
$("again").onclick = () => { letGo(); mujoco.mj_resetData(world.model, world.data); mujoco.mj_forward(world.model, world.data); world.home(); };
$("shapes").onclick = () => { $("shapes").setAttribute("aria-pressed", String($("shapes").getAttribute("aria-pressed") !== "true")); showShapes(); };

try { mujoco = await (await import(MUJOCO)).default(); } catch (error) { console.error(error); said("MuJoCo could not be started in this browser. The files on GitHub are complete."); throw error; }
await start(wanted());
function frame(seconds) { aim(); advance(seconds); draw(); showHand(); controls.update(); renderer.render(scene, camera); }
let before = performance.now();
renderer.setAnimationLoop(now => {
  const seconds = Math.max(0, now - before) / 1000; before = now; if (world && !window.demo.paused) frame(seconds);
});
// For the tests and the film: the same calls the pointer makes. Paused, only `frame` moves the time on.
window.demo = { paused: false, frame, aim, camera, get world() { return world; }, get hand() { return hand; }, set hand(value) { hand = value; }, mujoco, advance, draw, open: start, objects: Object.keys(OBJECTS) };
