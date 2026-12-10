import * as T from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { sampleArmAt, type PreparedArm } from "./arms";
import { buildDistrict } from "./streetscape";
import type { VehiclePose } from "./trafficView";

export type CameraPreset = "Top" | "Orbit" | "Street" | "Cinematic";
export interface CameraState {
  pos: T.Vector3;
  target: T.Vector3;
}
export type Scene3DController = ReturnType<typeof createScene3D>;
const palette = [
  0xc5513e, 0xf8ebce, 0x3d7490, 0xf2c246, 0x819ca1, 0xc6c2ab, 0x34776a, 0x676e7d, 0xf7f2e8, 0x903e35,
  0x508aa3,
];

function hull(sections: number[][]) {
  const pts: number[] = [],
    idx: number[] = [];
  for (const [x, low, high, half, topHalf] of sections)
    pts.push(x, low, -half, x, low, half, x, high, topHalf, x, high, -topHalf);
  for (let n = 0; n < sections.length - 1; n++)
    for (let side = 0; side < 4; side++) {
      const a = n * 4 + side,
        b = n * 4 + ((side + 1) % 4);
      idx.push(a, b, a + 4, b, b + 4, a + 4);
    }
  const last = 4 * (sections.length - 1);
  idx.push(0, 3, 1, 1, 3, 2, last, last + 1, last + 3, last + 1, last + 2, last + 3);
  const g = new T.BufferGeometry();
  g.setAttribute("position", new T.Float32BufferAttribute(pts, 3));
  g.setIndex(idx);
  const flat = g.toNonIndexed();
  g.dispose();
  flat.computeVertexNormals();
  return flat;
}

function fleet(scene: T.Scene, capacity: number) {
  const dummy = new T.Object3D(),
    color = new T.Color();
  const parts: T.InstancedMesh[] = [];
  function part(g: T.BufferGeometry, hex: number, basic = false) {
    const m = basic
      ? new T.MeshBasicMaterial({ color: hex, side: T.DoubleSide })
      : new T.MeshStandardMaterial({ color: hex, roughness: 0.55, side: T.DoubleSide });
    const mesh = new T.InstancedMesh(g, m, capacity);
    mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
    mesh.frustumCulled = false;
    mesh.count = 0;
    scene.add(mesh);
    parts.push(mesh);
    return mesh;
  }
  const body = part(
    hull([
      [-2.24, 0.4, 0.87, 0.75, 0.78],
      [-1.92, 0.34, 1, 0.9, 0.85],
      [1.42, 0.34, 0.95, 0.89, 0.83],
      [2.22, 0.43, 0.79, 0.8, 0.77],
    ]),
    0xffffff,
  );
  part(
    hull([
      [-1.54, 0.94, 1, 0.79, 0.76],
      [-1.02, 0.96, 1.54, 0.82, 0.67],
      [0.39, 0.94, 1.53, 0.82, 0.66],
      [1.18, 0.9, 0.97, 0.79, 0.74],
    ]),
    0x263e45,
  );
  const roof = part(
    hull([
      [-1.09, 1.49, 1.55, 0.67, 0.64],
      [0.37, 1.49, 1.56, 0.66, 0.62],
      [0.51, 1.46, 1.5, 0.66, 0.64],
    ]),
    0xffffff,
  );
  function combined(geoms: T.BufferGeometry[], col: number, basic = false) {
    const g = mergeGeometries(geoms)!;
    geoms.forEach((p) => p.dispose());
    return part(g, col, basic);
  }
  const wheels: T.BufferGeometry[] = [],
    hubs: T.BufferGeometry[] = [],
    posts: T.BufferGeometry[] = [],
    head: T.BufferGeometry[] = [],
    tail: T.BufferGeometry[] = [];
  for (const s of [-1, 1]) {
    for (const x of [-1.45, 1.39]) {
      wheels.push(
        new T.CylinderGeometry(0.34, 0.34, 0.2, 12).rotateX(Math.PI / 2).translate(x, 0.4, 0.82 * s),
      );
      hubs.push(
        new T.CylinderGeometry(0.17, 0.17, 0.02, 10).rotateX(Math.PI / 2).translate(x, 0.4, 0.93 * s),
      );
    }
    posts.push(new T.BoxGeometry(0.1, 0.53, 0.08).rotateX(s * -0.25).translate(-0.34, 1.25, s * 0.742));
    posts.push(new T.BoxGeometry(0.23, 0.15, 0.2).translate(0.66, 1.12, s * 0.91));
    head.push(new T.BoxGeometry(0.11, 0.17, 0.4).translate(2.18, 0.7, 0.55 * s));
    tail.push(new T.BoxGeometry(0.09, 0.15, 0.38).translate(-2.23, 0.75, 0.57 * s));
  }
  posts.push(new T.BoxGeometry(0.06, 0.14, 0.66).translate(2.23, 0.65, 0));
  combined(wheels, 0x202723);
  combined(hubs, 0x9b9e99);
  combined(posts, 0x666e6c);
  combined(head, 0xfff0bb, true);
  combined(tail, 0xce3f29, true);
  combined(
    [
      new T.BoxGeometry(0.05, 0.14, 0.46).translate(-2.28, 0.59, 0),
      new T.BoxGeometry(0.05, 0.14, 0.46).translate(2.26, 0.56, 0),
    ],
    0xece8ce,
  );
  const shadowCanvas = document.createElement("canvas");
  shadowCanvas.width = shadowCanvas.height = 64;
  const ctx = shadowCanvas.getContext("2d")!,
    grad = ctx.createRadialGradient(32, 32, 9, 32, 32, 32);
  grad.addColorStop(0, "rgba(12,15,14,.58)");
  grad.addColorStop(0.68, "rgba(12,15,14,.38)");
  grad.addColorStop(1, "rgba(12,15,14,0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 64, 64);
  const shade = new T.InstancedMesh(
    new T.PlaneGeometry(5.9, 2.9).rotateX(-Math.PI / 2).translate(0, 0.022, 0),
    new T.MeshBasicMaterial({
      map: new T.CanvasTexture(shadowCanvas),
      transparent: true,
      depthWrite: false,
    }),
    capacity,
  );
  shade.frustumCulled = false;
  shade.count = 0;
  parts.push(shade);
  scene.add(shade);
  return (poses: VehiclePose[]) => {
    const count = Math.min(poses.length, capacity);
    for (let i = 0; i < count; i++) {
      const v = poses[i];
      dummy.position.set(v.x, 0.065, -v.y);
      dummy.rotation.y = Math.atan2(v.dy, v.dx);
      dummy.updateMatrix();
      for (const mesh of parts) mesh.setMatrixAt(i, dummy.matrix);
      color.setHex(palette[v.paint]);
      body.setColorAt(i, color);
      roof.setColorAt(i, color);
    }
    for (const mesh of parts) {
      mesh.count = count;
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
  };
}

export function createScene3D(container: HTMLElement, arms: PreparedArm[]) {
  const scene = new T.Scene();
  scene.background = new T.Color(0xbedcf3);
  scene.fog = new T.FogExp2(0xc4d3d0, 0.0055);
  const renderer = new T.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.65));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.needsUpdate = true;
  renderer.domElement.setAttribute("aria-label", "Interactive 3D view of Kalady Junction");
  container.append(renderer.domElement);
  const camera = new T.PerspectiveCamera(43, 1, 0.15, 600);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.13;
  controls.maxPolarAngle = Math.PI * 0.486;
  controls.minDistance = 3;
  controls.maxDistance = 245;
  scene.add(new T.HemisphereLight(0xe5f3ff, 0xc8bdad, 1.8));
  const sun = new T.DirectionalLight(0xffecd0, 2.25);
  sun.position.set(-45, 62, -34);
  sun.castShadow = true;
  Object.assign(sun.shadow.camera, { left: -65, right: 65, top: 65, bottom: -65, near: 1, far: 195 });
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.bias = -0.00055;
  sun.shadow.normalBias = 0.025;
  scene.add(sun);
  const sky = new T.Mesh(
    new T.SphereGeometry(490, 24, 16),
    new T.ShaderMaterial({
      side: T.BackSide,
      depthWrite: false,
      vertexShader:
        "varying float h; void main(){h=normalize(position).y;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
      fragmentShader: `varying float h; void main(){
      vec3 horizon=vec3(.76,.83,.81), zenith=vec3(.26,.53,.80);
      gl_FragColor=vec4(mix(horizon,zenith,smoothstep(-.02,.62,h)),1.);
      #include <colorspace_fragment>
    }`,
    }),
  );
  scene.add(sky);
  const lenses = buildDistrict(scene, arms);
  const setCars = fleet(scene, 512);
  let auto = false,
    last = performance.now(),
    angle = 0,
    muted = false;
  let changed: (() => void) | null = null;
  controls.addEventListener("change", () => {
    if (!muted) changed?.();
  });
  const observer = new ResizeObserver(resize);
  observer.observe(container);
  function resize() {
    const w = container.clientWidth,
      h = container.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  function setCameraPreset(preset: CameraPreset) {
    muted = true;
    auto = preset === "Cinematic";
    angle = 0;
    controls.target.set(0, 0.9, 0);
    if (preset === "Top") {
      camera.position.set(0, 95, 0.1);
    } else if (preset === "Street") {
      const road = arms.find((a) => a.id === "mc_road_se") ?? arms[0];
      const p = sampleArmAt(road, road.totalLength - 25);
      camera.position.set(p.x - p.dy * 5.5, 2.35, -(p.y + p.dx * 5.5));
      controls.target.set(0, 1.7, 0);
    } else if (auto) {
      camera.position.set(45, 30, 0);
    } else {
      camera.position.set(3, 31, 42);
      controls.target.set(0, 0.5, -1.5);
    }
    controls.update();
    muted = false;
  }
  resize();
  setCameraPreset("Orbit");
  return {
    resize,
    setCameraPreset,
    onCameraChange(fn: () => void) {
      changed = fn;
    },
    getCameraState(): CameraState {
      return { pos: camera.position.clone(), target: controls.target.clone() };
    },
    setCameraState(state: CameraState) {
      muted = true;
      camera.position.copy(state.pos);
      controls.target.copy(state.target);
      controls.update();
      muted = false;
    },
    update(poses: VehiclePose[], signals: readonly number[]) {
      for (let i = 0; i < lenses.length; i++)
        for (let j = 0; j < 3; j++)
          lenses[i][j].color.setHex(j === signals[i] ? [0x70ff69, 0xffcf37, 0xff3f28][j] : 0x293335);
      setCars(poses);
      const now = performance.now();
      if (auto) {
        angle += Math.min(0.15, (now - last) / 1000) * 0.09;
        camera.position.set(45 * Math.cos(angle), 30, 45 * Math.sin(angle));
      }
      last = now;
      controls.update();
      renderer.render(scene, camera);
    },
    dispose() {
      observer.disconnect();
      controls.dispose();
      const textures = new Set<T.Texture>(),
        materials = new Set<T.Material>(),
        geometries = new Set<T.BufferGeometry>();
      scene.traverse((obj) => {
        if (!(obj instanceof T.Mesh || obj instanceof T.LineSegments)) return;
        if (obj instanceof T.InstancedMesh) obj.dispose();
        geometries.add(obj.geometry);
        for (const mat of Array.isArray(obj.material) ? obj.material : [obj.material]) {
          materials.add(mat);
          for (const val of Object.values(mat)) if (val instanceof T.Texture) textures.add(val);
        }
      });
      textures.forEach((t) => t.dispose());
      materials.forEach((m) => m.dispose());
      geometries.forEach((g) => g.dispose());
      sun.shadow.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    },
  };
}
