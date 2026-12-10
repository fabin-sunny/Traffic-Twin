// Optional Three.js 3D renderer for a single junction panel with instanced cars, traffic lights, and camera presets.
import {
  BoxGeometry,
  BufferGeometry,
  Color,
  CylinderGeometry,
  DirectionalLight,
  DoubleSide,
  DynamicDrawUsage,
  Float32BufferAttribute,
  HemisphereLight,
  InstancedMesh,
  Material,
  Mesh,
  MeshBasicMaterial,
  MeshLambertMaterial,
  MeshStandardMaterial,
  Object3D,
  PerspectiveCamera,
  PlaneGeometry,
  Scene,
  SphereGeometry,
  WebGLRenderer,
} from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { type PreparedArm, sampleArmAt } from "./arms.ts";

export type CameraPreset = "Top" | "Orbit" | "Street" | "Cinematic";

export interface CameraState {
  pos: [number, number, number];
  target: [number, number, number];
}

export interface Scene3DController {
  update(carsView: Float32Array, signalColors: readonly number[], tickFraction: number): void;
  setCameraPreset(name: CameraPreset): void;
  getCameraState(): CameraState;
  setCameraState(state: CameraState): void;
  onCameraChange(cb: (() => void) | null): void;
  resize(): void;
  dispose(): void;
}

const FIXED_DT = 0.1;
const ROAD_WIDTH_M = 7.0;
const CAR_LENGTH_M = 4.5;
const CAR_WIDTH_M = 1.8;
const CAR_HEIGHT_M = 1.5;
const MAX_CARS = 512;

const COLOR_MOVING = new Color(0x2563eb);
const COLOR_HALTED = new Color(0xf59e0b);
const SIGNAL_HEX = [0x22c55e, 0xfacc15, 0xef4444];

// Checks whether a WebGL rendering context can be created in the current browser.
export function isWebGLAvailable(): boolean {
  try {
    const testCanvas = document.createElement("canvas");
    return Boolean(
      window.WebGLRenderingContext &&
        (testCanvas.getContext("webgl2") || testCanvas.getContext("webgl"))
    );
  } catch {
    return false;
  }
}

// Builds a flat 7 m-wide ribbon BufferGeometry in the XZ ground plane from an arm polyline.
function buildRoadRibbonGeometry(arm: PreparedArm): BufferGeometry {
  const pts = arm.polyline;
  const halfW = ROAD_WIDTH_M / 2;
  const positions: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i < pts.length; i++) {
    let tx = 0;
    let ty = 0;
    if (i > 0) {
      const dx = pts[i].x - pts[i - 1].x;
      const dy = pts[i].y - pts[i - 1].y;
      const len = Math.hypot(dx, dy) || 1;
      tx += dx / len;
      ty += dy / len;
    }
    if (i < pts.length - 1) {
      const dx = pts[i + 1].x - pts[i].x;
      const dy = pts[i + 1].y - pts[i].y;
      const len = Math.hypot(dx, dy) || 1;
      tx += dx / len;
      ty += dy / len;
    }
    const tNorm = Math.hypot(tx, ty) || 1;
    tx /= tNorm;
    ty /= tNorm;

    const nx = -ty * halfW;
    const ny = tx * halfW;
    const p = pts[i];
    positions.push(p.x + nx, 0.02, -(p.y + ny));
    positions.push(p.x - nx, 0.02, -(p.y - ny));

    if (i < pts.length - 1) {
      const b = i * 2;
      indices.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
    }
  }

  const geom = new BufferGeometry();
  geom.setAttribute("position", new Float32BufferAttribute(positions, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

export function createScene3D(container: HTMLElement, arms: PreparedArm[]): Scene3DController {
  const geometries: BufferGeometry[] = [];
  const materials: Material[] = [];
  const trackGeom = <T extends BufferGeometry>(g: T): T => {
    geometries.push(g);
    return g;
  };
  const trackMat = <T extends Material>(m: T): T => {
    materials.push(m);
    return m;
  };

  const scene = new Scene();
  scene.background = new Color(0xf1f5f9);

  const width = Math.max(1, container.clientWidth);
  const height = Math.max(1, container.clientHeight);
  const camera = new PerspectiveCamera(48, width / height, 0.5, 1800);

  const renderer = new WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.shadowMap.enabled = false;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height);
  renderer.domElement.style.display = "block";
  renderer.domElement.style.width = "100%";
  renderer.domElement.style.height = "100%";
  container.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.485;
  controls.minDistance = 12;
  controls.maxDistance = 650;

  // Soft lighting without shadows.
  const hemi = new HemisphereLight(0xffffff, 0xcbd5e1, 1.1);
  const dir = new DirectionalLight(0xffffff, 0.85);
  dir.position.set(120, 220, 140);
  dir.castShadow = false;
  scene.add(hemi, dir);

  // Light ground plane.
  const groundGeom = trackGeom(new PlaneGeometry(1600, 1600));
  const groundMat = trackMat(new MeshLambertMaterial({ color: 0xe2e8f0 }));
  const ground = new Mesh(groundGeom, groundMat);
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = 0;
  scene.add(ground);

  // Road ribbons + intersection junction apron + white stop lines + traffic-light poles/heads.
  const roadMat = trackMat(new MeshLambertMaterial({ color: 0x475569, side: DoubleSide }));
  const centerDiscGeom = trackGeom(new CylinderGeometry(6.2, 6.2, 0.022, 24));
  const centerDisc = new Mesh(centerDiscGeom, roadMat);
  centerDisc.position.set(0, 0.011, 0);
  scene.add(centerDisc);

  const stopLineGeom = trackGeom(new BoxGeometry(0.6, 0.03, ROAD_WIDTH_M));
  const stopLineMat = trackMat(new MeshBasicMaterial({ color: 0xffffff }));
  const poleGeom = trackGeom(new CylinderGeometry(0.14, 0.16, 4.5, 10));
  const poleMat = trackMat(new MeshStandardMaterial({ color: 0x1e293b, roughness: 0.7 }));
  const headGeom = trackGeom(new SphereGeometry(0.55, 12, 12));
  const signalHeadMats: MeshStandardMaterial[] = [];

  for (const arm of arms) {
    const ribbonGeom = trackGeom(buildRoadRibbonGeometry(arm));
    scene.add(new Mesh(ribbonGeom, roadMat));

    const stopSample = sampleArmAt(arm, arm.length);
    const stopBar = new Mesh(stopLineGeom, stopLineMat);
    stopBar.position.set(stopSample.x - 0.3 * stopSample.dx, 0.03, -(stopSample.y - 0.3 * stopSample.dy));
    stopBar.rotation.y = Math.atan2(stopSample.dy, stopSample.dx);
    scene.add(stopBar);

    const poleSample = sampleArmAt(arm, Math.max(0, arm.length - 6.0));
    const curbX = poleSample.x - poleSample.dy * 5.2;
    const curbY = poleSample.y + poleSample.dx * 5.2;

    const pole = new Mesh(poleGeom, poleMat);
    pole.position.set(curbX, 2.25, -curbY);
    scene.add(pole);

    const headMat = trackMat(
      new MeshStandardMaterial({
        color: 0xef4444,
        emissive: 0xef4444,
        emissiveIntensity: 1.3,
        roughness: 0.3,
      })
    );
    signalHeadMats.push(headMat);
    const head = new Mesh(headGeom, headMat);
    head.position.set(curbX, 4.75, -curbY);
    scene.add(head);
  }

  // Instanced box cars (4.5 m long x 1.8 m wide x 1.5 m high).
  const carGeom = trackGeom(new BoxGeometry(CAR_LENGTH_M, CAR_HEIGHT_M, CAR_WIDTH_M));
  const carMat = trackMat(new MeshStandardMaterial({ color: 0xffffff, roughness: 0.45, metalness: 0.08 }));
  const carsMesh = new InstancedMesh(carGeom, carMat, MAX_CARS);
  carsMesh.instanceMatrix.setUsage(DynamicDrawUsage);
  carsMesh.count = 0;
  scene.add(carsMesh);

  // Pick the busiest phase-0 arm (longest phase-0 road: mc_road_se) for the Street preset.
  const busiestArm =
    arms.filter((a) => a.phase === 0).sort((a, b) => b.length - a.length)[0] ?? arms[0];
  const busiestStop = sampleArmAt(busiestArm, Math.max(0, busiestArm.length - 4.0));
  const busiestApproach = sampleArmAt(busiestArm, Math.max(0, busiestArm.length - 70.0));

  let activePreset: CameraPreset = "Orbit";
  let cinematicPhase = 0;
  let lastRenderWallMs = performance.now();
  let suppressNotify = false;
  let camChangeCb: (() => void) | null = null;

  controls.addEventListener("change", () => {
    if (!suppressNotify && camChangeCb) {
      camChangeCb();
    }
  });

  function setCameraPreset(name: CameraPreset): void {
    activePreset = name;
    suppressNotify = true;
    if (name === "Top") {
      camera.position.set(0, 390, 0.2);
      controls.target.set(0, 0, 0);
    } else if (name === "Orbit") {
      camera.position.set(145, 165, 195);
      controls.target.set(0, 0, 0);
    } else if (name === "Street") {
      const camX = busiestStop.x + 12 * busiestStop.dx - 4.5 * busiestStop.dy;
      const camZ = -(busiestStop.y + 12 * busiestStop.dy + 4.5 * busiestStop.dx);
      camera.position.set(camX, 5.2, camZ);
      controls.target.set(busiestApproach.x, 1.4, -busiestApproach.y);
    } else {
      cinematicPhase = 0;
      camera.position.set(185, 95, 0);
      controls.target.set(0, 0, 0);
    }
    controls.update();
    suppressNotify = false;
  }

  setCameraPreset("Orbit");

  const dummy = new Object3D();
  const halfCarLen = CAR_LENGTH_M / 2;

  function update(carsView: Float32Array, signalColors: readonly number[], tickFraction: number): void {
    const nowMs = performance.now();
    const dtWall = Math.min(0.1, Math.max(0, (nowMs - lastRenderWallMs) / 1000));
    lastRenderWallMs = nowMs;

    for (let i = 0; i < signalHeadMats.length; i++) {
      const hex = SIGNAL_HEX[signalColors[i] ?? 2] ?? SIGNAL_HEX[2];
      signalHeadMats[i].color.setHex(hex);
      signalHeadMats[i].emissive.setHex(hex);
    }

    let instanceCount = 0;
    const clampedFrac = Math.max(0, Math.min(1, tickFraction));
    for (let i = 0; i + 2 < carsView.length && instanceCount < MAX_CARS; i += 3) {
      const armIdx = carsView[i] | 0;
      const posM = carsView[i + 1];
      const speedMps = carsView[i + 2];
      const arm = arms[armIdx];
      if (!arm) continue;

      const extrapPos = posM + speedMps * clampedFrac * FIXED_DT;
      const sample = sampleArmAt(arm, extrapPos);
      const centerX = sample.x - halfCarLen * sample.dx;
      const centerY = sample.y - halfCarLen * sample.dy;

      dummy.position.set(centerX, CAR_HEIGHT_M / 2 + 0.02, -centerY);
      dummy.rotation.set(0, Math.atan2(sample.dy, sample.dx), 0);
      dummy.updateMatrix();
      carsMesh.setMatrixAt(instanceCount, dummy.matrix);
      carsMesh.setColorAt(instanceCount, speedMps < 0.5 ? COLOR_HALTED : COLOR_MOVING);
      instanceCount++;
    }

    carsMesh.count = instanceCount;
    carsMesh.instanceMatrix.needsUpdate = true;
    if (carsMesh.instanceColor) {
      carsMesh.instanceColor.needsUpdate = true;
    }

    if (activePreset === "Cinematic") {
      cinematicPhase += dtWall * 0.22;
      const easedRadius = 175 + 22 * Math.sin(cinematicPhase * 0.7);
      const easedHeight = 92 + 18 * Math.cos(cinematicPhase * 0.5);
      suppressNotify = true;
      camera.position.set(
        Math.cos(cinematicPhase) * easedRadius,
        easedHeight,
        Math.sin(cinematicPhase) * easedRadius
      );
      controls.target.set(0, 0, 0);
      controls.update();
      suppressNotify = false;
    } else {
      controls.update();
    }

    renderer.render(scene, camera);
  }

  function resize(): void {
    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h);
  }

  function dispose(): void {
    camChangeCb = null;
    controls.dispose();
    for (const g of geometries) g.dispose();
    for (const m of materials) m.dispose();
    renderer.dispose();
    if (renderer.domElement.parentNode === container) {
      container.removeChild(renderer.domElement);
    }
  }

  return {
    update,
    setCameraPreset,
    getCameraState: () => ({
      pos: [camera.position.x, camera.position.y, camera.position.z],
      target: [controls.target.x, controls.target.y, controls.target.z],
    }),
    setCameraState: (state: CameraState) => {
      suppressNotify = true;
      camera.position.set(state.pos[0], state.pos[1], state.pos[2]);
      controls.target.set(state.target[0], state.target[1], state.target[2]);
      controls.update();
      suppressNotify = false;
    },
    onCameraChange: (cb: (() => void) | null) => {
      camChangeCb = cb;
    },
    resize,
    dispose,
  };
}
