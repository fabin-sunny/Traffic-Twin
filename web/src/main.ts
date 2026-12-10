// Side-by-side browser comparison running Fixed Timer vs. SUMO-trained PPO policy in lockstep via sim-core WASM.
import init, { type InitOutput, World } from "../../sim-core/pkg/sim_core.js";
import { loadArms, type Point2D, type PreparedArm, sampleArmAt } from "./arms.ts";
import {
  type CameraPreset,
  createScene3D,
  isWebGLAvailable,
  type Scene3DController,
} from "./scene3d.ts";

const FIXED_DT = 0.1;
const MAX_STEPS_PER_FRAME = 40;
const CAR_LENGTH_M = 4.5;
const CAR_WIDTH_M = 2.1;
const ROAD_WIDTH_M = 7.0;
const CHART_SAMPLE_INTERVAL_S = 1.0;

// Frozen Rust-tuned fixed green durations (phase 0 / phase 1) per scenario id.
const FROZEN_RUST_GREENS: Record<number, [number, number]> = {
  0: [20, 20], // balanced
  1: [50, 20], // asymmetric
  2: [80, 70], // shifting
  3: [100, 40], // overload
};

interface Bounds {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
}

interface ViewTransform {
  scale: number;
  centerX: number;
  centerY: number;
  halfWidth: number;
  halfHeight: number;
}

interface DelayPoint {
  t: number;
  fixedDelay: number;
  aiDelay: number;
}

interface PanelRefs {
  timeEl: HTMLElement;
  delayEl: HTMLElement;
  queueEl: HTMLElement;
  servedEl: HTMLElement;
  backlogEl: HTMLElement;
  maxWaitEl: HTMLElement;
}

// Fetches /policies/<name>.bin as Uint8Array, caching loaded binaries in memory.
const policyCache = new Map<string, Uint8Array>();
async function loadPolicyBytes(name: string): Promise<Uint8Array> {
  const cached = policyCache.get(name);
  if (cached) return cached;
  const response = await fetch(`/policies/${name}.bin`);
  if (!response.ok) {
    throw new Error(`Failed to load /policies/${name}.bin: ${response.status}`);
  }
  const bytes = new Uint8Array(await response.arrayBuffer());
  policyCache.set(name, bytes);
  return bytes;
}

function computeBounds(arms: PreparedArm[]): Bounds {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const arm of arms) {
    for (const pt of arm.polyline) {
      if (pt.x < minX) minX = pt.x;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.y > maxY) maxY = pt.y;
    }
  }
  return { minX, maxX, minY, maxY };
}

function buildTransform(bounds: Bounds, width: number, height: number): ViewTransform {
  const padding = 28;
  const availWidth = Math.max(1, width - padding * 2);
  const availHeight = Math.max(1, height - padding * 2);
  const spanX = Math.max(1, bounds.maxX - bounds.minX);
  const spanY = Math.max(1, bounds.maxY - bounds.minY);
  return {
    scale: Math.min(availWidth / spanX, availHeight / spanY),
    centerX: (bounds.minX + bounds.maxX) / 2,
    centerY: (bounds.minY + bounds.maxY) / 2,
    halfWidth: width / 2,
    halfHeight: height / 2,
  };
}

function worldToScreen(x: number, y: number, transform: ViewTransform): Point2D {
  return {
    x: transform.halfWidth + (x - transform.centerX) * transform.scale,
    y: transform.halfHeight - (y - transform.centerY) * transform.scale,
  };
}

function signalColorHex(code: number): string {
  if (code === 0) return "#22c55e";
  if (code === 1) return "#facc15";
  return "#ef4444";
}

function readCarsView(wasm: InitOutput, world: World): Float32Array {
  return new Float32Array(wasm.memory.buffer, world.buffer_ptr(), world.buffer_len());
}

function readSignalColors(world: World, armCount: number): number[] {
  const colors: number[] = [];
  for (let i = 0; i < armCount; i++) {
    colors.push(world.arm_signal_color(i));
  }
  return colors;
}

// Resizes a panel canvas to its CSS bounding box * devicePixelRatio and returns CSS dimensions.
function syncCanvasSize(canvas: HTMLCanvasElement, ctx: CanvasRenderingContext2D): { width: number; height: number } {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(1, rect.width);
  const height = Math.max(1, rect.height);
  const dpr = window.devicePixelRatio || 1;
  const targetW = Math.floor(width * dpr);
  const targetH = Math.floor(height * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { width, height };
}

// Renders any World onto the supplied 2D canvas with sub-tick extrapolated car positions.
function drawScene(
  wasm: InitOutput,
  canvas: HTMLCanvasElement,
  arms: PreparedArm[],
  bounds: Bounds,
  world: World,
  tickFraction: number
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const { width, height } = syncCanvasSize(canvas, ctx);
  const transform = buildTransform(bounds, width, height);
  const carsView = readCarsView(wasm, world);

  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = "#64748b";
  ctx.lineWidth = Math.max(5, ROAD_WIDTH_M * transform.scale);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  for (const arm of arms) {
    ctx.beginPath();
    arm.polyline.forEach((pt, idx) => {
      const screen = worldToScreen(pt.x, pt.y, transform);
      if (idx === 0) ctx.moveTo(screen.x, screen.y);
      else ctx.lineTo(screen.x, screen.y);
    });
    ctx.stroke();
  }

  const stopHalfWidth = ROAD_WIDTH_M * 0.65;
  const lightRadiusPx = Math.max(4, 3.0 * transform.scale);
  for (let armIdx = 0; armIdx < arms.length; armIdx++) {
    const stopDist = world.stop_line(armIdx);
    const sample = sampleArmAt(arms[armIdx], stopDist);
    const nx = -sample.dy * stopHalfWidth;
    const ny = sample.dx * stopHalfWidth;
    const pA = worldToScreen(sample.x - nx, sample.y - ny, transform);
    const pB = worldToScreen(sample.x + nx, sample.y + ny, transform);

    const lightColor = signalColorHex(world.arm_signal_color(armIdx));
    ctx.strokeStyle = lightColor;
    ctx.lineWidth = Math.max(2, 1.5 * transform.scale);
    ctx.lineCap = "butt";
    ctx.beginPath();
    ctx.moveTo(pA.x, pA.y);
    ctx.lineTo(pB.x, pB.y);
    ctx.stroke();

    const approachSample = sampleArmAt(arms[armIdx], Math.max(0, stopDist - 7.5));
    const curbX = approachSample.x - approachSample.dy * (ROAD_WIDTH_M * 0.85);
    const curbY = approachSample.y + approachSample.dx * (ROAD_WIDTH_M * 0.85);
    const dotScreen = worldToScreen(curbX, curbY, transform);
    ctx.beginPath();
    ctx.arc(dotScreen.x, dotScreen.y, lightRadiusPx, 0, Math.PI * 2);
    ctx.fillStyle = lightColor;
    ctx.fill();
    ctx.lineWidth = 1.25;
    ctx.strokeStyle = "#0f172a";
    ctx.stroke();
  }

  const carLenPx = Math.max(5, CAR_LENGTH_M * transform.scale);
  const carWidthPx = Math.max(2.5, CAR_WIDTH_M * transform.scale);
  const clampedFrac = Math.max(0, Math.min(1, tickFraction));
  for (let i = 0; i + 2 < carsView.length; i += 3) {
    const armIdx = carsView[i] | 0;
    const posM = carsView[i + 1];
    const speedMps = carsView[i + 2];
    const arm = arms[armIdx];
    if (!arm) continue;

    const extrapPos = posM + speedMps * clampedFrac * FIXED_DT;
    const sample = sampleArmAt(arm, extrapPos);
    const screen = worldToScreen(sample.x, sample.y, transform);
    const angle = Math.atan2(-sample.dy, sample.dx);

    ctx.save();
    ctx.translate(screen.x, screen.y);
    ctx.rotate(angle);
    ctx.fillStyle = speedMps < 0.5 ? "#f59e0b" : "#2563eb";
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 0.8;
    ctx.fillRect(-carLenPx, -carWidthPx / 2, carLenPx, carWidthPx);
    ctx.strokeRect(-carLenPx, -carWidthPx / 2, carLenPx, carWidthPx);
    ctx.restore();
  }

  // Signal status pill in the top-left corner of the canvas.
  ctx.fillStyle = "rgba(15, 23, 42, 0.82)";
  ctx.fillRect(8, 8, 126, 22);
  ctx.fillStyle = "#f8fafc";
  ctx.font = "600 11px system-ui, sans-serif";
  ctx.fillText(world.phase_state_label(), 14, 23);
}

// Draws the lightweight canvas line chart comparing cumulative average delay over simulated time.
function drawDelayChart(canvas: HTMLCanvasElement, history: DelayPoint[]): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const { width, height } = syncCanvasSize(canvas, ctx);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);

  const padL = 44;
  const padR = 14;
  const padT = 10;
  const padB = 24;
  const plotW = Math.max(10, width - padL - padR);
  const plotH = Math.max(10, height - padT - padB);

  const maxT = Math.max(30, history.length ? history[history.length - 1].t : 30);
  let maxDelay = 10;
  for (const pt of history) {
    if (pt.fixedDelay > maxDelay) maxDelay = pt.fixedDelay;
    if (pt.aiDelay > maxDelay) maxDelay = pt.aiDelay;
  }
  maxDelay = Math.ceil(maxDelay * 1.15);

  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = "#475569";

  for (let i = 0; i <= 3; i++) {
    const frac = i / 3;
    const y = padT + plotH * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(`${(maxDelay * frac).toFixed(0)}s`, padL - 6, y + 4);
  }

  ctx.textAlign = "center";
  ctx.fillText("0s", padL, height - 6);
  ctx.fillText(`${Math.round(maxT / 2)}s`, padL + plotW / 2, height - 6);
  ctx.fillText(`${Math.round(maxT)}s`, padL + plotW, height - 6);

  if (history.length < 2) return;

  const drawSeries = (color: string, getter: (pt: DelayPoint) => number): void => {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    history.forEach((pt, idx) => {
      const x = padL + (pt.t / maxT) * plotW;
      const y = padT + (1 - Math.min(1, getter(pt) / maxDelay)) * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };

  drawSeries("#d97706", (p) => p.fixedDelay);
  drawSeries("#16a34a", (p) => p.aiDelay);
}

function updatePanelMetrics(refs: PanelRefs, world: World): void {
  refs.timeEl.textContent = `${world.time().toFixed(1)} s`;
  refs.delayEl.textContent = `${world.avg_delay().toFixed(1)} s`;
  refs.queueEl.textContent = String(world.queue_length());
  refs.servedEl.textContent = String(world.vehicles_served());
  refs.backlogEl.textContent = String(world.backlog_len());
  refs.maxWaitEl.textContent = `${world.max_wait().toFixed(1)} s`;
}

async function run(): Promise<void> {
  const fixedCanvas = document.getElementById("canvas-fixed") as HTMLCanvasElement;
  const aiCanvas = document.getElementById("canvas-ai") as HTMLCanvasElement;
  const fixedHost3d = document.getElementById("host3d-fixed") as HTMLElement;
  const aiHost3d = document.getElementById("host3d-ai") as HTMLElement;
  const fixedLabel3d = document.getElementById("label3d-fixed") as HTMLElement;
  const aiLabel3d = document.getElementById("label3d-ai") as HTMLElement;
  const chartCanvas = document.getElementById("delay-chart") as HTMLCanvasElement;

  const scenarioSelect = document.getElementById("scenario-select") as HTMLSelectElement;
  const seedInput = document.getElementById("seed-input") as HTMLInputElement;
  const randomSeedBtn = document.getElementById("random-seed-btn") as HTMLButtonElement;
  const speedSlider = document.getElementById("speed-slider") as HTMLInputElement;
  const speedValueEl = document.getElementById("speed-value") as HTMLElement;
  const viewToggleBtn = document.getElementById("view-toggle-btn") as HTMLButtonElement;
  const cameraControlsEl = document.getElementById("camera-controls") as HTMLElement;
  const cameraPresetSelect = document.getElementById("camera-preset-select") as HTMLSelectElement;
  const syncCamerasCheckbox = document.getElementById("sync-cameras-checkbox") as HTMLInputElement;
  const playPauseBtn = document.getElementById("play-pause-btn") as HTMLButtonElement;
  const resetBtn = document.getElementById("reset-btn") as HTMLButtonElement;
  const modelSelect = document.getElementById("model-select") as HTMLSelectElement;
  const fixedBadgeEl = document.getElementById("fixed-params-badge") as HTMLElement;
  const overloadNoteEl = document.getElementById("overload-s100-note") as HTMLElement;

  const fixedRefs: PanelRefs = {
    timeEl: document.getElementById("fixed-time") as HTMLElement,
    delayEl: document.getElementById("fixed-delay") as HTMLElement,
    queueEl: document.getElementById("fixed-queue") as HTMLElement,
    servedEl: document.getElementById("fixed-served") as HTMLElement,
    backlogEl: document.getElementById("fixed-backlog") as HTMLElement,
    maxWaitEl: document.getElementById("fixed-max-wait") as HTMLElement,
  };
  const aiRefs: PanelRefs = {
    timeEl: document.getElementById("ai-time") as HTMLElement,
    delayEl: document.getElementById("ai-delay") as HTMLElement,
    queueEl: document.getElementById("ai-queue") as HTMLElement,
    servedEl: document.getElementById("ai-served") as HTMLElement,
    backlogEl: document.getElementById("ai-backlog") as HTMLElement,
    maxWaitEl: document.getElementById("ai-max-wait") as HTMLElement,
  };

  const [wasm, arms, initialPolicy] = await Promise.all([
    init(),
    loadArms(),
    loadPolicyBytes(modelSelect.value),
  ]);
  const armLengths = new Float64Array(arms.map((arm) => arm.length));
  const armPhases = new Uint32Array(arms.map((arm) => arm.phase));
  const bounds = computeBounds(arms);

  let currentScenario = Number(scenarioSelect.value) || 0;
  let currentSeed = Math.max(1, Math.floor(Number(seedInput.value) || 100000));

  const fixedWorld = new World(currentSeed, armLengths, armPhases);
  const aiWorld = new World(currentSeed, armLengths, armPhases);
  fixedWorld.set_controller_mode(0);
  if (!aiWorld.set_policy(initialPolicy)) {
    throw new Error("Failed to parse initial AI policy");
  }
  aiWorld.set_controller_mode(2);

  let is3DMode = false;
  let fixedScene3D: Scene3DController | null = null;
  let aiScene3D: Scene3DController | null = null;
  const webglSupported = isWebGLAvailable();
  if (!webglSupported) {
    viewToggleBtn.disabled = true;
    viewToggleBtn.title = "WebGL unavailable in this browser; using 2D view.";
  }

  let delayHistory: DelayPoint[] = [];
  let lastSampleTime = -1;
  let accumulator = 0;

  function updateOverloadNote(): void {
    const show = modelSelect.value === "v2_s100" && currentScenario === 3;
    overloadNoteEl.classList.toggle("visible", show);
  }

  function applyFrozenFixedGreens(scenarioId: number): void {
    const [gA, gB] = FROZEN_RUST_GREENS[scenarioId] ?? [20, 20];
    fixedWorld.set_green_durations(gA, gB);
    fixedBadgeEl.textContent = `${gA} / ${gB} s`;
  }

  function setDOMForViewMode(mode3d: boolean): void {
    fixedCanvas.style.display = mode3d ? "none" : "block";
    aiCanvas.style.display = mode3d ? "none" : "block";
    fixedHost3d.style.display = mode3d ? "block" : "none";
    aiHost3d.style.display = mode3d ? "block" : "none";
    fixedLabel3d.style.display = mode3d ? "block" : "none";
    aiLabel3d.style.display = mode3d ? "block" : "none";
    cameraControlsEl.classList.toggle("hidden", !mode3d);
    viewToggleBtn.textContent = mode3d ? "View: 3D" : "View: 2D";
  }

  function disable3DAndDispose(): void {
    is3DMode = false;
    setDOMForViewMode(false);
    fixedScene3D?.dispose();
    aiScene3D?.dispose();
    fixedScene3D = null;
    aiScene3D = null;
  }

  function enable3DOrFallback(): void {
    if (!webglSupported) {
      disable3DAndDispose();
      return;
    }
    try {
      setDOMForViewMode(true);
      fixedScene3D = createScene3D(fixedHost3d, arms);
      aiScene3D = createScene3D(aiHost3d, arms);
      const preset = cameraPresetSelect.value as CameraPreset;
      fixedScene3D.setCameraPreset(preset);
      aiScene3D.setCameraPreset(preset);

      fixedScene3D.onCameraChange(() => {
        if (syncCamerasCheckbox.checked && fixedScene3D && aiScene3D) {
          aiScene3D.setCameraState(fixedScene3D.getCameraState());
        }
      });
      aiScene3D.onCameraChange(() => {
        if (syncCamerasCheckbox.checked && fixedScene3D && aiScene3D) {
          fixedScene3D.setCameraState(aiScene3D.getCameraState());
        }
      });
      is3DMode = true;
    } catch {
      disable3DAndDispose();
    }
  }

  function renderAll(): void {
    const tickFraction = accumulator / FIXED_DT;
    if (is3DMode && fixedScene3D && aiScene3D) {
      if (!document.hidden) {
        fixedScene3D.update(
          readCarsView(wasm, fixedWorld),
          readSignalColors(fixedWorld, arms.length),
          tickFraction
        );
        aiScene3D.update(
          readCarsView(wasm, aiWorld),
          readSignalColors(aiWorld, arms.length),
          tickFraction
        );
        fixedLabel3d.textContent = fixedWorld.phase_state_label();
        aiLabel3d.textContent = aiWorld.phase_state_label();
      }
    } else {
      drawScene(wasm, fixedCanvas, arms, bounds, fixedWorld, tickFraction);
      drawScene(wasm, aiCanvas, arms, bounds, aiWorld, tickFraction);
    }
    updatePanelMetrics(fixedRefs, fixedWorld);
    updatePanelMetrics(aiRefs, aiWorld);
    drawDelayChart(chartCanvas, delayHistory);
  }

  let paused = false;

  function resetBothWorlds(): void {
    currentScenario = Number(scenarioSelect.value) || 0;
    currentSeed = Math.max(1, Math.floor(Number(seedInput.value) || 100000));
    seedInput.value = String(currentSeed);

    fixedWorld.reset(currentSeed, currentScenario);
    aiWorld.reset(currentSeed, currentScenario);
    applyFrozenFixedGreens(currentScenario);
    updateOverloadNote();

    delayHistory = [{ t: 0, fixedDelay: 0, aiDelay: 0 }];
    lastSampleTime = 0;
    accumulator = 0;
    renderAll();
  }

  let speedMultiplier = Number(speedSlider.value) || 2;
  speedValueEl.textContent = `${speedMultiplier.toFixed(1)}x`;

  scenarioSelect.addEventListener("change", resetBothWorlds);
  seedInput.addEventListener("change", resetBothWorlds);
  resetBtn.addEventListener("click", resetBothWorlds);

  randomSeedBtn.addEventListener("click", () => {
    seedInput.value = String(Math.floor(1 + Math.random() * 999999));
    resetBothWorlds();
  });

  speedSlider.addEventListener("input", () => {
    speedMultiplier = Number(speedSlider.value);
    speedValueEl.textContent = `${speedMultiplier.toFixed(1)}x`;
  });

  viewToggleBtn.addEventListener("click", () => {
    if (is3DMode) {
      disable3DAndDispose();
    } else {
      enable3DOrFallback();
    }
    renderAll();
  });

  cameraPresetSelect.addEventListener("change", () => {
    const preset = cameraPresetSelect.value as CameraPreset;
    fixedScene3D?.setCameraPreset(preset);
    aiScene3D?.setCameraPreset(preset);
    renderAll();
  });

  syncCamerasCheckbox.addEventListener("change", () => {
    if (syncCamerasCheckbox.checked && fixedScene3D && aiScene3D) {
      aiScene3D.setCameraState(fixedScene3D.getCameraState());
    }
  });

  playPauseBtn.addEventListener("click", () => {
    paused = !paused;
    playPauseBtn.textContent = paused ? "Play" : "Pause";
    renderAll();
  });

  modelSelect.addEventListener("change", async () => {
    const bytes = await loadPolicyBytes(modelSelect.value);
    if (!aiWorld.set_policy(bytes)) {
      throw new Error(`Invalid policy binary: ${modelSelect.value}`);
    }
    resetBothWorlds();
  });

  window.addEventListener("resize", () => {
    fixedScene3D?.resize();
    aiScene3D?.resize();
    renderAll();
  });

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && is3DMode) {
      renderAll();
    }
  });

  resetBothWorlds();

  let lastTimestamp: number | null = null;
  function frame(timestamp: number): void {
    if (lastTimestamp === null) {
      lastTimestamp = timestamp;
    }
    const rawDt = Math.min(0.25, Math.max(0, (timestamp - lastTimestamp) / 1000));
    lastTimestamp = timestamp;

    if (!paused && !(is3DMode && document.hidden)) {
      accumulator += rawDt * speedMultiplier;
      let steps = 0;
      while (accumulator >= FIXED_DT && steps < MAX_STEPS_PER_FRAME) {
        fixedWorld.step();
        aiWorld.step();
        accumulator -= FIXED_DT;
        steps++;

        const t = fixedWorld.time();
        if (t - lastSampleTime >= CHART_SAMPLE_INTERVAL_S - 1e-6) {
          delayHistory.push({
            t,
            fixedDelay: fixedWorld.avg_delay(),
            aiDelay: aiWorld.avg_delay(),
          });
          lastSampleTime = t;
        }
      }
      if (steps === MAX_STEPS_PER_FRAME) {
        accumulator = Math.min(accumulator, FIXED_DT);
      }
      renderAll();
    } else if (is3DMode && !document.hidden) {
      // Allow interactive OrbitControls / Cinematic camera rendering even while simulation is paused.
      const tickFraction = accumulator / FIXED_DT;
      fixedScene3D?.update(
        readCarsView(wasm, fixedWorld),
        readSignalColors(fixedWorld, arms.length),
        tickFraction
      );
      aiScene3D?.update(
        readCarsView(wasm, aiWorld),
        readSignalColors(aiWorld, arms.length),
        tickFraction
      );
    }

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}

run();
