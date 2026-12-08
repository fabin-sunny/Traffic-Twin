// Browser entry point loading arms.json and sim-core WASM, stepping World with signals, and rendering on canvas.
import init, { type InitOutput, World } from "../../sim-core/pkg/sim_core.js";

const FIXED_DT = 0.1;
const MAX_STEPS_PER_FRAME = 20;
const CAR_LENGTH_M = 4.5;
const CAR_WIDTH_M = 2.1;
const ROAD_WIDTH_M = 7.0;
const WORLD_SEED = 42;

interface Point2D {
  x: number;
  y: number;
}

interface RawArm {
  id: string;
  label: string;
  road_name: string;
  length: number;
  phase: number;
  polyline: Point2D[];
}

interface ArmsFile {
  arms: RawArm[];
}

interface PreparedArm extends RawArm {
  cumulativeLengths: number[];
  totalLength: number;
}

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

interface SampledPoint {
  x: number;
  y: number;
  dx: number;
  dy: number;
}

// Fetches /arms.json and precomputes cumulative arc lengths along each arm's polyline.
// Precomputing arc lengths once at startup makes per-frame car placement O(segments) without sqrt churn.
async function loadArms(): Promise<PreparedArm[]> {
  const response = await fetch("/arms.json");
  if (!response.ok) {
    throw new Error(`Failed to load /arms.json: ${response.status}`);
  }
  const data = (await response.json()) as ArmsFile;

  return data.arms.map((arm) => {
    const cumulativeLengths = [0];
    let total = 0;
    for (let i = 1; i < arm.polyline.length; i++) {
      const p0 = arm.polyline[i - 1];
      const p1 = arm.polyline[i];
      total += Math.hypot(p1.x - p0.x, p1.y - p0.y);
      cumulativeLengths.push(total);
    }
    return {
      ...arm,
      cumulativeLengths,
      totalLength: total,
    };
  });
}

// Computes the min/max world bounding box in meters across all arm polylines.
// Used to fit the entire junction cleanly inside the browser window with equal aspect scaling.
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

// Builds an equal-aspect world-to-screen transform centered inside the canvas with padding.
// Keeps x and y scales identical so road curves and angles are never stretched on wide/tall screens.
function buildTransform(bounds: Bounds, width: number, height: number): ViewTransform {
  const padding = 56;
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

// Converts a world coordinate in meters to canvas pixels, flipping the Y-axis.
// UTM +Y points North (up), whereas HTML5 Canvas +Y points down.
function worldToScreen(x: number, y: number, transform: ViewTransform): Point2D {
  return {
    x: transform.halfWidth + (x - transform.centerX) * transform.scale,
    y: transform.halfHeight - (y - transform.centerY) * transform.scale,
  };
}

// Finds (x, y) and unit travel direction (dx, dy) at `distanceM` meters along an arm's polyline.
// Uses arc-length interpolation so cars follow curved roads smoothly at their exact simulated distance.
function sampleArmAt(arm: PreparedArm, distanceM: number): SampledPoint {
  const pts = arm.polyline;
  const cum = arm.cumulativeLengths;
  const clamped = Math.max(0, Math.min(distanceM, arm.totalLength));

  for (let i = 0; i < pts.length - 1; i++) {
    const startDist = cum[i];
    const endDist = cum[i + 1];
    if (clamped <= endDist || i === pts.length - 2) {
      const segLen = Math.max(1e-6, endDist - startDist);
      const t = Math.max(0, Math.min(1, (clamped - startDist) / segLen));
      const p0 = pts[i];
      const p1 = pts[i + 1];
      const segDx = p1.x - p0.x;
      const segDy = p1.y - p0.y;
      const norm = Math.hypot(segDx, segDy) || 1;
      return {
        x: p0.x + t * segDx,
        y: p0.y + t * segDy,
        dx: segDx / norm,
        dy: segDy / norm,
      };
    }
  }

  return { x: pts[0].x, y: pts[0].y, dx: 1, dy: 0 };
}

// Maps Rust signal color code (0 = Green, 1 = Yellow, 2 = Red) to a CSS hex color.
// Keeps traffic light indicator colors consistent and high-contrast against gray roads.
function signalColorHex(code: number): string {
  if (code === 0) return "#22c55e";
  if (code === 1) return "#facc15";
  return "#ef4444";
}

// Resizes the canvas backing buffer to match the full window and devicePixelRatio.
// Keeps lines, signal dots, and rotated car rectangles crisp on high-DPI displays.
function resizeCanvas(
  canvas: HTMLCanvasElement,
  ctx: CanvasRenderingContext2D
): { width: number; height: number } {
  const dpr = window.devicePixelRatio || 1;
  const width = window.innerWidth;
  const height = window.innerHeight;
  canvas.width = Math.floor(width * dpr);
  canvas.height = Math.floor(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { width, height };
}

// Creates a fresh Float32Array view over WASM linear memory for the current frame's car buffer.
// Recreated every frame because Rust allocations (like Vec growth) can trigger WASM memory.grow(),
// which detaches the previous ArrayBuffer and invalidates old views, and buffer_ptr/len can change.
function readCarsView(wasm: InitOutput, world: World): Float32Array {
  const ptr = world.buffer_ptr();
  const len = world.buffer_len();
  return new Float32Array(wasm.memory.buffer, ptr, len);
}

// Draws gray road arms, stop lines with colored traffic-light dots, and rotated car rectangles.
// Offsets each light dot slightly back along its approach curb so all four lights remain distinct near (0, 0).
function drawScene(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  arms: PreparedArm[],
  world: World,
  carsView: Float32Array,
  transform: ViewTransform
): void {
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(0, 0, width, height);

  // Draw road arms as thick gray polylines.
  ctx.strokeStyle = "#64748b";
  ctx.lineWidth = Math.max(6, ROAD_WIDTH_M * transform.scale);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  for (const arm of arms) {
    ctx.beginPath();
    arm.polyline.forEach((pt, idx) => {
      const screen = worldToScreen(pt.x, pt.y, transform);
      if (idx === 0) {
        ctx.moveTo(screen.x, screen.y);
      } else {
        ctx.lineTo(screen.x, screen.y);
      }
    });
    ctx.stroke();
  }

  // Draw each arm's stop line and a colored traffic-light dot at its stop line.
  const stopHalfWidth = ROAD_WIDTH_M * 0.65;
  const lightRadiusPx = Math.max(5, 3.2 * transform.scale);

  for (let armIdx = 0; armIdx < arms.length; armIdx++) {
    const stopDist = world.stop_line(armIdx);
    const sample = sampleArmAt(arms[armIdx], stopDist);
    const nx = -sample.dy * stopHalfWidth;
    const ny = sample.dx * stopHalfWidth;
    const pA = worldToScreen(sample.x - nx, sample.y - ny, transform);
    const pB = worldToScreen(sample.x + nx, sample.y + ny, transform);

    const lightColor = signalColorHex(world.arm_signal_color(armIdx));
    ctx.strokeStyle = lightColor;
    ctx.lineWidth = Math.max(2.5, 1.5 * transform.scale);
    ctx.lineCap = "butt";
    ctx.beginPath();
    ctx.moveTo(pA.x, pA.y);
    ctx.lineTo(pB.x, pB.y);
    ctx.stroke();

    // Place the colored signal dot just beside the stop line on the incoming curb so lights don't overlap.
    const approachSample = sampleArmAt(arms[armIdx], Math.max(0, stopDist - 7.5));
    const curbX = approachSample.x - approachSample.dy * (ROAD_WIDTH_M * 0.85);
    const curbY = approachSample.y + approachSample.dx * (ROAD_WIDTH_M * 0.85);
    const dotScreen = worldToScreen(curbX, curbY, transform);

    ctx.beginPath();
    ctx.arc(dotScreen.x, dotScreen.y, lightRadiusPx, 0, Math.PI * 2);
    ctx.fillStyle = lightColor;
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "#0f172a";
    ctx.stroke();
  }

  // Draw each car as a small rotated rectangle anchored at its front bumper along the road.
  const carLenPx = Math.max(6, CAR_LENGTH_M * transform.scale);
  const carWidthPx = Math.max(3, CAR_WIDTH_M * transform.scale);

  for (let i = 0; i + 2 < carsView.length; i += 3) {
    const armIdx = carsView[i] | 0;
    const posM = carsView[i + 1];
    const speedMps = carsView[i + 2];
    const arm = arms[armIdx];
    if (!arm) continue;

    const sample = sampleArmAt(arm, posM);
    const screen = worldToScreen(sample.x, sample.y, transform);
    // Flip dy when computing canvas rotation because screen Y increases downward.
    const angle = Math.atan2(-sample.dy, sample.dx);

    ctx.save();
    ctx.translate(screen.x, screen.y);
    ctx.rotate(angle);
    ctx.fillStyle = speedMps < 0.5 ? "#f59e0b" : "#2563eb";
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 1;
    // Draw from -carLenPx to 0 so the car's front edge matches `posM`.
    ctx.fillRect(-carLenPx, -carWidthPx / 2, carLenPx, carWidthPx);
    ctx.strokeRect(-carLenPx, -carWidthPx / 2, carLenPx, carWidthPx);
    ctx.restore();
  }
}

// Updates the HUD overlay with simulated time, signal phase, active cars, queue, delay, and throughput.
// Keeps DOM updates lightweight and separate from canvas rendering.
function updateHud(
  timeEl: HTMLElement,
  signalEl: HTMLElement,
  countEl: HTMLElement,
  queueEl: HTMLElement,
  delayEl: HTMLElement,
  throughputEl: HTMLElement,
  world: World
): void {
  timeEl.textContent = `${world.time().toFixed(1)} s`;
  signalEl.textContent = world.phase_state_label();
  countEl.textContent = String(world.car_count());
  queueEl.textContent = String(world.queue_length());
  delayEl.textContent = `${world.avg_delay().toFixed(1)} s`;
  throughputEl.textContent = String(world.throughput());
}

// Initializes WASM, loads junction geometry, wires UI controls, and runs the fixed-step animation loop.
// Uses a time accumulator with a per-frame step cap so simulation speed stays steady without freezing.
async function run(): Promise<void> {
  const canvas = document.getElementById("sim-canvas") as HTMLCanvasElement;
  const ctx = canvas.getContext("2d");
  const timeEl = document.getElementById("sim-time") as HTMLElement;
  const signalEl = document.getElementById("signal-state") as HTMLElement;
  const countEl = document.getElementById("car-count") as HTMLElement;
  const queueEl = document.getElementById("queue-length") as HTMLElement;
  const delayEl = document.getElementById("avg-delay") as HTMLElement;
  const throughputEl = document.getElementById("throughput") as HTMLElement;
  const scenarioSelect = document.getElementById("scenario-select") as HTMLSelectElement;
  const greenSlider = document.getElementById("green-slider") as HTMLInputElement;
  const greenValueEl = document.getElementById("green-value") as HTMLElement;
  const speedSlider = document.getElementById("speed-slider") as HTMLInputElement;
  const speedValueEl = document.getElementById("speed-value") as HTMLElement;

  if (!ctx) {
    throw new Error("2D canvas context unavailable");
  }

  const [wasm, arms] = await Promise.all([init(), loadArms()]);
  const armLengths = new Float64Array(arms.map((arm) => arm.length));
  const armPhases = new Uint32Array(arms.map((arm) => arm.phase));
  const world = new World(WORLD_SEED, armLengths, armPhases);
  const bounds = computeBounds(arms);

  let viewport = resizeCanvas(canvas, ctx);
  let transform = buildTransform(bounds, viewport.width, viewport.height);

  window.addEventListener("resize", () => {
    viewport = resizeCanvas(canvas, ctx);
    transform = buildTransform(bounds, viewport.width, viewport.height);
  });

  scenarioSelect.addEventListener("change", () => {
    world.set_scenario(Number(scenarioSelect.value));
  });

  greenSlider.addEventListener("input", () => {
    const greenSec = Number(greenSlider.value);
    greenValueEl.textContent = `${greenSec} s`;
    world.set_green_duration(greenSec);
  });

  let speedMultiplier = Number(speedSlider.value) || 1;
  speedSlider.addEventListener("input", () => {
    speedMultiplier = Number(speedSlider.value);
    speedValueEl.textContent = `${speedMultiplier.toFixed(1)}x`;
  });

  let accumulator = 0;
  let lastTimestamp: number | null = null;

  // Advances fixed 0.1 s ticks from accumulated frame time and redraws the canvas on every frame.
  // Capping steps per frame prevents a spiral of death when returning from a background tab or at 20x.
  function frame(timestamp: number): void {
    if (lastTimestamp === null) {
      lastTimestamp = timestamp;
    }
    const rawDt = Math.min(0.25, Math.max(0, (timestamp - lastTimestamp) / 1000));
    lastTimestamp = timestamp;

    accumulator += rawDt * speedMultiplier;
    let steps = 0;
    while (accumulator >= FIXED_DT && steps < MAX_STEPS_PER_FRAME) {
      world.step();
      accumulator -= FIXED_DT;
      steps++;
    }
    if (steps === MAX_STEPS_PER_FRAME) {
      accumulator = Math.min(accumulator, FIXED_DT);
    }

    const carsView = readCarsView(wasm, world);
    drawScene(ctx!, viewport.width, viewport.height, arms, world, carsView, transform);
    updateHud(timeEl, signalEl, countEl, queueEl, delayEl, throughputEl, world);

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}

run();
