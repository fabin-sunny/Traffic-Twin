import * as T from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { sampleArmAt, type PreparedArm } from "./arms";
import { STOP_SETBACK } from "./trafficView";

const stone = 0xb1a894,
  iron = 0x465254,
  paint = 0xe7e4cd;
const facades = [0xf3ddad, 0xa9c2b5, 0xd5a784, 0xe2c7aa, 0xa4bac1, 0xe1b88e];
const names = [
  "KALADY  STORES",
  "MALABAR  TEA",
  "KERALA  BAKERY",
  "MC  HARDWARE",
  "SPICE  MARKET",
  "RIVER  CAFE",
  "METRO  TEXTILES",
  "COCHIN  TRADERS",
];
const awnings = [0x316958, 0x9c513a, 0x247177, 0x986f35, 0x6b7875];

function noise(seed: number) {
  let n = seed;
  return () => {
    n = (Math.imul(n, 1664525) + 1013904223) >>> 0;
    return n / 4294967296;
  };
}

function texture(width: number, height: number, draw: (ctx: CanvasRenderingContext2D) => void) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  draw(canvas.getContext("2d")!);
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 4;
  return map;
}

export function buildDistrict(scene: T.Scene, arms: PreparedArm[]) {
  const rand = noise(39);
  const batches = new Map<T.Material, T.BufferGeometry[]>();
  const plaster = texture(128, 128, (ctx) => {
    ctx.fillStyle = "#faf9f5";
    ctx.fillRect(0, 0, 128, 128);
    for (let i = 0; i < 4500; i++) {
      ctx.fillStyle = "rgba(64,58,43,.08)";
      ctx.fillRect(rand() * 128, rand() * 128, 1, 1 + rand() * 2);
    }
  });
  const flat = new T.MeshLambertMaterial({ vertexColors: true, side: T.DoubleSide, map: plaster });
  const unit = new T.BoxGeometry();
  const column = new T.CylinderGeometry(0.5, 0.55, 1, 9);
  const tank = new T.CylinderGeometry(0.5, 0.47, 1, 12);
  const leafColor = new T.Color();
  const dummy = new T.Object3D();
  const unroll = (g: T.BufferGeometry) => (g.index ? g.toNonIndexed() : g.clone());
  // Bake the static streetscape into a handful of draw calls for each camera.
  function piece(
    g: T.BufferGeometry,
    material: T.Material,
    x: number,
    y: number,
    z: number,
    w: number,
    h: number,
    d: number,
    yaw = 0,
    color?: number,
    roll = 0,
  ) {
    const copy = unroll(g);
    dummy.position.set(x, y, z);
    dummy.rotation.set(0, yaw, roll, "YXZ");
    dummy.scale.set(w, h, d);
    dummy.updateMatrix();
    copy.applyMatrix4(dummy.matrix);
    if (color !== undefined) {
      leafColor.setHex(color);
      const colors = new Float32Array(copy.attributes.position.count * 3);
      for (let i = 0; i < colors.length; i += 3) leafColor.toArray(colors, i);
      copy.setAttribute("color", new T.BufferAttribute(colors, 3));
    }
    if (!batches.has(material)) batches.set(material, []);
    batches.get(material)!.push(copy);
  }
  function box(x: number, y: number, z: number, w: number, h: number, d: number, col: number, yaw = 0) {
    piece(unit, flat, x, y, z, w, h, d, yaw, col);
  }
  const roadTex = texture(256, 256, (ctx) => {
    ctx.fillStyle = "#41494c";
    ctx.fillRect(0, 0, 256, 256);
    for (let n = 0; n < 27000; n++) {
      const c = rand() > 0.5 ? 220 : 8;
      ctx.fillStyle = "rgba(" + c + "," + c + "," + c + ",.11)";
      ctx.fillRect(rand() * 256, rand() * 256, 1 + rand(), 1);
    }
  });
  roadTex.wrapS = roadTex.wrapT = T.RepeatWrapping;
  const road = new T.MeshLambertMaterial({ map: roadTex, side: T.DoubleSide });
  const groundTex = texture(128, 128, (ctx) => {
    ctx.fillStyle = "#82916e";
    ctx.fillRect(0, 0, 128, 128);
    for (let i = 0; i < 4000; i++) {
      ctx.fillStyle = rand() < 0.5 ? "#798565" : "#8a9877";
      ctx.fillRect(rand() * 128, rand() * 128, 1 + rand() * 2, 1);
    }
  });
  groundTex.wrapS = groundTex.wrapT = T.RepeatWrapping;
  groundTex.repeat.set(160, 160);
  const ground = new T.Mesh(
    new T.PlaneGeometry(1400, 1400),
    new T.MeshLambertMaterial({ map: groundTex }),
  );
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

  function ribbon(
    arm: PreparedArm,
    left: number,
    right: number,
    end: number,
    height: number,
    mat: T.Material,
    col?: number,
  ) {
    const pos: number[] = [],
      uv: number[] = [];
    const previous = new T.Vector3(),
      prevRight = new T.Vector3();
    const steps = Math.ceil(end / 2);
    for (let i = 0; i <= steps; i++) {
      const dist = (end * i) / steps,
        p = sampleArmAt(arm, dist);
      const a = sampleArmAt(arm, dist - 1),
        b = sampleArmAt(arm, dist + 1);
      const norm = Math.hypot(b.x - a.x, b.y - a.y) || 1,
        nx = -(b.y - a.y) / norm,
        nz = -(b.x - a.x) / norm;
      const l = new T.Vector3(p.x + nx * left, height, -p.y + nz * left),
        r = new T.Vector3(p.x + nx * right, height, -p.y + nz * right);
      if (i) {
        for (const v of [previous, prevRight, l, prevRight, r, l]) {
          pos.push(v.x, v.y, v.z);
          uv.push(v.x / 4, v.z / 4);
        }
      }
      previous.copy(l);
      prevRight.copy(r);
    }
    const geo = new T.BufferGeometry();
    geo.setAttribute("position", new T.Float32BufferAttribute(pos, 3));
    geo.setAttribute("uv", new T.Float32BufferAttribute(uv, 2));
    geo.computeVertexNormals();
    piece(geo, mat, 0, 0, 0, 1, 1, 1, 0, col);
    geo.dispose();
  }

  const apronCorners: T.Vector2[] = [];
  for (const arm of arms) {
    const p = sampleArmAt(arm, arm.totalLength - 8.2);
    for (const offset of [-4.45, 4.45])
      apronCorners.push(new T.Vector2(p.x - p.dy * offset, p.y + p.dx * offset));
  }
  apronCorners.sort((a, b) => Math.atan2(a.y, a.x) - Math.atan2(b.y, b.x));
  const apron = new T.ShapeGeometry(new T.Shape(apronCorners));
  const uv = apron.getAttribute("uv");
  for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) / 4, -uv.getY(i) / 4);
  apron.rotateX(-Math.PI / 2);
  piece(apron, road, 0, 0.041, 0, 1, 1, 1);
  apron.dispose();

  const signPlane = new T.PlaneGeometry();
  const signs = names.map((name, i) => {
    const map = texture(512, 80, (ctx) => {
      ctx.fillStyle = ["#205142", "#6e392d", "#365868", "#805532"][i % 4];
      ctx.fillRect(0, 0, 512, 80);
      ctx.fillStyle = "#f2cc81";
      ctx.fillRect(6, 5, 500, 2);
      ctx.fillRect(6, 73, 500, 2);
      ctx.fillStyle = "#fff1c9";
      ctx.textAlign = "center";
      ctx.font = "bold 38px sans-serif";
      ctx.fillText(name, 256, 55, 485);
    });
    return new T.MeshLambertMaterial({ map, side: T.DoubleSide });
  });

  function shop(
    x: number,
    z: number,
    yaw: number,
    idx: number,
    w: number,
    depth: number,
    floors: number,
  ) {
    const cs = Math.cos(yaw),
      sn = Math.sin(yaw);
    const local = (lx: number, lz: number) => [x + cs * lx + sn * lz, z - sn * lx + cs * lz];
    const part = (
      lx: number,
      h: number,
      lz: number,
      ww: number,
      hh: number,
      dd: number,
      col: number,
    ) => {
      const [px, pz] = local(lx, lz);
      box(px, h, pz, ww, hh, dd, col, yaw);
    };
    const wall = facades[idx % facades.length],
      accent = awnings[idx % awnings.length],
      height = 3.3 * floors;
    const front = depth / 2;
    part(0, 0.045, 1.1, w + 2.2, 0.08, depth + 5.6, 0xb0a895);
    part(0, height / 2, 0, w, height, depth, wall);
    part(0, 0.16, front + 0.5, w + 0.65, 0.3, 1.8, stone);
    for (let bay = 0; bay < 3; bay++) {
      const bx = ((bay - 1) * w) / 3.15;
      part(bx, 1.36, front + 0.035, w / 3.8, 2.35, 0.09, bay === 1 ? 0x393e38 : 0x5f6d68);
      if ((idx + bay) % 3 === 0) {
        for (let slat = 0; slat < 11; slat++)
          part(bx, 0.4 + slat * 0.19, front + 0.1, w / 3.8, 0.035, 0.045, 0x939c9b);
      } else {
        const [gx, gz] = local(bx, front + 0.11);
        piece(signPlane, glazing, gx, 1.45, gz, w / 3.9, 2.05, 1, yaw);
        part(bx, 1.2, front + 0.14, 0.065, 2, 0.05, 0xd9d6bf);
      }
      const [wx, wz] = local(bx, -front - 0.06);
      piece(signPlane, glazing, wx, 1.8, wz, w / 5, 1.15, 1, yaw + Math.PI);
    }
    part(0, 2.78, front + 0.7, w + 0.45, 0.14, 1.8, accent);
    part(0, 2.59, front + 1.55, w + 0.45, 0.29, 0.12, accent);
    for (let i = 0; i < 2; i++) part((i - 0.5) * (w - 0.4), 1.4, front + 1.45, 0.09, 2.8, 0.09, iron);
    const [sx, sz] = local(0, front + 0.13);
    piece(signPlane, signs[idx % signs.length], sx, 3.14, sz, w * 0.91, 0.58, 1, yaw);
    for (let f = 1; f < floors; f++) {
      part(0, f * 3.3 + 0.1, 0, w + 0.38, 0.2, depth + 0.38, 0xc8bba2);
      for (let win = 0; win < 3; win++) {
        const wx = ((win - 1) * w) / 3.4,
          wy = f * 3.3 + 1.5;
        part(wx, wy, front + 0.045, w / 5, 1.52, 0.12, 0x455959);
        const [gx, gz] = local(wx, front + 0.13);
        piece(signPlane, glazing, gx, wy, gz, w / 5, 1.48, 1, yaw);
        part(wx, wy, front + 0.15, 0.07, 1.52, 0.07, stone);
        part(wx, wy + 0.83, front + 0.22, w / 5 + 0.35, 0.12, 0.75, stone);
        part(wx, wy - 0.45, -front - 0.04, w / 5, 1.2, 0.12, 0x596768);
      }
      for (const side of [-1, 1])
        for (let k = 0; k < 2; k++)
          part(side * (w / 2 + 0.02), f * 3.3 + 1.5, (k - 0.5) * depth * 0.5, 0.1, 1.35, 1, 0x536568);
    }
    if (floors >= 2 && idx % 2 === 0) {
      part(0, 3.52, front + 0.56, w * 0.85, 0.19, 1.45, 0xe0d3b6);
      part(0, 4.34, front + 1.21, w * 0.85, 0.08, 0.08, iron);
      for (let r = 0; r < 12; r++)
        part((r / 11 - 0.5) * w * 0.84, 3.92, front + 1.21, 0.055, 0.79, 0.055, iron);
    }
    part(0, height + 0.08, 0, w + 0.4, 0.2, depth + 0.4, 0xd5c8b1);
    part(0, height + 0.2, 0, w - 0.4, 0.12, depth - 0.4, 0xa99d87);
    for (const side of [-1, 1]) {
      part(0, height + 0.38, side * front, w, 0.45, 0.16, wall);
      part((side * w) / 2, height + 0.38, 0, 0.16, 0.45, depth, wall);
    }
    const [tx, tz] = local(-w * 0.26, -depth * 0.24);
    piece(tank, flat, tx, height + 0.95, tz, 1.5, 1.55, 1.5, yaw, 0x474d48);
    for (let r = 0; r < 3; r++)
      piece(tank, flat, tx, height + 0.4 + r * 0.43, tz, 1.57, 0.075, 1.57, yaw, 0x5e645b);
    part(w * 0.24, height + 0.61, -depth * 0.22, 2, 0.92, 1.4, 0xbcb8a6);
  }

  const glass = texture(256, 128, (ctx) => {
    const grad = ctx.createLinearGradient(0, 0, 60, 128);
    grad.addColorStop(0, "#acc5c4");
    grad.addColorStop(0.4, "#648386");
    grad.addColorStop(1, "#2f4a4d");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 256, 128);
    ctx.fillStyle = "#94a598";
    ctx.beginPath();
    ctx.moveTo(0, 20);
    ctx.lineTo(180, 115);
    ctx.lineTo(256, 87);
    ctx.lineTo(256, 128);
    ctx.lineTo(0, 128);
    ctx.fill();
    ctx.fillStyle = "#36484b";
    for (let i = 0; i < 4; i++) ctx.fillRect(i * 80, 0, 3, 128);
    ctx.fillRect(0, 39, 256, 4);
  });
  const glazing = new T.MeshLambertMaterial({ map: glass, side: T.DoubleSide });
  // Fronds are built from individual paired leaflets with a drooping midrib.
  const palmPos: number[] = [],
    palmCols: number[] = [];
  const greens = [0x466334, 0x547438, 0x668546, 0x78934d, 0x456a3e];
  function triangle(a: T.Vector3, b: T.Vector3, c: T.Vector3, col: number) {
    const tint = new T.Color(col);
    for (const v of [a, b, c]) {
      palmPos.push(v.x, v.y, v.z);
      palmCols.push(tint.r, tint.g, tint.b);
    }
  }
  function palm(x: number, z: number, height: number) {
    const lean = 0.75;
    for (let i = 0; i < 7; i++) {
      const t = (i + 0.5) / 7;
      piece(
        column,
        flat,
        x + lean * t * t,
        height * t,
        z,
        0.43 - 0.16 * t,
        height / 7 + 0.09,
        0.43 - 0.16 * t,
        0,
        i % 2 ? 0x817965 : 0x978a70,
        (-lean * 2 * t) / height,
      );
    }
    const crown = new T.Vector3(x + lean, height, z);
    const spin = rand() * Math.PI;
    for (let f = 0; f < 14; f++) {
      const az = spin + f * 2.39996,
        len = ((f < 8 ? 4.1 : 2.7) * height) / 8.5,
        up = f < 8 ? 1.4 : 2.4;
      const forward = new T.Vector3(Math.cos(az), 0, Math.sin(az)),
        side = new T.Vector3(-forward.z, 0, forward.x);
      const point = (t: number) =>
        crown
          .clone()
          .addScaledVector(forward, t * len)
          .add(new T.Vector3(0, up * Math.sin(t * Math.PI) - t * t * 1.2, 0));
      for (let k = 0; k < 14; k++) {
        const t = k / 14,
          base = point(t),
          next = point((k + 1) / 14);
        for (const s of [-1, 1]) {
          const tip = next
            .clone()
            .addScaledVector(side, s * (0.15 + 0.65 * Math.sin(Math.PI * t)))
            .addScaledVector(forward, 0.25);
          tip.y -= 0.3 + 0.22 * t;
          triangle(base, next, tip, greens[(f + (s + 1) / 2) % greens.length]);
        }
      }
    }
  }
  const signalLenses: T.MeshBasicMaterial[][] = [];
  const bulb = new T.SphereGeometry(0.185, 12, 8);
  const polesAway: T.Vector2[] = [];
  const reserved: { x: number; z: number; radius: number }[] = [];
  function clearSite(x: number, z: number, radius: number, which?: PreparedArm) {
    if (reserved.some((s) => Math.hypot(s.x - x, s.z - z) < s.radius + radius + 0.5)) return false;
    return arms.every(
      (a) =>
        a === which ||
        a.polyline.slice(1).every((b, i) => {
          const p = a.polyline[i],
            dx = b.x - p.x,
            dy = b.y - p.y;
          const t = T.MathUtils.clamp(((x - p.x) * dx + (-z - p.y) * dy) / (dx * dx + dy * dy), 0, 1);
          return Math.hypot(p.x + t * dx - x, p.y + t * dy + z) > radius + 6.1;
        }),
    );
  }
  arms.forEach((arm, idx) => {
    const end = arm.totalLength;
    ribbon(arm, -4.45, 4.45, end, 0.036, road);
    for (const s of [-1, 1]) {
      ribbon(arm, s * 4.46, s * 6.45, end - 8, 0.125, flat, 0xb7ac96);
      ribbon(arm, s * 4.05, s * 4.16, end - 10, 0.055, flat, paint);
    }
    const at = (back: number, offset: number) => {
      const p = sampleArmAt(arm, end - back);
      return { x: p.x - p.dy * offset, z: -(p.y + p.dx * offset), yaw: Math.atan2(p.dy, p.dx) };
    };
    function stripe(back: number, offset: number, l: number, w: number, col: number, y = 0.062) {
      const p = at(back, offset);
      box(p.x, y, p.z, l, 0.018, w, col, p.yaw);
    }
    for (let back = 16; back < end - 2; back += 6) stripe(back, 0, 3, 0.12, paint);
    stripe(STOP_SETBACK, 2.1, 0.35, 3.85, paint);
    for (let s = -3.5; s < 4; s += 0.91) stripe(8.1, s, 2.6, 0.47, 0xe8e2cb);
    for (let back = 23; back < end - 2; back += 48) {
      for (const side of [-1, 1]) {
        stripe(back, 2.05 * side, 2.7, 0.16, paint);
        for (const wing of [-1, 1]) {
          const p = at(back - 1.42 * side, 2.05 * side + wing * 0.24);
          box(p.x, 0.068, p.z, 1, 0.018, 0.16, paint, p.yaw - side * wing * 0.52);
        }
      }
    }
    for (let back = 10; back < Math.min(end - 2, 150); back += 1.5) {
      for (const side of [-1, 1]) {
        const p = at(back, 4.55 * side);
        box(
          p.x,
          0.14,
          p.z,
          1.48,
          0.25,
          0.23,
          Math.round((back - 10) / 1.5) % 2 ? 0xa69c86 : 0x515651,
          p.yaw,
        );
      }
    }
    const pole = at(STOP_SETBACK - 0.7, 4.92);
    piece(column, flat, pole.x, 2.45, pole.z, 0.18, 4.9, 0.18, 0, iron);
    for (let n = 0; n < 4; n++)
      piece(column, flat, pole.x, 0.3 + n * 0.42, pole.z, 0.21, 0.19, 0.21, 0, 0xdfae47);
    const p = at(STOP_SETBACK - 0.7, 3.3);
    box(p.x, 4.86, p.z, 0.13, 0.14, 3.35, iron, p.yaw);
    const head = at(STOP_SETBACK - 0.7, 1.84);
    box(head.x, 4.33, head.z, 0.41, 1.66, 0.66, 0x252e30, head.yaw);
    const front = at(STOP_SETBACK - 0.44, 1.84);
    const lenses: T.MeshBasicMaterial[] = [];
    for (let j = 0; j < 3; j++) {
      const mat = new T.MeshBasicMaterial();
      const light = new T.Mesh(bulb, mat);
      light.position.set(front.x, 3.86 + j * 0.47, front.z);
      scene.add(light);
      lenses.push(mat);
      const hood = at(STOP_SETBACK - 0.39, 1.84);
      box(hood.x, 4.08 + j * 0.47, hood.z, 0.58, 0.07, 0.56, 0x25312f, head.yaw);
    }
    signalLenses.push(lenses);
    let lastUtility: T.Vector3 | undefined;
    const wirePoints: T.Vector3[] = [];
    for (let back = 15; back < Math.min(end - 5, 159); back += 31) {
      const kerb = at(back, -6.1);
      piece(column, flat, kerb.x, 4.1, kerb.z, 0.22, 8.2, 0.22, 0, 0xa99b81);
      box(kerb.x, 7.9, kerb.z, 0.14, 0.12, 1.72, iron, kerb.yaw);
      const current = new T.Vector3(kerb.x, 8.08, kerb.z);
      if (lastUtility) {
        for (const wire of [-0.62, 0, 0.62]) {
          for (let k = 0; k < 8; k++) {
            for (const t of [k / 8, (k + 1) / 8]) {
              const here = lastUtility.clone().lerp(current, t);
              here.y -= 0.53 * 4 * t * (1 - t);
              here.z += wire * Math.cos(kerb.yaw);
              here.x += wire * Math.sin(kerb.yaw);
              wirePoints.push(here);
            }
          }
        }
      }
      lastUtility = current;
    }
    const wires = new T.LineSegments(
      new T.BufferGeometry().setFromPoints(wirePoints),
      new T.LineBasicMaterial({ color: 0x48473d, transparent: true, opacity: 0.56 }),
    );
    scene.add(wires);
    for (let back = 23; back < Math.min(end - 8, 172); back += 26) {
      const side = Math.round((back - 23) / 26) % 2 ? 1 : -1,
        p = at(back, 5.55 * side),
        top = at(back, 4.5 * side);
      piece(column, flat, p.x, 3.9, p.z, 0.12, 7.8, 0.12, 0, iron);
      box(top.x, 7.76, top.z, 0.09, 0.09, 2.25, iron, p.yaw);
      const lamp = at(back, 3.5 * side);
      box(lamp.x, 7.7, lamp.z, 0.32, 0.17, 0.85, 0xdcdac5, p.yaw);
      polesAway.push(new T.Vector2(p.x, p.z));
    }
    for (let side of [-1, 1]) {
      for (let back = 20 + idx * 2; back < Math.min(end - 7, 163); back += 13 + rand() * 6) {
        const w = 7 + rand() * 5,
          d = 6 + rand() * 3;
        const plot = at(back, side * (8.1 + d / 2 + rand() * 1.7));
        if (clearSite(plot.x, plot.z, Math.hypot(w, d) / 2, arm)) {
          reserved.push({ x: plot.x, z: plot.z, radius: Math.hypot(w, d) / 2 });
          shop(
            plot.x,
            plot.z,
            plot.yaw + (side < 0 ? Math.PI : 0),
            idx + Math.floor(back / 8),
            w,
            d,
            1 + Math.floor(rand() * 2.95),
          );
        }
        const tree = at(back + 7, side * (7.2 + rand() * 1.3));
        if (
          clearSite(tree.x, tree.z, 0.45, arm) &&
          polesAway.every((v) => Math.hypot(v.x - tree.x, v.y - tree.z) > 2)
        )
          palm(tree.x, tree.z, 7.4 + rand() * 3.1);
      }
    }
  });
  // Parked auto-rickshaws and a covered bus stop are static street furniture.
  const standArm = arms.find((a) => a.id === "aluva_kalady_road_sw") ?? arms[0];
  for (const back of [16, 21]) {
    const p = sampleArmAt(standArm, standArm.totalLength - back);
    const heading = Math.atan2(p.dy, p.dx);
    const x = p.x - p.dy * 6.9,
      z = -(p.y + p.dx * 6.9);
    const part = (
      along: number,
      h: number,
      side: number,
      w: number,
      hh: number,
      d: number,
      col: number,
    ) => {
      box(x + p.dx * along + p.dy * side, h, z - p.dy * along + p.dx * side, w, hh, d, col, heading);
    };
    part(0, 0.055, 0, 4.7, 0.08, 2.8, stone);
    part(0, 0.59, 0, 2.45, 0.47, 1.33, 0x282e2d);
    part(-0.95, 1.1, 0, 0.39, 0.67, 1.32, 0xdb9b2e);
    part(-0.42, 1.02, 0, 0.54, 0.28, 1.17, 0x333d3b);
    part(0.58, 1.15, 0, 0.16, 0.73, 1.23, 0x476166);
    part(0.9, 0.8, 0, 0.6, 0.52, 0.85, 0xedb336);
    part(-0.16, 1.77, 0, 2.12, 0.21, 1.46, 0xe4a727);
    for (const side of [-1, 1]) {
      part(-1.04, 1.32, side * 0.6, 0.09, 0.75, 0.09, iron);
      part(0.67, 1.37, side * 0.59, 0.08, 0.68, 0.08, iron);
    }
    for (const [along, side] of [
      [0.98, 0],
      [-0.74, -0.65],
      [-0.74, 0.65],
    ]) {
      const wheel = new T.CylinderGeometry(0.275, 0.275, 0.15, 10).rotateX(Math.PI / 2);
      piece(
        wheel,
        flat,
        x + p.dx * along + p.dy * side,
        0.34,
        z - p.dy * along + p.dx * side,
        1,
        1,
        1,
        heading,
        0x252d2e,
      );
      wheel.dispose();
    }
  }
  const shelterArm = arms.find((a) => a.id === "mc_road_nw") ?? arms[0];
  const shelter = sampleArmAt(shelterArm, shelterArm.totalLength - 24);
  const busYaw = Math.atan2(shelter.dy, shelter.dx);
  const streetPart = (
    along: number,
    height: number,
    across: number,
    w: number,
    h: number,
    d: number,
    col: number,
  ) => {
    box(
      shelter.x + shelter.dx * along - shelter.dy * across,
      height,
      -shelter.y - shelter.dy * along - shelter.dx * across,
      w,
      h,
      d,
      col,
      busYaw,
    );
  };
  streetPart(0, 0.09, 6.35, 5.7, 0.15, 2.25, stone);
  streetPart(0, 2.8, 6.35, 5.8, 0.18, 2.3, 0x3c7566);
  streetPart(0, 2.6, 5.24, 5.8, 0.28, 0.13, 0xc5ad79);
  streetPart(0, 0.69, 6.7, 4.2, 0.15, 0.56, 0x987451);
  for (const side of [-1, 1]) {
    streetPart(side * 2.45, 1.4, 7.06, 0.11, 2.8, 0.11, iron);
    streetPart(side * 2.45, 1.4, 5.46, 0.11, 2.8, 0.11, iron);
    streetPart(side * 1.65, 0.4, 6.72, 0.12, 0.7, 0.3, iron);
  }
  // Back-street plots and tree canopies continue the town beyond the four modelled roads.
  const crown = new T.IcosahedronGeometry(1, 1);
  const cover = [0x476d48, 0x527844, 0x738744, 0x416d51, 0x62844a];
  function grove(x: number, z: number, scale: number) {
    const h = scale * 4.4;
    piece(column, flat, x, h / 2, z, 0.4 * scale, h, 0.42 * scale, 0, 0x756750);
    for (let lob = 0; lob < 7; lob++) {
      const a = lob * 2.4,
        spread = scale * 1.65;
      piece(
        crown,
        flat,
        x + Math.cos(a) * spread,
        h + scale * (0.7 + rand()),
        z + Math.sin(a) * spread,
        scale * (1.9 + rand() * 0.7),
        scale * (1.55 + rand()),
        scale * 2.1,
        a,
        cover[(lob + Math.floor(x * x)) % 5],
      );
    }
  }
  for (let x = -153; x <= 153; x += 9)
    for (let z = -153; z <= 153; z += 9) {
      const px = x + (rand() - 0.5) * 6,
        pz = z + (rand() - 0.5) * 6;
      if (!clearSite(px, pz, 3.1)) continue;
      const r = rand();
      if (r < 0.3) grove(px, pz, 0.7 + rand() * 0.9);
      else if (r < 0.35) palm(px, pz, 8 + rand() * 4);
      else if (r < 0.43 && clearSite(px, pz, 6)) {
        const roof = rand() < 0.4 ? 0xa55e45 : 0xb9aa94,
          yaw = rand() * 0.45;
        const h = 3.1 + Math.floor(rand() * 3) * 2.9;
        box(px, h / 2, pz, 7.5, h, 6.6, facades[Math.floor(rand() * facades.length)], yaw);
        box(px + Math.sin(yaw) * 1.7, h + 0.42, pz + Math.cos(yaw) * 1.7, 8.15, 0.28, 3.85, roof, yaw);
        box(px - Math.sin(yaw) * 1.7, h + 0.56, pz - Math.cos(yaw) * 1.7, 8.15, 0.28, 3.85, roof, yaw);
        for (const sign of [-1, 1])
          for (let j = -1; j <= 1; j++) {
            const lx = j * 2.1,
              lz = sign * 3.35;
            box(
              px + lx * Math.cos(yaw) + lz * Math.sin(yaw),
              h - 1.57,
              pz - lx * Math.sin(yaw) + lz * Math.cos(yaw),
              1.15,
              1.18,
              0.09,
              0x526667,
              yaw,
            );
          }
        reserved.push({ x: px, z: pz, radius: 5.4 });
      }
    }
  crown.dispose();
  // Bilingual roadside destination board beside MC Road.
  const signArm = arms.find((a) => a.id === "mc_road_se") ?? arms[0];
  const p = sampleArmAt(signArm, signArm.totalLength - 15.5);
  const yaw = Math.atan2(p.dy, p.dx) - Math.PI / 2;
  const sx = p.x - p.dy * 6.55,
    sz = -(p.y + p.dx * 6.55);
  const board = texture(512, 192, (ctx) => {
    ctx.fillStyle = "#276545";
    ctx.fillRect(0, 0, 512, 192);
    ctx.strokeStyle = "#f4f4dc";
    ctx.lineWidth = 5;
    ctx.strokeRect(8, 8, 496, 176);
    ctx.fillStyle = "#ffffe8";
    ctx.textAlign = "center";
    ctx.font = "bold 45px sans-serif";
    ctx.fillText("കാലടി", 256, 76);
    ctx.font = "bold 58px sans-serif";
    ctx.fillText("KALADY", 256, 151);
  });
  box(sx, 1.1, sz, 0.105, 2.2, 0.105, iron);
  box(sx, 2.56, sz, 2.9, 1.1, 0.13, 0x647466, yaw);
  piece(
    signPlane,
    new T.MeshLambertMaterial({ map: board }),
    sx + Math.sin(yaw) * 0.076,
    2.56,
    sz + Math.cos(yaw) * 0.076,
    2.9,
    1.1,
    1,
    yaw,
  );
  if (palmPos.length) {
    const geom = new T.BufferGeometry();
    geom.setAttribute("position", new T.Float32BufferAttribute(palmPos, 3));
    geom.setAttribute("color", new T.Float32BufferAttribute(palmCols, 3));
    geom.computeVertexNormals();
    const foliage = new T.Mesh(
      geom,
      new T.MeshLambertMaterial({ vertexColors: true, side: T.DoubleSide }),
    );
    foliage.castShadow = true;
    scene.add(foliage);
  }
  for (const [mat, parts] of batches) {
    const geometry = mergeGeometries(parts)!;
    const mesh = new T.Mesh(geometry, mat);
    mesh.castShadow = mat === flat;
    mesh.receiveShadow = true;
    scene.add(mesh);
    parts.forEach((p) => p.dispose());
  }
  unit.dispose();
  column.dispose();
  tank.dispose();
  signPlane.dispose();
  return signalLenses;
}
