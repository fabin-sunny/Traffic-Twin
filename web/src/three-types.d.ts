// Minimal strict TypeScript declarations for the specific Three.js symbols used by scene3d.ts.
declare module "three" {
  export const DoubleSide: number;
  export const DynamicDrawUsage: number;

  export class Vector3 {
    x: number;
    y: number;
    z: number;
    constructor(x?: number, y?: number, z?: number);
    set(x: number, y: number, z: number): this;
    copy(v: Vector3): this;
  }

  export class Color {
    constructor(color?: number | string);
    setHex(hex: number): this;
  }

  export class Object3D {
    position: Vector3;
    rotation: { x: number; y: number; z: number; set(x: number, y: number, z: number): void };
    scale: Vector3;
    matrix: unknown;
    updateMatrix(): void;
    castShadow: boolean;
    receiveShadow: boolean;
  }

  export class BufferGeometry {
    setAttribute(name: string, attribute: BufferAttribute): this;
    setIndex(index: number[]): this;
    computeVertexNormals(): void;
    dispose(): void;
  }

  export class BufferAttribute {
    needsUpdate: boolean;
    constructor(array: ArrayLike<number>, itemSize: number);
  }

  export class Float32BufferAttribute extends BufferAttribute {
    constructor(array: number[] | Float32Array, itemSize: number);
  }

  export class PlaneGeometry extends BufferGeometry {
    constructor(width?: number, height?: number);
  }

  export class BoxGeometry extends BufferGeometry {
    constructor(width?: number, height?: number, depth?: number);
  }

  export class CylinderGeometry extends BufferGeometry {
    constructor(radiusTop?: number, radiusBottom?: number, height?: number, radialSegments?: number);
  }

  export class SphereGeometry extends BufferGeometry {
    constructor(radius?: number, widthSegments?: number, heightSegments?: number);
  }

  export class Material {
    dispose(): void;
  }

  export class MeshLambertMaterial extends Material {
    color: Color;
    constructor(params?: { color?: number; side?: number });
  }

  export class MeshStandardMaterial extends Material {
    color: Color;
    emissive: Color;
    emissiveIntensity: number;
    roughness: number;
    metalness: number;
    constructor(params?: {
      color?: number;
      emissive?: number;
      emissiveIntensity?: number;
      roughness?: number;
      metalness?: number;
      side?: number;
    });
  }

  export class MeshBasicMaterial extends Material {
    color: Color;
    constructor(params?: { color?: number; side?: number });
  }

  export class Mesh extends Object3D {
    geometry: BufferGeometry;
    material: Material;
    constructor(geometry?: BufferGeometry, material?: Material);
  }

  export class InstancedMesh extends Mesh {
    count: number;
    instanceMatrix: BufferAttribute & { setUsage(usage: number): void };
    instanceColor: BufferAttribute | null;
    constructor(geometry: BufferGeometry, material: Material, count: number);
    setMatrixAt(index: number, matrix: unknown): void;
    setColorAt(index: number, color: Color): void;
  }

  export class Light extends Object3D {
    constructor(color?: number, intensity?: number);
  }

  export class HemisphereLight extends Light {
    constructor(skyColor?: number, groundColor?: number, intensity?: number);
  }

  export class DirectionalLight extends Light {
    constructor(color?: number, intensity?: number);
  }

  export class Scene {
    background: Color | null;
    add(...objects: Object3D[]): this;
  }

  export class PerspectiveCamera extends Object3D {
    aspect: number;
    constructor(fov?: number, aspect?: number, near?: number, far?: number);
    lookAt(x: number, y: number, z: number): void;
    updateProjectionMatrix(): void;
  }

  export class WebGLRenderer {
    domElement: HTMLCanvasElement;
    shadowMap: { enabled: boolean };
    constructor(params?: { antialias?: boolean; powerPreference?: string });
    setPixelRatio(value: number): void;
    setSize(width: number, height: number, updateStyle?: boolean): void;
    render(scene: Scene, camera: PerspectiveCamera): void;
    dispose(): void;
  }
}

declare module "three/examples/jsm/controls/OrbitControls.js" {
  import type { PerspectiveCamera } from "three";

  export class OrbitControls {
    target: { x: number; y: number; z: number; set(x: number, y: number, z: number): void; copy(v: unknown): void };
    enableDamping: boolean;
    dampingFactor: number;
    maxPolarAngle: number;
    minDistance: number;
    maxDistance: number;
    enabled: boolean;
    constructor(camera: PerspectiveCamera, domElement: HTMLElement);
    addEventListener(type: string, listener: () => void): void;
    removeEventListener(type: string, listener: () => void): void;
    update(): boolean;
    dispose(): void;
  }
}
