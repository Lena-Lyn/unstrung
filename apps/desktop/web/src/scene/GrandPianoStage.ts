import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RGBELoader } from 'three/examples/jsm/loaders/RGBELoader.js';
import type { ActionEvent, ConductorTelemetry, HandRole } from '../types/protocol';
import {
  HAND_COLORS,
  type BackdropPreset,
  type CameraPreset,
  type DirectNoteHandler,
  type ExternalModelResult,
  type MouseBatonHandler,
  type StageController,
} from './StageTypes';

const MIDI_MIN = 21; // A0
const MIDI_MAX = 108; // C8
const KEY_COUNT = 88;
const RIBBON_POOL_SIZE = 220;
const DEFAULT_CONCERT_GRAND_URL = '/assets/models/concert_grand_cc0.glb';
const DEFAULT_HDR_ENV_URL = '/assets/env/mirrored_hall_2k.hdr';

const BLACK_KEY_OFFSETS: Record<number, number> = {
  1: -0.0014, // C#
  3: 0.0014, // D#
  6: -0.0016, // F#
  8: 0.0, // G#
  10: 0.0016, // A#
};

function isBlackMidi(midi: number): boolean {
  const pc = midi % 12;
  return pc === 1 || pc === 3 || pc === 6 || pc === 8 || pc === 10;
}

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
function midiToName(midi: number): string {
  const oct = Math.floor(midi / 12) - 1;
  return `${NOTE_NAMES[midi % 12]}${oct}`;
}

function parseKeyMidiFromNodeName(name: string): number | null {
  const trimmed = name.trim();
  const midiTagMatch = /midi[\s_-]*(\d{2,3})/i.exec(trimmed);
  if (midiTagMatch) {
    const val = Number(midiTagMatch[1]);
    if (val >= MIDI_MIN && val <= MIDI_MAX) return val;
  }
  const numMatch = /^(?:key|midi|piano_key)[_-]?(\d{2,3})$/i.exec(trimmed);
  if (numMatch) {
    const val = Number(numMatch[1]);
    if (val >= MIDI_MIN && val <= MIDI_MAX) return val;
  }
  const pitchMatch = /^([A-G]#?)(-?\d)$/i.exec(trimmed);
  if (pitchMatch) {
    const idx = NOTE_NAMES.indexOf(pitchMatch[1].toUpperCase());
    const oct = Number(pitchMatch[2]);
    if (idx >= 0) {
      const midi = (oct + 1) * 12 + idx;
      if (midi >= MIDI_MIN && midi <= MIDI_MAX) return midi;
    }
  }
  return null;
}

type PedalKind = 'soft' | 'sostenuto' | 'sustain';

function parsePedalKindFromNodeName(name: string): PedalKind | null {
  const trimmed = name.trim();
  if (!trimmed || /linkage|lyre/i.test(trimmed)) return null;
  if (/\bpedal[\s_-]*3\b|sustain|damper/i.test(trimmed)) return 'sustain';
  if (/\bpedal[\s_-]*2\b|sostenuto/i.test(trimmed)) return 'sostenuto';
  if (/\bpedal[\s_-]*1\b|soft|una[\s_-]*corda/i.test(trimmed)) return 'soft';
  return null;
}

interface RibbonParticle {
  active: boolean;
  x: number;
  y: number;
  z: number;
  vy: number;
  age: number;
  maxAge: number;
  width: number;
  height: number;
  colorHex: number;
}

interface KeyBinding {
  midi: number;
  isBlack: boolean;
  baseX: number;
  topY: number;
  frontZ: number;
  rearZ: number;
  glowZ: number;
  hammerBayX: number;
  hammerBayY: number;
  hammerBayZ: number;
  depressionAngle: number;
  keyGroup: THREE.Object3D;
  initialKeyRotX: number;
  hammerGroup: THREE.Object3D | null;
  targetDown: number;
  currentDown: number;
  hammerAngle: number;
  hammerVelocity: number;
  hammerPulse: number;
  activeHand: HandRole;
  activeVelocity: number;
  glowSlotIndex: number;
}

const CAMERA_PRESETS: Record<
  CameraPreset,
  { pos: [number, number, number]; target: [number, number, number] }
> = {
  concert_3q: { pos: [2.28, 1.56, 2.48], target: [-0.24, 0.76, 0.14] },
  overhead_88: { pos: [0.0, 2.15, 1.15], target: [0.0, 0.76, 0.66] },
  hands_closeup: { pos: [0.0, 1.06, 1.48], target: [0.0, 0.77, 0.80] },
  side_hammers: { pos: [1.34, 1.14, 1.08], target: [-0.26, 0.76, 0.56] },
};

export class GrandPianoStage implements StageController {
  private readonly container: HTMLElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;

  private readonly onDirectNote: DirectNoteHandler;
  private readonly onMouseBaton?: MouseBatonHandler;

  private readonly builtInRoot = new THREE.Group();
  private externalRoot: THREE.Object3D | null = null;
  private currentModelUrl: string | null = null;
  private modelLoadSerial = 0;
  private readonly keysByMidi = new Map<number, KeyBinding>();
  private readonly interactableKeys: THREE.Object3D[] = [];

  private builtInSustainPedalObj: THREE.Object3D | null = null;
  private builtInSoftPedalObj: THREE.Object3D | null = null;
  private sustainPedalObj: THREE.Object3D | null = null;
  private sostenutoPedalObj: THREE.Object3D | null = null;
  private softPedalObj: THREE.Object3D | null = null;
  private sustainPedalBaseRotX = 0;
  private sostenutoPedalBaseRotX = 0;
  private softPedalBaseRotX = 0;
  private sustainPedalTravel = 0.24;
  private sustainTarget = 0;
  private sustainCurrent = 0;

  private stageFloor: THREE.Mesh | null = null;
  private glowMesh: THREE.InstancedMesh | null = null;
  private hammerGlowMesh: THREE.InstancedMesh | null = null;
  private hammerGlowTexture: THREE.CanvasTexture | null = null;
  private ribbonMesh: THREE.InstancedMesh | null = null;
  private readonly ribbonPool: RibbonParticle[] = [];
  private ribbonCursor = 0;
  private showEnergyRibbons = true;

  private envRenderTarget: THREE.WebGLRenderTarget | null = null;
  private studioEnvMap: THREE.Texture | null = null;
  private spruceTexture: THREE.CanvasTexture | null = null;

  private cameraAnimating = false;
  private readonly targetCamPos = new THREE.Vector3();
  private readonly targetCamLook = new THREE.Vector3();

  // Pre-allocated zero-GC scratch objects for 240Hz render loop
  private readonly _raycaster = new THREE.Raycaster();
  private readonly _pointer = new THREE.Vector2();
  private readonly _mat4 = new THREE.Matrix4();
  private readonly _pos = new THREE.Vector3();
  private readonly _quat = new THREE.Quaternion();
  private readonly _scale = new THREE.Vector3();
  private readonly _color = new THREE.Color();
  private readonly _scratchColor = new THREE.Color();

  private activePointerMidi: number | null = null;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private lastBatonSentAt = 0;
  private rafId = 0;
  private lastFrameTime = performance.now();
  private disposed = false;

  constructor(
    container: HTMLElement,
    callbacks: {
      onDirectNote: DirectNoteHandler;
      onMouseBaton?: MouseBatonHandler;
    },
  ) {
    this.container = container;
    this.onDirectNote = callbacks.onDirectNote;
    this.onMouseBaton = callbacks.onMouseBaton;

    const width = Math.max(container.clientWidth, 320);
    const height = Math.max(container.clientHeight, 240);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.12;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.envRenderTarget = this.createProceduralStudioEnvTarget();
    this.studioEnvMap = this.envRenderTarget.texture;
    this.scene.environment = this.studioEnvMap;
    this.scene.environmentIntensity = 1.15;

    this.camera = new THREE.PerspectiveCamera(40, width / height, 0.05, 30);
    this.camera.position.set(...CAMERA_PRESETS.concert_3q.pos);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.target.set(...CAMERA_PRESETS.concert_3q.target);
    this.controls.minDistance = 0.50;
    this.controls.maxDistance = 5.5;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.addEventListener('start', () => {
      this.cameraAnimating = false;
    });

    this.setupLightingAndStageFloor();
    this.buildConcertGrandPiano();
    this.setupGlowAndRibbons();
    this.setBackdropPreset('concert_dark');

    void this.loadHdrEnvironment(DEFAULT_HDR_ENV_URL);
    void this.loadExternalModelFromUrl(DEFAULT_CONCERT_GRAND_URL);

    this.bindPointerEvents();
    this.lastFrameTime = performance.now();
    this.animate();
  }

  private createProceduralStudioEnvTarget(): THREE.WebGLRenderTarget {
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    pmrem.compileEquirectangularShader();

    const envScene = new THREE.Scene();
    envScene.background = new THREE.Color(0x0b0e16);

    const panelGeo = new THREE.PlaneGeometry(1, 1);
    const overheadMat = new THREE.MeshBasicMaterial({ color: 0xfff5e4, side: THREE.DoubleSide });
    const keyRimMat = new THREE.MeshBasicMaterial({ color: 0xaad4ff, side: THREE.DoubleSide });
    const warmFillMat = new THREE.MeshBasicMaterial({ color: 0xffd29a, side: THREE.DoubleSide });

    const overheadStrip = new THREE.Mesh(panelGeo, overheadMat);
    overheadStrip.position.set(0, 6, -1);
    overheadStrip.rotation.x = Math.PI / 2;
    overheadStrip.scale.set(9, 4, 1);
    envScene.add(overheadStrip);

    const keyRimStrip = new THREE.Mesh(panelGeo, keyRimMat);
    keyRimStrip.position.set(-6, 3, 2);
    keyRimStrip.lookAt(0, 0, 0);
    keyRimStrip.scale.set(7, 2.5, 1);
    envScene.add(keyRimStrip);

    const warmFillStrip = new THREE.Mesh(panelGeo, warmFillMat);
    warmFillStrip.position.set(6, 2.6, 3);
    warmFillStrip.lookAt(0, 0, 0);
    warmFillStrip.scale.set(6, 2.2, 1);
    envScene.add(warmFillStrip);

    const envTarget = pmrem.fromScene(envScene, 0.035);
    panelGeo.dispose();
    overheadMat.dispose();
    keyRimMat.dispose();
    warmFillMat.dispose();
    pmrem.dispose();
    return envTarget;
  }

  private async loadHdrEnvironment(url: string): Promise<void> {
    const loader = new RGBELoader();
    try {
      const hdrTexture = await loader.loadAsync(url);
      if (this.disposed) {
        hdrTexture.dispose();
        return;
      }

      const pmrem = new THREE.PMREMGenerator(this.renderer);
      pmrem.compileEquirectangularShader();
      const hdrTarget = pmrem.fromEquirectangular(hdrTexture);
      hdrTexture.dispose();
      pmrem.dispose();

      if (this.disposed) {
        hdrTarget.dispose();
        return;
      }

      const prevTarget = this.envRenderTarget;
      const prevEnv = this.studioEnvMap;

      this.envRenderTarget = hdrTarget;
      this.studioEnvMap = hdrTarget.texture;
      this.scene.environment = this.studioEnvMap;

      prevTarget?.dispose();
      if (prevEnv && prevEnv !== prevTarget?.texture) {
        prevEnv.dispose();
      }
    } catch (err) {
      console.warn('HDR environment fallback to procedural studio PMREM:', err);
    }
  }

  private createSpruceTexture(): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 512;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      const grad = ctx.createLinearGradient(0, 0, 512, 0);
      grad.addColorStop(0, '#c89151');
      grad.addColorStop(0.5, '#d6a262');
      grad.addColorStop(1, '#bd8547');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, 512, 512);

      for (let x = 0; x < 512; x += 3) {
        const tone = ((Math.sin(x * 0.21) + Math.cos(x * 0.07)) * 0.5 + 0.5) * 24;
        ctx.fillStyle = `rgba(92, 54, 22, ${(0.04 + tone * 0.004).toFixed(3)})`;
        ctx.fillRect(x, 0, 1.5, 512);
      }
    }
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(2, 2);
    return tex;
  }

  private setupLightingAndStageFloor(): void {
    const hemi = new THREE.HemisphereLight(0xdce7ff, 0x161922, 0.72);
    this.scene.add(hemi);

    const keySpot = new THREE.SpotLight(0xfff4e2, 42, 16, Math.PI * 0.26, 0.55, 1.4);
    keySpot.position.set(2.4, 4.1, 2.6);
    keySpot.target.position.set(0, 0.74, -0.15);
    keySpot.castShadow = true;
    keySpot.shadow.mapSize.set(2048, 2048);
    keySpot.shadow.bias = -0.00025;
    keySpot.shadow.normalBias = 0.015;
    this.scene.add(keySpot);
    this.scene.add(keySpot.target);

    const rimLight = new THREE.DirectionalLight(0x8bbdff, 1.45);
    rimLight.position.set(-2.8, 2.4, -2.5);
    this.scene.add(rimLight);

    const keybedFill = new THREE.PointLight(0xffe9ca, 1.2, 3.6, 1.6);
    keybedFill.position.set(0, 1.38, 1.05);
    this.scene.add(keybedFill);

    const floorGeo = new THREE.CircleGeometry(24, 64);
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0x0c0f15,
      roughness: 0.48,
      metalness: 0.12,
    });
    this.stageFloor = new THREE.Mesh(floorGeo, floorMat);
    this.stageFloor.rotation.x = -Math.PI / 2;
    this.stageFloor.receiveShadow = true;
    this.scene.add(this.stageFloor);
  }

  private buildGrandRimOuterShape(): THREE.Shape {
    // Shape plane (x, y2d) mapped via rotX(-PI/2) -> (x, z = -y2d)
    const s = new THREE.Shape();
    s.moveTo(-0.66, -0.52); // bass front cheek join (z = 0.52)
    s.lineTo(-0.66, 1.24); // straight bass spine back to z = -1.24
    s.bezierCurveTo(-0.66, 1.66, -0.14, 1.72, 0.06, 1.38); // sweeping rounded tail
    s.bezierCurveTo(0.24, 1.08, 0.18, 0.62, 0.34, 0.24); // concave treble S-waist
    s.bezierCurveTo(0.46, -0.04, 0.66, -0.16, 0.66, -0.52); // convex sweep to treble cheek
    s.closePath();
    return s;
  }

  private buildGrandRimInnerPath(): THREE.Path {
    const h = new THREE.Path();
    h.moveTo(-0.615, -0.46);
    h.lineTo(-0.615, 1.22);
    h.bezierCurveTo(-0.615, 1.59, -0.15, 1.65, 0.03, 1.33);
    h.bezierCurveTo(0.19, 1.05, 0.13, 0.61, 0.29, 0.22);
    h.bezierCurveTo(0.41, -0.05, 0.615, -0.17, 0.615, -0.46);
    h.closePath();
    return h;
  }

  private buildConcertGrandPiano(): void {
    this.scene.add(this.builtInRoot);
    this.spruceTexture = this.createSpruceTexture();

    const lacquerMat = new THREE.MeshPhysicalMaterial({
      color: 0x090a0e,
      metalness: 0.06,
      roughness: 0.075,
      clearcoat: 1.0,
      clearcoatRoughness: 0.055,
      envMapIntensity: 1.6,
    });

    const satinGoldMat = new THREE.MeshStandardMaterial({
      color: 0xc8a458,
      metalness: 0.86,
      roughness: 0.27,
      envMapIntensity: 1.3,
    });

    const brassPolishedMat = new THREE.MeshStandardMaterial({
      color: 0xdfb964,
      metalness: 0.92,
      roughness: 0.18,
      envMapIntensity: 1.4,
    });

    const spruceMat = new THREE.MeshStandardMaterial({
      map: this.spruceTexture,
      roughness: 0.56,
      metalness: 0.04,
    });

    const feltMat = new THREE.MeshStandardMaterial({
      color: 0x730f18,
      roughness: 0.96,
      metalness: 0.0,
    });

    const ivoryMat = new THREE.MeshPhysicalMaterial({
      color: 0xf7f3ea,
      roughness: 0.18,
      metalness: 0.02,
      clearcoat: 0.42,
      clearcoatRoughness: 0.16,
    });

    const ebonyMat = new THREE.MeshPhysicalMaterial({
      color: 0x14161b,
      roughness: 0.36,
      metalness: 0.04,
      clearcoat: 0.22,
      clearcoatRoughness: 0.25,
    });

    const hammerFeltMat = new THREE.MeshStandardMaterial({
      color: 0xf0ece1,
      roughness: 0.9,
      metalness: 0.0,
    });

    const woodShankMat = new THREE.MeshStandardMaterial({
      color: 0xc49560,
      roughness: 0.6,
      metalness: 0.02,
    });

    // 1. Sculpted S-Rim Outer Case
    const rimShape = this.buildGrandRimOuterShape();
    rimShape.holes.push(this.buildGrandRimInnerPath());
    const rimGeo = new THREE.ExtrudeGeometry(rimShape, {
      depth: 0.32,
      bevelEnabled: true,
      bevelThickness: 0.008,
      bevelSize: 0.007,
      bevelSegments: 3,
      curveSegments: 36,
    });
    const rimMesh = new THREE.Mesh(rimGeo, lacquerMat);
    rimMesh.rotation.x = -Math.PI / 2;
    rimMesh.position.y = 0.62;
    rimMesh.castShadow = true;
    rimMesh.receiveShadow = true;
    this.builtInRoot.add(rimMesh);

    // 2. Solid Bottom Case Floor & Warm Sitka Spruce Soundboard
    const solidShape = this.buildGrandRimOuterShape();
    const caseBottomGeo = new THREE.ExtrudeGeometry(solidShape, {
      depth: 0.04,
      bevelEnabled: false,
      curveSegments: 32,
    });
    const caseBottomMesh = new THREE.Mesh(caseBottomGeo, lacquerMat);
    caseBottomMesh.rotation.x = -Math.PI / 2;
    caseBottomMesh.position.y = 0.61;
    caseBottomMesh.castShadow = true;
    caseBottomMesh.receiveShadow = true;
    this.builtInRoot.add(caseBottomMesh);

    const soundboardGeo = new THREE.ExtrudeGeometry(solidShape, {
      depth: 0.015,
      bevelEnabled: false,
      curveSegments: 28,
    });
    const soundboardMesh = new THREE.Mesh(soundboardGeo, spruceMat);
    soundboardMesh.rotation.x = -Math.PI / 2;
    soundboardMesh.scale.set(0.955, 0.955, 1);
    soundboardMesh.position.set(0, 0.708, 0.01);
    soundboardMesh.receiveShadow = true;
    this.builtInRoot.add(soundboardMesh);

    // Dark Pinblock Cover (front inside rim)
    const pinblock = new THREE.Mesh(new THREE.BoxGeometry(1.22, 0.042, 0.19), lacquerMat);
    pinblock.position.set(0, 0.735, 0.39);
    pinblock.receiveShadow = true;
    this.builtInRoot.add(pinblock);

    // 3. Satin-Gold Cast-Iron Harp / Plate Struts + Acoustic Holes + Tuning Pins
    const harpGroup = new THREE.Group();
    harpGroup.position.y = 0.768;
    this.builtInRoot.add(harpGroup);

    const plateRailFront = new THREE.Mesh(new THREE.BoxGeometry(1.21, 0.016, 0.08), satinGoldMat);
    plateRailFront.position.set(0, 0, 0.34);
    harpGroup.add(plateRailFront);

    // Sculpted gold strut bars fanning cleanly across the harp
    const strutSpecs: Array<{
      x1: number;
      z1: number;
      x2: number;
      z2: number;
      w: number;
    }> = [
      { x1: -0.58, z1: 0.34, x2: -0.56, z2: -1.32, w: 0.032 },
      { x1: -0.22, z1: 0.34, x2: -0.34, z2: -1.42, w: 0.028 },
      { x1: 0.14, z1: 0.34, x2: -0.06, z2: -1.32, w: 0.028 },
      { x1: 0.44, z1: 0.34, x2: 0.24, z2: -0.62, w: 0.026 },
    ];
    for (const st of strutSpecs) {
      const dx = st.x2 - st.x1;
      const dz = st.z2 - st.z1;
      const len = Math.hypot(dx, dz);
      const strut = new THREE.Mesh(new THREE.BoxGeometry(st.w, 0.022, len), satinGoldMat);
      strut.position.set((st.x1 + st.x2) * 0.5, 0.008, (st.z1 + st.z2) * 0.5);
      strut.rotation.y = Math.atan2(dx, dz);
      strut.castShadow = true;
      harpGroup.add(strut);
    }

    // Tail hitch plate curve
    const hitchPlate = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.28, 0.014, 24), satinGoldMat);
    hitchPlate.position.set(-0.28, -0.01, -1.24);
    harpGroup.add(hitchPlate);

    // Tuning Pins InstancedMesh
    const pinGeo = new THREE.CylinderGeometry(0.0028, 0.0028, 0.024, 6);
    const pinMat = new THREE.MeshStandardMaterial({
      color: 0xbec5d0,
      metalness: 0.9,
      roughness: 0.22,
    });
    const pinMesh = new THREE.InstancedMesh(pinGeo, pinMat, 176);
    for (let i = 0; i < 176; i++) {
      const row = i % 2;
      const col = Math.floor(i / 2);
      const px = -0.58 + (col / 87) * 1.16;
      const pz = 0.315 + row * 0.022;
      this._pos.set(px, 0.012, pz);
      this._quat.identity();
      this._scale.set(1, 1, 1);
      this._mat4.compose(this._pos, this._quat, this._scale);
      pinMesh.setMatrixAt(i, this._mat4);
    }
    pinMesh.instanceMatrix.needsUpdate = true;
    harpGroup.add(pinMesh);

    // 4. Tensioned Treble Steel & Overstrung Copper Bass String Fan
    const trebleCount = 56;
    const stringGeo = new THREE.CylinderGeometry(0.001, 0.001, 1, 5);
    const steelMat = new THREE.MeshStandardMaterial({
      color: 0xdbe2ee,
      metalness: 0.95,
      roughness: 0.16,
    });
    const trebleStrings = new THREE.InstancedMesh(stringGeo, steelMat, trebleCount);
    for (let i = 0; i < trebleCount; i++) {
      const t = i / (trebleCount - 1);
      const sx = -0.18 + t * 0.74;
      const sz = 0.3;
      const ex = -0.22 + t * 0.56;
      const ez = -1.35 + Math.pow(t, 1.35) * 1.12;
      const dx = ex - sx;
      const dz = ez - sz;
      const len = Math.hypot(dx, dz);
      this._pos.set((sx + ex) * 0.5, 0.006, (sz + ez) * 0.5);
      this._mat4.makeRotationFromQuaternion(
        this._quat.setFromUnitVectors(
          new THREE.Vector3(0, 1, 0),
          new THREE.Vector3(dx, 0, dz).normalize(),
        ),
      );
      this._mat4.scale(this._scale.set(1, len, 1));
      this._mat4.setPosition(this._pos);
      trebleStrings.setMatrixAt(i, this._mat4);
    }
    trebleStrings.instanceMatrix.needsUpdate = true;
    harpGroup.add(trebleStrings);

    const bassCount = 24;
    const copperMat = new THREE.MeshStandardMaterial({
      color: 0xb97444,
      metalness: 0.88,
      roughness: 0.28,
    });
    const bassStrings = new THREE.InstancedMesh(stringGeo, copperMat, bassCount);
    for (let i = 0; i < bassCount; i++) {
      const t = i / (bassCount - 1);
      const sx = -0.58 + t * 0.34;
      const sz = 0.3;
      const ex = -0.32 + t * 0.32;
      const ez = -1.42 + t * 0.32;
      const dx = ex - sx;
      const dz = ez - sz;
      const len = Math.hypot(dx, dz);
      this._pos.set((sx + ex) * 0.5, 0.022, (sz + ez) * 0.5);
      this._mat4.makeRotationFromQuaternion(
        this._quat.setFromUnitVectors(
          new THREE.Vector3(0, 1, 0),
          new THREE.Vector3(dx, 0.015, dz).normalize(),
        ),
      );
      this._mat4.scale(this._scale.set(1.55, len, 1.55));
      this._mat4.setPosition(this._pos);
      bassStrings.setMatrixAt(i, this._mat4);
    }
    bassStrings.instanceMatrix.needsUpdate = true;
    harpGroup.add(bassStrings);

    // 5. Keybed Shelf, Cheeks, Keyslip, Fallboard & Deep Crimson Felt Rail
    const keybedShelf = new THREE.Mesh(new THREE.BoxGeometry(1.32, 0.055, 0.34), lacquerMat);
    keybedShelf.position.set(0, 0.688, 0.605);
    keybedShelf.castShadow = true;
    keybedShelf.receiveShadow = true;
    this.builtInRoot.add(keybedShelf);

    const leftCheek = new THREE.Mesh(new THREE.BoxGeometry(0.044, 0.145, 0.28), lacquerMat);
    leftCheek.position.set(-0.638, 0.77, 0.635);
    leftCheek.castShadow = true;
    this.builtInRoot.add(leftCheek);

    const rightCheek = new THREE.Mesh(new THREE.BoxGeometry(0.044, 0.145, 0.28), lacquerMat);
    rightCheek.position.set(0.638, 0.77, 0.635);
    rightCheek.castShadow = true;
    this.builtInRoot.add(rightCheek);

    const keyslip = new THREE.Mesh(new THREE.BoxGeometry(1.24, 0.038, 0.018), lacquerMat);
    keyslip.position.set(0, 0.73, 0.766);
    keyslip.castShadow = true;
    this.builtInRoot.add(keyslip);

    const crimsonFeltRail = new THREE.Mesh(new THREE.BoxGeometry(1.23, 0.016, 0.022), feltMat);
    crimsonFeltRail.position.set(0, 0.758, 0.592);
    this.builtInRoot.add(crimsonFeltRail);

    // Open hinged fallboard standing behind felt rail
    const fallboard = new THREE.Mesh(new THREE.BoxGeometry(1.232, 0.115, 0.022), lacquerMat);
    fallboard.position.set(0, 0.818, 0.562);
    fallboard.rotation.x = -0.14;
    fallboard.castShadow = true;
    this.builtInRoot.add(fallboard);

    // Brass UNSTRUNG emblem plaque centered delicately on fallboard
    const plaque = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.011, 0.003), brassPolishedMat);
    plaque.position.set(0, 0.822, 0.574);
    plaque.rotation.x = -0.14;
    this.builtInRoot.add(plaque);

    // 6. Hinged Open Grand Lid & Brass Prop Stick
    const lidPivot = new THREE.Group();
    lidPivot.position.set(-0.655, 0.945, 0);
    lidPivot.rotation.z = 0.56;
    this.builtInRoot.add(lidPivot);

    const lidGeo = new THREE.ExtrudeGeometry(solidShape, {
      depth: 0.022,
      bevelEnabled: true,
      bevelThickness: 0.004,
      bevelSize: 0.004,
      bevelSegments: 2,
      curveSegments: 32,
    });
    const lidMesh = new THREE.Mesh(lidGeo, lacquerMat);
    lidMesh.rotation.x = -Math.PI / 2;
    lidMesh.position.set(0.655, 0, 0);
    lidMesh.castShadow = true;
    lidMesh.receiveShadow = true;
    lidPivot.add(lidMesh);

    // Brass prop stick linking inner treble rim to open lid underside
    const propStart = new THREE.Vector3(0.54, 0.92, 0.04);
    const propEnd = new THREE.Vector3(0.18, 1.46, 0.04);
    const propVec = propEnd.clone().sub(propStart);
    const propStick = new THREE.Mesh(
      new THREE.CylinderGeometry(0.007, 0.009, propVec.length(), 12),
      brassPolishedMat,
    );
    propStick.position.copy(propStart).addScaledVector(propVec, 0.5);
    propStick.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), propVec.clone().normalize());
    propStick.castShadow = true;
    this.builtInRoot.add(propStick);

    // 7. Three Tapered Concert Legs + Brass Caster Ferrules + Pedal Lyre
    const legGeo = new THREE.CylinderGeometry(0.044, 0.028, 0.62, 4);
    legGeo.rotateY(Math.PI / 4);
    const casterGeo = new THREE.CylinderGeometry(0.024, 0.024, 0.032, 16);

    const legCoords: Array<[number, number]> = [
      [-0.58, 0.56],
      [0.58, 0.56],
      [-0.24, -1.24],
    ];
    for (const [lx, lz] of legCoords) {
      const leg = new THREE.Mesh(legGeo, lacquerMat);
      leg.position.set(lx, 0.325, lz);
      leg.castShadow = true;
      this.builtInRoot.add(leg);

      const caster = new THREE.Mesh(casterGeo, brassPolishedMat);
      caster.position.set(lx, 0.016, lz);
      this.builtInRoot.add(caster);
    }

    // Pedal Lyre Assembly + 3 Animated Brass Pedals
    const lyreGroup = new THREE.Group();
    lyreGroup.position.set(0, 0, 0.43);
    this.builtInRoot.add(lyreGroup);

    const lyrePillarGeo = new THREE.BoxGeometry(0.024, 0.56, 0.028);
    const lyreLeft = new THREE.Mesh(lyrePillarGeo, lacquerMat);
    lyreLeft.position.set(-0.085, 0.38, 0);
    lyreGroup.add(lyreLeft);

    const lyreRight = new THREE.Mesh(lyrePillarGeo, lacquerMat);
    lyreRight.position.set(0.085, 0.38, 0);
    lyreGroup.add(lyreRight);

    const pedalBox = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.09, 0.095), lacquerMat);
    pedalBox.position.set(0, 0.075, 0.01);
    pedalBox.castShadow = true;
    lyreGroup.add(pedalBox);

    const rodGeo = new THREE.CylinderGeometry(0.003, 0.003, 0.54, 8);
    for (const rx of [-0.04, 0, 0.04]) {
      const rod = new THREE.Mesh(rodGeo, brassPolishedMat);
      rod.position.set(rx, 0.38, -0.015);
      lyreGroup.add(rod);
    }

    const pedalGeo = new THREE.BoxGeometry(0.024, 0.012, 0.11);
    pedalGeo.translate(0, 0, 0.055);
    const pedalX = [-0.058, 0.0, 0.058];
    pedalX.forEach((px, idx) => {
      const pivot = new THREE.Group();
      pivot.position.set(px, 0.058, 0.045);
      const pMesh = new THREE.Mesh(pedalGeo, brassPolishedMat);
      pMesh.castShadow = true;
      pivot.add(pMesh);
      lyreGroup.add(pivot);
      if (idx === 0) {
        this.builtInSoftPedalObj = pivot;
        this.softPedalObj = pivot;
      }
      if (idx === 2) {
        this.builtInSustainPedalObj = pivot;
        this.sustainPedalObj = pivot;
      }
    });

    // 8. All 88 Articulated Ivory & Ebony Keys + Visible Animated Felt Hammers
    this.build88KeysAndHammers(ivoryMat, ebonyMat, hammerFeltMat, woodShankMat);
  }

  private build88KeysAndHammers(
    ivoryMat: THREE.Material,
    ebonyMat: THREE.Material,
    hammerFeltMat: THREE.Material,
    woodShankMat: THREE.Material,
  ): void {
    const whitePitch = 0.0235;
    const totalWhiteKeys = 52;
    const startX = -((totalWhiteKeys - 1) * whitePitch) / 2;

    const whiteGeo = new THREE.BoxGeometry(0.0221, 0.021, 0.155);
    whiteGeo.translate(0, 0, 0.0775); // pivot at back balance point, tip toward +Z

    const blackGeo = new THREE.BoxGeometry(0.0128, 0.016, 0.094);
    blackGeo.translate(0, 0, 0.047);

    const hammerHeadGeo = new THREE.BoxGeometry(0.011, 0.024, 0.016);
    const hammerShankGeo = new THREE.CylinderGeometry(0.002, 0.002, 0.088, 6);
    hammerShankGeo.rotateX(Math.PI / 2);
    hammerShankGeo.translate(0, 0, -0.044);

    let whiteIdx = 0;
    const keyXMap = new Map<number, number>();

    for (let midi = MIDI_MIN; midi <= MIDI_MAX; midi++) {
      if (!isBlackMidi(midi)) {
        const x = startX + whiteIdx * whitePitch;
        keyXMap.set(midi, x);
        whiteIdx++;
      }
    }

    for (let midi = MIDI_MIN; midi <= MIDI_MAX; midi++) {
      const black = isBlackMidi(midi);
      let x = keyXMap.get(midi) ?? 0;
      if (black) {
        const leftWhiteX = keyXMap.get(midi - 1) ?? 0;
        const rightWhiteX = keyXMap.get(midi + 1) ?? leftWhiteX + whitePitch;
        const offset = BLACK_KEY_OFFSETS[midi % 12] ?? 0;
        x = (leftWhiteX + rightWhiteX) * 0.5 + offset;
      }

      const keyPivot = new THREE.Group();
      const pivotY = black ? 0.752 : 0.739;
      const pivotZ = 0.595;
      keyPivot.position.set(x, pivotY, pivotZ);

      const keyMesh = new THREE.Mesh(black ? blackGeo : whiteGeo, black ? ebonyMat : ivoryMat);
      keyMesh.castShadow = true;
      keyMesh.receiveShadow = true;
      keyMesh.userData.midi = midi;
      keyMesh.userData.isBlack = black;
      keyPivot.add(keyMesh);
      this.builtInRoot.add(keyPivot);
      this.interactableKeys.push(keyMesh);

      // Visible Animated Felt Hammer inside action bay
      const hammerPivot = new THREE.Group();
      hammerPivot.position.set(x, 0.728, 0.455);
      const shank = new THREE.Mesh(hammerShankGeo, woodShankMat);
      const feltHead = new THREE.Mesh(hammerHeadGeo, hammerFeltMat);
      feltHead.position.set(0, 0.01, -0.088);
      hammerPivot.add(shank);
      hammerPivot.add(feltHead);
      this.builtInRoot.add(hammerPivot);

      const frontZ = pivotZ + (black ? 0.094 : 0.155);
      const topY = pivotY + (black ? 0.008 : 0.0105);
      const glowZ = THREE.MathUtils.lerp(pivotZ, frontZ, black ? 0.82 : 0.86);

      this.keysByMidi.set(midi, {
        midi,
        isBlack: black,
        baseX: x,
        topY,
        frontZ,
        rearZ: pivotZ,
        glowZ,
        hammerBayX: x,
        hammerBayY: 0.775,
        hammerBayZ: 0.365,
        depressionAngle: black ? 0.056 : 0.048,
        keyGroup: keyPivot,
        initialKeyRotX: 0,
        hammerGroup: hammerPivot,
        targetDown: 0,
        currentDown: 0,
        hammerAngle: 0,
        hammerVelocity: 0,
        hammerPulse: 0,
        activeHand: 'right',
        activeVelocity: 0,
        glowSlotIndex: midi - MIDI_MIN,
      });
    }
  }

  private createHammerGlowTexture(): THREE.CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 128;
    canvas.height = 128;
    const ctx = canvas.getContext('2d')!;
    const grad = ctx.createRadialGradient(64, 64, 4, 64, 64, 60);
    grad.addColorStop(0.0, 'rgba(255, 246, 206, 1.0)');
    grad.addColorStop(0.35, 'rgba(255, 198, 88, 0.82)');
    grad.addColorStop(0.75, 'rgba(255, 146, 40, 0.25)');
    grad.addColorStop(1.0, 'rgba(255, 110, 20, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }

  private setupGlowAndRibbons(): void {
    // 88 key-surface highlight bars resting cleanly on top of each active key
    const glowGeo = new THREE.BoxGeometry(0.011, 0.0032, 0.018);
    const glowMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.9,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.glowMesh = new THREE.InstancedMesh(glowGeo, glowMat, KEY_COUNT);
    this.glowMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

    // 88 internal open-harp golden hammer-strike glow pulses
    this.hammerGlowTexture = this.createHammerGlowTexture();
    const hammerGeo = new THREE.PlaneGeometry(0.044, 0.115);
    hammerGeo.rotateX(-Math.PI / 2);
    const hammerGlowMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      map: this.hammerGlowTexture,
      transparent: true,
      opacity: 0.92,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    this.hammerGlowMesh = new THREE.InstancedMesh(hammerGeo, hammerGlowMat, KEY_COUNT);
    this.hammerGlowMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

    for (let i = 0; i < KEY_COUNT; i++) {
      this._pos.set(0, -10, 0);
      this._quat.identity();
      this._scale.set(0, 0, 0);
      this._mat4.compose(this._pos, this._quat, this._scale);
      this.glowMesh.setMatrixAt(i, this._mat4);
      this.glowMesh.setColorAt(i, this._color.setHex(HAND_COLORS.right));
      this.hammerGlowMesh.setMatrixAt(i, this._mat4);
      this.hammerGlowMesh.setColorAt(i, this._color.setHex(0xffc962));
    }
    this.glowMesh.instanceMatrix.needsUpdate = true;
    this.hammerGlowMesh.instanceMatrix.needsUpdate = true;
    this.scene.add(this.glowMesh);
    this.scene.add(this.hammerGlowMesh);

    // Floating clean key-energy ribbons (pre-allocated InstancedMesh pool)
    const ribbonGeo = new THREE.BoxGeometry(1, 1, 1);
    const ribbonMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.42,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.ribbonMesh = new THREE.InstancedMesh(ribbonGeo, ribbonMat, RIBBON_POOL_SIZE);
    this.ribbonMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

    for (let i = 0; i < RIBBON_POOL_SIZE; i++) {
      this.ribbonPool.push({
        active: false,
        x: 0,
        y: -10,
        z: 0,
        vy: 0.45,
        age: 0,
        maxAge: 1.0,
        width: 0.012,
        height: 0.06,
        colorHex: HAND_COLORS.right,
      });
      this._pos.set(0, -10, 0);
      this._scale.set(0, 0, 0);
      this._mat4.compose(this._pos, this._quat, this._scale);
      this.ribbonMesh.setMatrixAt(i, this._mat4);
      this.ribbonMesh.setColorAt(i, this._color.setHex(HAND_COLORS.right));
    }
    this.ribbonMesh.instanceMatrix.needsUpdate = true;
    this.scene.add(this.ribbonMesh);
  }

  private spawnRibbon(binding: KeyBinding, velocity: number, hand: HandRole): void {
    if (!this.showEnergyRibbons) return;
    const p = this.ribbonPool[this.ribbonCursor];
    this.ribbonCursor = (this.ribbonCursor + 1) % RIBBON_POOL_SIZE;
    const velNorm = Math.max(0.25, Math.min(1, velocity / 127));
    p.active = true;
    p.x = binding.baseX;
    p.y = binding.topY + 0.012;
    p.z = binding.glowZ;
    p.vy = 0.28 + velNorm * 0.36;
    p.age = 0;
    p.maxAge = 0.65 + velNorm * 0.55;
    p.width = binding.isBlack ? 0.0085 : 0.013;
    p.height = 0.04 + velNorm * 0.09;
    p.colorHex = HAND_COLORS[hand] ?? HAND_COLORS.right;
  }

  private normalizeLoadedRoot(root: THREE.Object3D): void {
    root.updateMatrixWorld(true);
    const rawBox = new THREE.Box3().setFromObject(root);
    if (rawBox.isEmpty()) return;

    const size = new THREE.Vector3();
    rawBox.getSize(size);
    const maxDim = Math.max(size.x, size.y, size.z);
    if (maxDim > 4.5 || (maxDim > 0 && maxDim < 0.8)) {
      root.scale.multiplyScalar(1.88 / maxDim);
      root.updateMatrixWorld(true);
    }

    const box = new THREE.Box3().setFromObject(root);
    const center = new THREE.Vector3();
    box.getCenter(center);

    root.position.x -= center.x;
    root.position.y -= box.min.y;
    if (Math.abs(center.z) > 1.5) {
      root.position.z -= center.z;
    }
    root.updateMatrixWorld(true);
  }

  private createRearHingePivot(
    target: THREE.Object3D,
    root: THREE.Object3D,
  ): { pivot: THREE.Group; box: THREE.Box3; center: THREE.Vector3 } {
    root.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(target);
    const center = new THREE.Vector3();
    box.getCenter(center);

    const parent = target.parent ?? root;
    const pivot = new THREE.Group();
    pivot.name = `${target.name || 'hinge'}_pivot`;
    pivot.position.set(center.x, center.y, box.min.z);
    pivot.updateMatrixWorld(true);

    parent.attach(pivot);
    pivot.attach(target);
    pivot.updateMatrixWorld(true);

    return { pivot, box, center };
  }

  private buildUpgradedMaterial(
    srcMat: THREE.Material,
    isBlackKey: boolean,
    discardedTextures: Set<THREE.Texture>,
  ): THREE.Material {
    const std = srcMat as THREE.MeshStandardMaterial;
    const matName = (srcMat.name || '').toLowerCase();
    const side = srcMat.side ?? THREE.FrontSide;
    const srcMap = std.map ?? null;

    if (matName === 'black' || (isBlackKey && matName.includes('black'))) {
      if (srcMap) discardedTextures.add(srcMap);
      if (isBlackKey) {
        return new THREE.MeshPhysicalMaterial({
          name: 'unstrung_ebony_key',
          color: 0x101218,
          roughness: 0.22,
          metalness: 0.04,
          clearcoat: 0.55,
          clearcoatRoughness: 0.14,
          envMapIntensity: 1.4,
          side,
        });
      }
      return new THREE.MeshPhysicalMaterial({
        name: 'unstrung_piano_lacquer',
        color: 0x090a0d,
        roughness: 0.08,
        metalness: 0.05,
        clearcoat: 1.0,
        clearcoatRoughness: 0.04,
        envMapIntensity: 1.6,
        side,
      });
    }

    if (matName === 'brass') {
      return new THREE.MeshPhysicalMaterial({
        name: 'unstrung_satin_brass',
        color: srcMap ? 0xffffff : 0xd8b25c,
        map: srcMap,
        metalness: 0.92,
        roughness: 0.20,
        clearcoat: 0.15,
        clearcoatRoughness: 0.22,
        envMapIntensity: 1.5,
        side,
      });
    }

    if (matName === 'music_ivory') {
      if (srcMap) discardedTextures.add(srcMap);
      return new THREE.MeshPhysicalMaterial({
        name: 'unstrung_ivory_key',
        color: 0xf6f3eb,
        roughness: 0.24,
        metalness: 0.02,
        clearcoat: 0.38,
        clearcoatRoughness: 0.14,
        envMapIntensity: 1.15,
        side,
      });
    }

    if (matName === 'music_spruce') {
      return new THREE.MeshPhysicalMaterial({
        name: 'unstrung_sitka_spruce',
        color: srcMap ? 0xffffff : 0xcfa05f,
        map: srcMap,
        roughness: 0.42,
        metalness: 0.02,
        clearcoat: 0.22,
        clearcoatRoughness: 0.24,
        envMapIntensity: 1.1,
        side,
      });
    }

    if (matName === 'music_walnut') {
      return new THREE.MeshPhysicalMaterial({
        name: 'unstrung_walnut_wood',
        color: srcMap ? 0xffffff : 0x5c311b,
        map: srcMap,
        roughness: 0.34,
        metalness: 0.02,
        clearcoat: 0.32,
        clearcoatRoughness: 0.20,
        envMapIntensity: 1.15,
        side,
      });
    }

    if (matName === 'music_copper') {
      return new THREE.MeshStandardMaterial({
        name: 'unstrung_copper_string',
        color: srcMap ? 0xffffff : 0xb97444,
        map: srcMap,
        metalness: 0.90,
        roughness: 0.22,
        envMapIntensity: 1.45,
        side,
      });
    }

    if (matName === 'steel') {
      return new THREE.MeshStandardMaterial({
        name: 'unstrung_steel_string',
        color: srcMap ? 0xffffff : 0xd8dee8,
        map: srcMap,
        metalness: 0.94,
        roughness: 0.16,
        envMapIntensity: 1.5,
        side,
      });
    }

    if ((srcMat as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
      std.envMapIntensity = Math.max(std.envMapIntensity || 1, 1.2);
    }
    return srcMat;
  }

  private upgradeLoadedModelMaterials(
    root: THREE.Object3D,
    blackKeyNodes: Set<THREE.Object3D>,
  ): void {
    const cache = new Map<string, THREE.Material>();
    const replacedMaterials = new Set<THREE.Material>();
    const keptTextures = new Set<THREE.Texture>();
    const discardedTextures = new Set<THREE.Texture>();

    const mapOne = (srcMat: THREE.Material, isBlackKey: boolean): THREE.Material => {
      const cacheKey = `${srcMat.uuid}:${isBlackKey ? 'ebony' : 'default'}`;
      let upgraded = cache.get(cacheKey);
      if (!upgraded) {
        upgraded = this.buildUpgradedMaterial(srcMat, isBlackKey, discardedTextures);
        cache.set(cacheKey, upgraded);
      }
      const upgradedStd = upgraded as THREE.MeshStandardMaterial;
      if (upgradedStd.map) keptTextures.add(upgradedStd.map);
      if (upgraded !== srcMat) replacedMaterials.add(srcMat);
      return upgraded;
    };

    root.traverse((child) => {
      if (!(child as THREE.Mesh).isMesh) return;
      const mesh = child as THREE.Mesh;
      mesh.castShadow = true;
      mesh.receiveShadow = true;

      let isBlackKey = blackKeyNodes.has(mesh);
      let cursor: THREE.Object3D | null = mesh.parent;
      while (!isBlackKey && cursor && cursor !== root) {
        if (blackKeyNodes.has(cursor)) isBlackKey = true;
        cursor = cursor.parent;
      }

      if (Array.isArray(mesh.material)) {
        mesh.material = mesh.material.map((m) => mapOne(m, isBlackKey));
      } else if (mesh.material) {
        mesh.material = mapOne(mesh.material, isBlackKey);
      }
    });

    for (const tex of discardedTextures) {
      if (!keptTextures.has(tex)) {
        tex.dispose();
      }
    }
    for (const mat of replacedMaterials) {
      mat.dispose();
    }
  }

  private disposeObject3D(root: THREE.Object3D): void {
    const geometries = new Set<THREE.BufferGeometry>();
    const materials = new Set<THREE.Material>();
    const textures = new Set<THREE.Texture>();

    root.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        if (mesh.geometry) geometries.add(mesh.geometry);
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const mat of mats) {
          if (!mat) continue;
          materials.add(mat);
          const std = mat as THREE.MeshStandardMaterial;
          if (std.map) textures.add(std.map);
          if (std.normalMap) textures.add(std.normalMap);
          if (std.roughnessMap) textures.add(std.roughnessMap);
          if (std.metalnessMap) textures.add(std.metalnessMap);
          if (std.aoMap) textures.add(std.aoMap);
          if (std.emissiveMap) textures.add(std.emissiveMap);
        }
      }
    });

    for (const tex of textures) tex.dispose();
    for (const mat of materials) mat.dispose();
    for (const geo of geometries) geo.dispose();
  }

  public async loadExternalModelFromUrl(url: string): Promise<ExternalModelResult> {
    const serial = ++this.modelLoadSerial;
    const loader = new GLTFLoader();
    try {
      const gltf = await loader.loadAsync(url);
      if (this.disposed || serial !== this.modelLoadSerial) {
        this.disposeObject3D(gltf.scene);
        return {
          loaded: false,
          boundKeys: 0,
          message: 'Model load superseded',
        };
      }

      const root = gltf.scene;
      this.normalizeLoadedRoot(root);

      const collectedKeys = new Map<number, THREE.Object3D>();
      const collectedPedals = new Map<PedalKind, THREE.Object3D>();
      const collectedStrings = new Map<number, THREE.Object3D[]>();
      const blackKeyNodes = new Set<THREE.Object3D>();

      root.traverse((child) => {
        const midi = parseKeyMidiFromNodeName(child.name);
        if (midi !== null && !collectedKeys.has(midi)) {
          collectedKeys.set(midi, child);
          if (isBlackMidi(midi)) {
            blackKeyNodes.add(child);
          }
          return;
        }
        const strMatch = /piano\s+string\s+(\d{1,2})\b/i.exec(child.name);
        if (strMatch) {
          const strMidi = Number(strMatch[1]) + 20;
          if (strMidi >= MIDI_MIN && strMidi <= MIDI_MAX) {
            const arr = collectedStrings.get(strMidi);
            if (arr) arr.push(child);
            else collectedStrings.set(strMidi, [child]);
          }
          return;
        }
        const pedalKind = parsePedalKindFromNodeName(child.name);
        if (pedalKind && !collectedPedals.has(pedalKind)) {
          collectedPedals.set(pedalKind, child);
        }
      });

      if (collectedKeys.size === 0) {
        this.disposeObject3D(root);
        return {
          loaded: false,
          boundKeys: 0,
          message: 'No Key_21..Key_108 or MIDI_21..108 nodes found',
        };
      }

      this.upgradeLoadedModelMaterials(root, blackKeyNodes);

      const candidateBindings = new Map<number, KeyBinding>();
      const candidateInteractables: THREE.Object3D[] = [];
      const stringBox = new THREE.Box3();
      const unionBox = new THREE.Box3();

      for (const [midi, keyNode] of collectedKeys) {
        const isBlack = isBlackMidi(midi);
        const { pivot, box, center } = this.createRearHingePivot(keyNode, root);
        keyNode.userData.midi = midi;
        keyNode.userData.isBlack = isBlack;
        candidateInteractables.push(keyNode);

        // Compute internal harp strike bay coordinates directly along the note's strings
        let hammerBayX = center.x;
        let hammerBayY = Math.max(box.max.y + 0.078, 0.855);
        let hammerBayZ = box.min.z - 0.36;
        const strNodes = collectedStrings.get(midi);
        if (strNodes && strNodes.length > 0) {
          unionBox.makeEmpty();
          for (const sn of strNodes) {
            stringBox.setFromObject(sn);
            unionBox.union(stringBox);
          }
          if (!unionBox.isEmpty()) {
            hammerBayX = center.x;
            hammerBayY = unionBox.max.y + 0.016;
            hammerBayZ = THREE.MathUtils.lerp(unionBox.min.z, unionBox.max.z, 0.72);
          }
        }

        candidateBindings.set(midi, {
          midi,
          isBlack,
          baseX: center.x,
          topY: box.max.y,
          frontZ: box.max.z,
          rearZ: box.min.z,
          glowZ: THREE.MathUtils.lerp(box.min.z, box.max.z, isBlack ? 0.82 : 0.86),
          hammerBayX,
          hammerBayY,
          hammerBayZ,
          depressionAngle: isBlack ? 0.055 : 0.062,
          keyGroup: pivot,
          initialKeyRotX: pivot.rotation.x,
          hammerGroup: null,
          targetDown: 0,
          currentDown: 0,
          hammerAngle: 0,
          hammerVelocity: 0,
          hammerPulse: 0,
          activeHand: 'right',
          activeVelocity: 0,
          glowSlotIndex: midi - MIDI_MIN,
        });
      }

      let nextSustainPedalObj: THREE.Object3D | null = null;
      let nextSustainBaseRotX = 0;
      let nextSostenutoPedalObj: THREE.Object3D | null = null;
      let nextSostenutoBaseRotX = 0;
      let nextSoftPedalObj: THREE.Object3D | null = null;
      let nextSoftBaseRotX = 0;

      for (const [kind, pedalNode] of collectedPedals) {
        const { pivot } = this.createRearHingePivot(pedalNode, root);
        if (kind === 'sustain') {
          nextSustainPedalObj = pivot;
          nextSustainBaseRotX = pivot.rotation.x;
        } else if (kind === 'sostenuto') {
          nextSostenutoPedalObj = pivot;
          nextSostenutoBaseRotX = pivot.rotation.x;
        } else if (kind === 'soft') {
          nextSoftPedalObj = pivot;
          nextSoftBaseRotX = pivot.rotation.x;
        }
      }

      if (this.externalRoot) {
        this.scene.remove(this.externalRoot);
        this.disposeObject3D(this.externalRoot);
      }
      this.externalRoot = root;
      this.currentModelUrl = url;
      this.builtInRoot.visible = false;
      this.scene.add(this.externalRoot);

      this.sustainPedalObj = nextSustainPedalObj;
      this.sustainPedalBaseRotX = nextSustainBaseRotX;
      this.sustainPedalTravel = 0.16;
      this.sostenutoPedalObj = nextSostenutoPedalObj;
      this.sostenutoPedalBaseRotX = nextSostenutoBaseRotX;
      this.softPedalObj = nextSoftPedalObj;
      this.softPedalBaseRotX = nextSoftBaseRotX;

      this.keysByMidi.clear();
      candidateBindings.forEach((b, m) => this.keysByMidi.set(m, b));
      this.interactableKeys.length = 0;
      this.interactableKeys.push(...candidateInteractables);

      return {
        loaded: true,
        boundKeys: candidateBindings.size,
        message: `Bound ${candidateBindings.size} keys`,
      };
    } catch (err) {
      if (!this.disposed && serial === this.modelLoadSerial) {
        this.activateProceduralBuiltInFallback();
      }
      return {
        loaded: false,
        boundKeys: 0,
        message: err instanceof Error ? err.message : String(err),
      };
    }
  }

  public async loadExternalModel(fileOrUrl: File | string): Promise<ExternalModelResult> {
    let objectUrl: string | null = null;
    try {
      const url =
        typeof fileOrUrl === 'string'
          ? fileOrUrl
          : (objectUrl = URL.createObjectURL(fileOrUrl));
      return await this.loadExternalModelFromUrl(url);
    } finally {
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
      }
    }
  }

  private activateProceduralBuiltInFallback(): void {
    if (this.externalRoot) {
      this.scene.remove(this.externalRoot);
      this.disposeObject3D(this.externalRoot);
      this.externalRoot = null;
    }
    this.currentModelUrl = null;
    this.builtInRoot.visible = true;
    this.keysByMidi.clear();
    this.interactableKeys.length = 0;

    this.sustainPedalObj = this.builtInSustainPedalObj;
    this.sustainPedalBaseRotX = 0;
    this.sustainPedalTravel = 0.24;
    this.sostenutoPedalObj = null;
    this.sostenutoPedalBaseRotX = 0;
    this.softPedalObj = this.builtInSoftPedalObj;
    this.softPedalBaseRotX = 0;

    // Re-register built-in key pivots cleanly
    this.builtInRoot.traverse((obj) => {
      const midi = obj.userData?.midi;
      if (typeof midi === 'number' && obj.parent) {
        const isBlack = Boolean(obj.userData.isBlack);
        const pivotY = obj.parent.position.y;
        const pivotZ = obj.parent.position.z;
        const frontZ = pivotZ + (isBlack ? 0.094 : 0.155);
        const topY = pivotY + (isBlack ? 0.008 : 0.0105);
        const glowZ = THREE.MathUtils.lerp(pivotZ, frontZ, isBlack ? 0.82 : 0.86);

        this.interactableKeys.push(obj);
        this.keysByMidi.set(midi, {
          midi,
          isBlack,
          baseX: obj.parent.position.x,
          topY,
          frontZ,
          rearZ: pivotZ,
          glowZ,
          hammerBayX: obj.parent.position.x,
          hammerBayY: 0.775,
          hammerBayZ: 0.365,
          depressionAngle: isBlack ? 0.056 : 0.048,
          keyGroup: obj.parent,
          initialKeyRotX: 0,
          hammerGroup: null,
          targetDown: 0,
          currentDown: 0,
          hammerAngle: 0,
          hammerVelocity: 0,
          hammerPulse: 0,
          activeHand: 'right',
          activeVelocity: 0,
          glowSlotIndex: midi - MIDI_MIN,
        });
      }
    });

    // Re-link built-in hammer groups by X position
    for (const obj of this.builtInRoot.children) {
      if (Math.abs(obj.position.z - 0.455) < 0.01 && Math.abs(obj.position.y - 0.728) < 0.01) {
        for (const binding of this.keysByMidi.values()) {
          if (Math.abs(binding.baseX - obj.position.x) < 0.002) {
            binding.hammerGroup = obj;
          }
        }
      }
    }
  }

  public resetToBuiltInModel(): void {
    if (this.currentModelUrl === DEFAULT_CONCERT_GRAND_URL && this.externalRoot) {
      for (const binding of this.keysByMidi.values()) {
        binding.targetDown = 0;
        binding.currentDown = 0;
      }
      return;
    }
    this.activateProceduralBuiltInFallback();
    void this.loadExternalModelFromUrl(DEFAULT_CONCERT_GRAND_URL);
  }

  public handleActionEvent(event: ActionEvent): void {
    const binding = this.keysByMidi.get(event.midi);
    if (!binding) return;

    if (event.isNoteOn && event.velocity > 0) {
      binding.targetDown = 1;
      binding.activeHand = event.hand;
      binding.activeVelocity = event.velocity;
      binding.hammerVelocity = 6.2 + (event.velocity / 127) * 5.8;
      binding.hammerPulse = Math.max(binding.hammerPulse, 0.45 + (event.velocity / 127) * 0.55);
      this.spawnRibbon(binding, event.velocity, event.hand);
    } else {
      binding.targetDown = 0;
    }
  }

  public updateTelemetry(telemetry: ConductorTelemetry): void {
    this.sustainTarget = Math.max(0, Math.min(1, telemetry.sustainPedal));

    const activeSet = new Set(telemetry.activeMidiNotes);
    for (const [midi, binding] of this.keysByMidi) {
      if (!activeSet.has(midi) && this.activePointerMidi !== midi && binding.targetDown > 0) {
        binding.targetDown = 0;
      }
    }
  }

  public setShowEnergyRibbons(enabled: boolean): void {
    this.showEnergyRibbons = enabled;
    if (this.ribbonMesh) {
      this.ribbonMesh.visible = enabled;
    }
  }

  public setBackdropPreset(preset: BackdropPreset): void {
    if (preset === 'transparent') {
      this.scene.background = null;
      this.scene.fog = null;
      this.scene.environmentIntensity = 1.15;
      this.renderer.setClearColor(0x000000, 0);
      if (this.stageFloor) this.stageFloor.visible = false;
      return;
    }
    if (preset === 'chroma_green') {
      this.scene.background = new THREE.Color(0x00b140);
      this.scene.fog = null;
      this.scene.environmentIntensity = 1.15;
      this.renderer.setClearColor(0x00b140, 1);
      if (this.stageFloor) this.stageFloor.visible = false;
      return;
    }
    if (preset === 'studio_warm') {
      this.scene.background = new THREE.Color(0x1b1612);
      this.scene.fog = new THREE.FogExp2(0x1b1612, 0.13);
      this.scene.environmentIntensity = 1.35;
      this.renderer.setClearColor(0x1b1612, 1);
      if (this.stageFloor) {
        this.stageFloor.visible = true;
        (this.stageFloor.material as THREE.MeshStandardMaterial).color.setHex(0x241d17);
      }
      return;
    }
    // concert_dark
    this.scene.background = new THREE.Color(0x090b10);
    this.scene.fog = new THREE.FogExp2(0x090b10, 0.15);
    this.scene.environmentIntensity = 1.15;
    this.renderer.setClearColor(0x090b10, 1);
    if (this.stageFloor) {
      this.stageFloor.visible = true;
      (this.stageFloor.material as THREE.MeshStandardMaterial).color.setHex(0x0c0f15);
    }
  }

  public setCameraPreset(preset: CameraPreset): void {
    const spec = CAMERA_PRESETS[preset];
    this.targetCamPos.set(...spec.pos);
    this.targetCamLook.set(...spec.target);
    this.cameraAnimating = true;
  }

  private bindPointerEvents(): void {
    const dom = this.renderer.domElement;

    const resolveKeyFromPointer = (ev: PointerEvent): { midi: number; velocity: number } | null => {
      const rect = dom.getBoundingClientRect();
      this._pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      this._pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      this._raycaster.setFromCamera(this._pointer, this.camera);
      const hits = this._raycaster.intersectObjects(this.interactableKeys, true);
      if (hits.length === 0) return null;

      let obj: THREE.Object3D | null = hits[0].object;
      while (obj && typeof obj.userData?.midi !== 'number') {
        obj = obj.parent;
      }
      if (!obj || typeof obj.userData?.midi !== 'number') return null;

      const midi = obj.userData.midi as number;
      const binding = this.keysByMidi.get(midi);
      const rearZ = binding ? binding.rearZ : 0.77;
      const keyDepth = binding ? Math.max(0.05, binding.frontZ - binding.rearZ) : 0.16;

      // Velocity modulation from hit depth along key front
      const hitZ = hits[0].point.z;
      const frac = Math.max(0.2, Math.min(1.0, (hitZ - rearZ) / keyDepth));
      const velocity = Math.round(52 + frac * 66);
      return { midi, velocity };
    };

    const onPointerDown = (ev: PointerEvent) => {
      if (ev.button !== 0) return;
      const hit = resolveKeyFromPointer(ev);
      if (!hit) return;

      this.controls.enabled = false;
      this.activePointerMidi = hit.midi;
      this.handleActionEvent({
        timestampMs: performance.now(),
        hand: 'direct',
        channel: 0,
        midi: hit.midi,
        velocity: hit.velocity,
        isNoteOn: true,
        measureIndex: 0,
        branch: 'standard',
      });
      this.onDirectNote(hit.midi, hit.velocity, true);
    };

    const onPointerMove = (ev: PointerEvent) => {
      if (this.onMouseBaton) {
        const now = performance.now();
        if (now - this.lastBatonSentAt >= 18) {
          const rect = dom.getBoundingClientRect();
          const xNorm = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
          const yNorm = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
          const dx = ev.clientX - this.lastPointerX;
          const dy = ev.clientY - this.lastPointerY;
          this.lastPointerX = ev.clientX;
          this.lastPointerY = ev.clientY;
          this.lastBatonSentAt = now;
          if (Math.abs(dx) > 0.2 || Math.abs(dy) > 0.2) {
            this.onMouseBaton(
              dx,
              dy,
              xNorm,
              yNorm,
              0,
              (ev.buttons & 1) !== 0,
              (ev.buttons & 2) !== 0,
            );
          }
        }
      }

      if (this.activePointerMidi !== null) {
        const hit = resolveKeyFromPointer(ev);
        if (hit && hit.midi !== this.activePointerMidi) {
          const prev = this.activePointerMidi;
          this.releasePointerMidi(prev);
          this.activePointerMidi = hit.midi;
          this.handleActionEvent({
            timestampMs: performance.now(),
            hand: 'direct',
            channel: 0,
            midi: hit.midi,
            velocity: hit.velocity,
            isNoteOn: true,
            measureIndex: 0,
            branch: 'standard',
          });
          this.onDirectNote(hit.midi, hit.velocity, true);
        }
      }
    };

    const onPointerUp = () => {
      if (this.activePointerMidi !== null) {
        this.releasePointerMidi(this.activePointerMidi);
        this.activePointerMidi = null;
      }
      this.controls.enabled = true;
    };

    dom.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);

    // Store cleanup reference on dom element dataset callback hook
    this.cleanupPointers = () => {
      dom.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
    };
  }

  private cleanupPointers: () => void = () => {};

  private releasePointerMidi(midi: number): void {
    this.handleActionEvent({
      timestampMs: performance.now(),
      hand: 'direct',
      channel: 0,
      midi,
      velocity: 0,
      isNoteOn: false,
      measureIndex: 0,
      branch: 'standard',
    });
    this.onDirectNote(midi, 0, false);
  }

  private animate = (): void => {
    if (this.disposed) return;
    this.rafId = window.requestAnimationFrame(this.animate);

    const now = performance.now();
    const dt = Math.min(0.05, Math.max(0.001, (now - this.lastFrameTime) * 0.001));
    this.lastFrameTime = now;

    if (this.cameraAnimating) {
      const alpha = 1 - Math.exp(-8 * dt);
      this.camera.position.lerp(this.targetCamPos, alpha);
      this.controls.target.lerp(this.targetCamLook, alpha);
      if (
        this.camera.position.distanceToSquared(this.targetCamPos) < 0.0002 &&
        this.controls.target.distanceToSquared(this.targetCamLook) < 0.0002
      ) {
        this.cameraAnimating = false;
      }
    }

    // Smooth Sustain Pedal animation
    this.sustainCurrent += (this.sustainTarget - this.sustainCurrent) * (1 - Math.exp(-18 * dt));
    if (this.sustainPedalObj) {
      this.sustainPedalObj.rotation.x =
        this.sustainPedalBaseRotX + this.sustainCurrent * this.sustainPedalTravel;
    }
    if (this.sostenutoPedalObj) {
      this.sostenutoPedalObj.rotation.x = this.sostenutoPedalBaseRotX;
    }
    if (this.softPedalObj) {
      this.softPedalObj.rotation.x = this.softPedalBaseRotX;
    }

    // Update all 88 keys, felt hammers, and key-surface glow (zero allocation)
    const keyLerp = 1 - Math.exp(-34 * dt);
    for (const binding of this.keysByMidi.values()) {
      binding.currentDown += (binding.targetDown - binding.currentDown) * keyLerp;
      const angle = binding.currentDown * binding.depressionAngle;
      binding.keyGroup.rotation.x = binding.initialKeyRotX + angle;

      if (binding.hammerGroup) {
        if (binding.hammerVelocity > 0 || binding.hammerAngle > 0.001) {
          binding.hammerAngle += binding.hammerVelocity * dt;
          if (binding.hammerAngle >= 0.34) {
            binding.hammerAngle = 0.34;
            binding.hammerVelocity = -3.8;
          } else {
            binding.hammerVelocity -= 18 * dt;
          }
          if (binding.hammerAngle <= 0) {
            binding.hammerAngle = 0;
            binding.hammerVelocity = 0;
          }
        }
        binding.hammerGroup.rotation.x = binding.hammerAngle;
      }

      if (this.glowMesh) {
        const slot = binding.glowSlotIndex;
        if (slot >= 0 && slot < KEY_COUNT) {
          if (binding.currentDown > 0.03) {
            const amp = binding.currentDown * (0.45 + (binding.activeVelocity / 127) * 0.55);
            const dropY = (binding.glowZ - binding.rearZ) * Math.sin(angle);
            this._pos.set(binding.baseX, binding.topY - dropY + 0.0022, binding.glowZ);
            this._quat.identity();
            this._scale.set(
              binding.isBlack ? 0.72 + amp * 0.14 : 1.15 + amp * 0.2,
              0.7 + amp * 0.7,
              binding.isBlack ? 0.76 : 1.18,
            );
            this._mat4.compose(this._pos, this._quat, this._scale);
            this.glowMesh.setMatrixAt(slot, this._mat4);
            this.glowMesh.setColorAt(
              slot,
              this._color.setHex(HAND_COLORS[binding.activeHand] ?? HAND_COLORS.right),
            );
          } else {
            this._pos.set(0, -10, 0);
            this._scale.set(0, 0, 0);
            this._mat4.compose(this._pos, this._quat, this._scale);
            this.glowMesh.setMatrixAt(slot, this._mat4);
          }
        }
      }

      if (this.hammerGlowMesh) {
        const slot = binding.glowSlotIndex;
        if (slot >= 0 && slot < KEY_COUNT) {
          if (binding.hammerPulse > 0.01) {
            binding.hammerPulse *= Math.exp(-dt * 6.8);
            const p = binding.hammerPulse;
            this._pos.set(binding.hammerBayX, binding.hammerBayY, binding.hammerBayZ);
            this._quat.identity();
            this._scale.set(0.85 + p * 0.65, 1.0, 0.85 + p * 1.15);
            this._mat4.compose(this._pos, this._quat, this._scale);
            this.hammerGlowMesh.setMatrixAt(slot, this._mat4);
            this._color
              .setHex(0xffc962)
              .lerp(this._scratchColor.setHex(HAND_COLORS[binding.activeHand] ?? 0xffc962), 0.25)
              .multiplyScalar(p * 1.25);
            this.hammerGlowMesh.setColorAt(slot, this._color);
          } else {
            binding.hammerPulse = 0;
            this._pos.set(0, -10, 0);
            this._scale.set(0, 0, 0);
            this._mat4.compose(this._pos, this._quat, this._scale);
            this.hammerGlowMesh.setMatrixAt(slot, this._mat4);
          }
        }
      }
    }

    if (this.glowMesh) {
      this.glowMesh.instanceMatrix.needsUpdate = true;
      if (this.glowMesh.instanceColor) this.glowMesh.instanceColor.needsUpdate = true;
    }
    if (this.hammerGlowMesh) {
      this.hammerGlowMesh.instanceMatrix.needsUpdate = true;
      if (this.hammerGlowMesh.instanceColor) this.hammerGlowMesh.instanceColor.needsUpdate = true;
    }

    // Update floating key-energy ribbons (zero GC)
    if (this.ribbonMesh && this.showEnergyRibbons) {
      let dirty = false;
      for (let i = 0; i < RIBBON_POOL_SIZE; i++) {
        const p = this.ribbonPool[i];
        if (!p.active) continue;
        dirty = true;
        p.age += dt;
        if (p.age >= p.maxAge) {
          p.active = false;
          this._pos.set(0, -10, 0);
          this._scale.set(0, 0, 0);
          this._mat4.compose(this._pos, this._quat, this._scale);
          this.ribbonMesh.setMatrixAt(i, this._mat4);
          continue;
        }
        p.y += p.vy * dt;
        const life = 1 - p.age / p.maxAge;
        this._pos.set(p.x, p.y, p.z);
        this._quat.identity();
        this._scale.set(p.width * (0.6 + life * 0.4), p.height * life, 0.008);
        this._mat4.compose(this._pos, this._quat, this._scale);
        this.ribbonMesh.setMatrixAt(i, this._mat4);
        this.ribbonMesh.setColorAt(i, this._color.setHex(p.colorHex).multiplyScalar(life));
      }
      if (dirty) {
        this.ribbonMesh.instanceMatrix.needsUpdate = true;
        if (this.ribbonMesh.instanceColor) this.ribbonMesh.instanceColor.needsUpdate = true;
      }
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  };

  public resize(width: number, height: number): void {
    const w = Math.max(width, 1);
    const h = Math.max(height, 1);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  public dispose(): void {
    this.disposed = true;
    window.cancelAnimationFrame(this.rafId);
    this.cleanupPointers();
    this.controls.dispose();
    this.envRenderTarget?.dispose();
    if (this.studioEnvMap && this.studioEnvMap !== this.envRenderTarget?.texture) {
      this.studioEnvMap.dispose();
    }
    this.spruceTexture?.dispose();
    this.hammerGlowTexture?.dispose();

    this.disposeObject3D(this.scene);

    this.renderer.dispose();
    if (this.renderer.domElement.parentElement === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}

export { midiToName };
