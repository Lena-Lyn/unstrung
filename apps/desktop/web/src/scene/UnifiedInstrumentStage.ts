import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RGBELoader } from 'three/examples/jsm/loaders/RGBELoader.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';

import type {
  ActionEvent,
  BranchKind,
  ConductorTelemetry,
  InstrumentCategory,
  Locale,
} from '../types/protocol';
import {
  HAND_COLORS,
  type BackdropPreset,
  type CameraPreset,
  type DirectNoteHandler,
  type MouseBatonHandler,
  type PhaseWheelHandler,
  type StageController,
  type StageInstrumentContext,
  type TriggerChordPadHandler,
} from './StageTypes';
import {
  buildCenterOledArchGeometry,
  buildHexPrismGeometry,
  buildLeftBrassDeckGeometry,
  buildRightBrassDeckGeometry,
  buildRoundedKeyGeometry,
  buildSculptedChassisGeometry,
  HEX_CAP_BEVEL,
  HEX_CAP_RADIUS,
  HEX_COLLAR_BEVEL,
  HEX_COLLAR_OUTER_RADIUS,
  HEX_COLLAR_RADIUS,
  hexLocalXZ,
  LEFT_DECK_CENTER,
  RIGHT_DECK_CENTER,
  RIGHT_PAD_BEVEL,
  RIGHT_PAD_D,
  RIGHT_PAD_W,
  rightPadLocalPose,
} from './alien/ChassisGeometry';
import { HarmonicOverlay } from './alien/HarmonicOverlay';
import { getInstrumentPalette } from './alien/InstrumentPalette';
import { MelodicArcs, type MelodicArcStrike } from './alien/MelodicArcs';
import { PhaseWheelRig } from './alien/PhaseWheelRig';
import {
  createBrushedBrassTextures,
  createEbonyWalnutLacquerTextures,
  createKeyUnderglowTexture,
  createMuseumSlateTextures,
  createObsidianPadTexture,
  paintSmokedSapphireHexCanvas,
} from './alien/ProceduralTextures';
import { RippleRings } from './alien/RippleRings';
import { TensionDisplay } from './alien/TensionDisplay';
import {
  buildChordTriggerFromHex,
  mapMidiToPad20,
  MELODY_PADS_20,
  mod12,
  pad20ToMidi,
  pitchName,
  prefersFlat,
  resolveChordGeometry,
  TONNETZ_KEYS,
  type ChordGeometry,
} from './alien/TonnetzGrid';

interface SpringPadState {
  group: THREE.Group;
  capMesh: THREE.Mesh;
  glowMesh: THREE.Mesh;
  hitMesh: THREE.Mesh;
  localX: number;
  localZ: number;
  baseCapColor: THREE.Color;
  baseY: number;
  pos: number;
  vel: number;
  target: number;
  glow: number;
  glowColor: THREE.Color;
  labelCanvas?: HTMLCanvasElement;
  labelTexture?: THREE.CanvasTexture;
  ownedTextures: THREE.Texture[];
}

const CAMERA_PRESETS: Record<
  CameraPreset,
  { pos: [number, number, number]; target: [number, number, number] }
> = {
  concert_3q: {
    pos: [-2.15, 7.35, 13.95],
    target: [-0.08, 0.42, 0.15],
  },
  overhead_88: {
    pos: [0.0, 15.6, 1.35],
    target: [0.0, 0.35, 0.12],
  },
  hands_closeup: {
    pos: [0.0, 5.55, 8.45],
    target: [0.0, 0.52, 0.25],
  },
  side_hammers: {
    pos: [-6.85, 5.35, 7.85],
    target: [-1.45, 0.52, 0.30],
  },
};

export interface UnifiedInstrumentCallbacks {
  onDirectNote: DirectNoteHandler;
  onTriggerChordPad: TriggerChordPadHandler;
  onPhaseWheel: PhaseWheelHandler;
  onMouseBaton?: MouseBatonHandler;
}

/**
 * Primary UNSTRUNG v4.2 Stage: Sculpted Makassar-Ebony / Walnut Piano-Lacquer Unibody Unified Instrument.
 * - Left Wing: 30 Smoked-Sapphire Hexagonal Tonnetz Pads (with pitch & Roman symbols + etched chevrons)
 *   + Full-Radius Hit Colliders + 3D Luminous Harmonic Overlay + Expanding Ripples + Knurled Brass Phase Wheel & Pressure Ribbon.
 * - Center Bay: Recessed Curved Brass-Bezel OLED Tension & Gravity Wave Display.
 * - Right Wing: 20 Sculpted Obsidian Melodic Touch Pads (with warm-gold degree & accidental symbols 1..7, ♯, ♭)
 *   + Backlit Perimeter Halos + Expanding Ripples + 3D Parabolic Bezier Melodic Arcs.
 */
export class UnifiedInstrumentStage implements StageController {
  private readonly container: HTMLElement;
  private readonly callbacks: UnifiedInstrumentCallbacks;

  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly composer: EffectComposer;
  private readonly bloomPass: UnrealBloomPass;

  private envRenderTarget: THREE.WebGLRenderTarget | null = null;
  private studioEnvMap: THREE.Texture | null = null;

  private readonly instrumentRoot = new THREE.Group();
  private readonly leftDeckGroup = new THREE.Group();
  private readonly rightDeckGroup = new THREE.Group();
  private plinthMesh: THREE.Mesh | null = null;
  private contactShadowMesh: THREE.Mesh | null = null;
  private accentLight: THREE.PointLight | null = null;

  private readonly tensionDisplay: TensionDisplay;
  private readonly phaseWheelRig: PhaseWheelRig;
  private readonly harmonicOverlay: HarmonicOverlay;
  private readonly melodicArcs: MelodicArcs;
  private readonly leftRipples: RippleRings;
  private readonly rightRipples: RippleRings;

  private readonly hexStates: SpringPadState[] = [];
  private readonly melodyStates: SpringPadState[] = [];
  private readonly interactableMeshes: THREE.Object3D[] = [];
  private readonly ownedTextures: THREE.Texture[] = [];

  private readonly _raycaster = new THREE.Raycaster();
  private readonly _pointer = new THREE.Vector2();
  private readonly currentAccentColor = new THREE.Color(0xffb84c);
  private readonly targetAccentColor = new THREE.Color(0xffb84c);
  private readonly activePadGlowColor = new THREE.Color(0xffb84c);

  private readonly hexColorBorrowed = new THREE.Color(0xff4c5e);
  private readonly hexColorMinor = new THREE.Color(0x52e0ff);
  private readonly hexColorRhombus = new THREE.Color(0x88e6ff);
  private readonly hexColorMajor = new THREE.Color(0xffbe54);

  // Instrument & live telemetry context
  private locale: Locale = 'zh-CN';
  private homeTonicPc = 0;
  private isMinorMode = false;
  private lastPaintedTonicKey = '';
  private activeInstrumentName = 'Piano';
  private activeCategory: InstrumentCategory = 'keyboard';
  private activeBranch: BranchKind = 'standard';

  private chordSymbol = 'C';
  private romanNumeral = 'I';
  private chordTension = 0.22;
  private tensionPhase = 'home';
  private chordIsBorrowed = false;
  private currentBpm = 80;
  private sustainPedal = 0;
  private leftRowColor = 0;
  private rightOctaveShift = 0;
  private activityEnergy = 0.08;
  private analogPressure = 0;
  private analogBend = 0;
  private showEnergyRibbons = true;
  private backdropPreset: BackdropPreset = 'concert_dark';

  // Harmonic state tracking
  private prevChordGeom: ChordGeometry | null = null;
  private currChordGeom: ChordGeometry | null = null;
  private nextChordGeom: ChordGeometry | null = null;
  private currChordKey = '';
  private nextChordKey = '';
  private readonly activeChordHexSet = new Set<number>();

  // Polyphonic melodic arc batching for simultaneous right-hand ActionEvents
  private pendingArcBatch: MelodicArcStrike[] = [];
  private lastArcBatchAt = 0;
  private lastMelodyMidi: number | null = null;

  // Pointer & drag interaction
  private draggingWheel = false;
  private lastDragX = 0;
  private lastDragY = 0;
  private activePointerHex: { rootRelPc: number; quality: string; hexIdx: number } | null = null;
  private activePointerMelody: { padIdx: number; midi: number } | null = null;
  private hoveredHexIdx: number | null = null;
  private hoveredMelodyIdx: number | null = null;
  private lastBatonSentAt = 0;
  private lastPointerX = 0;
  private lastPointerY = 0;

  // Camera animation
  private activeCameraGoal: { pos: THREE.Vector3; target: THREE.Vector3 } | null = null;
  private rafId = 0;
  private lastFrameMs = performance.now();
  private disposed = false;

  constructor(container: HTMLElement, callbacks: UnifiedInstrumentCallbacks) {
    this.container = container;
    this.callbacks = callbacks;

    const width = Math.max(container.clientWidth, 320);
    const height = Math.max(container.clientHeight, 240);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height);
    this.renderer.toneMapping = THREE.AgXToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.envRenderTarget = this.createProceduralStudioEnvTarget();
    this.studioEnvMap = this.envRenderTarget.texture;
    this.scene.environment = this.studioEnvMap;
    this.scene.environmentIntensity = 0.96;
    this.loadStudioSoftboxHdri();

    const aspect = width / height;
    this.camera = new THREE.PerspectiveCamera(
      this.computeResponsiveFov(aspect),
      aspect,
      0.1,
      100,
    );
    this.camera.position.set(...CAMERA_PRESETS.concert_3q.pos);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(...CAMERA_PRESETS.concert_3q.target);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.065;
    this.controls.minDistance = 4.2;
    this.controls.maxDistance = 26;
    this.controls.maxPolarAngle = Math.PI * 0.465;
    this.controls.minPolarAngle = 0.08;
    this.controls.update();
    this.controls.addEventListener('start', () => {
      this.activeCameraGoal = null;
    });

    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(width, height), 0.22, 0.30, 0.90);
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(new OutputPass());

    this.setupLightingAndPlinth();

    const brassTex = createBrushedBrassTextures();
    this.ownedTextures.push(brassTex.map, brassTex.bumpMap);
    if (brassTex.roughnessMap) this.ownedTextures.push(brassTex.roughnessMap);

    const brassMaterial = new THREE.MeshStandardMaterial({
      color: 0xf4e3be,
      map: brassTex.map,
      bumpMap: brassTex.bumpMap,
      bumpScale: 0.014,
      roughnessMap: brassTex.roughnessMap,
      metalness: 0.90,
      roughness: 0.22,
      envMapIntensity: 1.65,
    });

    this.tensionDisplay = new TensionDisplay();
    this.phaseWheelRig = new PhaseWheelRig(brassMaterial);

    this.buildChassisAndCenterOled(brassMaterial);

    const hexPositionsLocal = this.buildLeftTonnetzWing(brassMaterial);
    this.harmonicOverlay = new HarmonicOverlay(hexPositionsLocal);
    this.leftRipples = new RippleRings(HEX_CAP_RADIUS * 0.85, HEX_CAP_RADIUS * 1.03);
    this.leftDeckGroup.add(this.harmonicOverlay.group, this.leftRipples.group);

    const melodyPositionsLocal = this.buildRightMelodicWing(brassMaterial);
    this.melodicArcs = new MelodicArcs(melodyPositionsLocal);
    this.rightRipples = new RippleRings(0.28, 0.35);
    this.rightDeckGroup.add(this.melodicArcs.group, this.rightRipples.group);

    this.scene.add(this.instrumentRoot);
    this.setBackdropPreset('concert_dark');
    this.applyChordGeometryUpdate(0, 'maj', false, null, null);

    this.bindPointerEvents();
    this.lastFrameMs = performance.now();
    this.animate();
  }

  private loadStudioSoftboxHdri(): void {
    const loader = new RGBELoader();
    loader.load(
      '/assets/env/studio_small_09_1k.hdr',
      (hdrTex) => {
        if (this.disposed) {
          hdrTex.dispose();
          return;
        }
        const pmrem = new THREE.PMREMGenerator(this.renderer);
        pmrem.compileEquirectangularShader();
        const rt = pmrem.fromEquirectangular(hdrTex);
        hdrTex.dispose();
        pmrem.dispose();

        const oldRt = this.envRenderTarget;
        this.envRenderTarget = rt;
        this.studioEnvMap = rt.texture;
        this.scene.environment = this.studioEnvMap;
        oldRt?.dispose();
      },
      undefined,
      () => {
        // Retain procedural studio softbox fallback if asset unavailable
      },
    );
  }

  private createProceduralStudioEnvTarget(): THREE.WebGLRenderTarget {
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    pmrem.compileEquirectangularShader();

    // Photographic studio ceiling softbox enclosure (keeps champagne brass bright before HDR loads)
    const env = new THREE.Scene();
    env.background = new THREE.Color(0x0b0d12);

    const shell = new THREE.Mesh(
      new THREE.BoxGeometry(30, 18, 30),
      new THREE.MeshBasicMaterial({ color: 0x0b0d12, side: THREE.BackSide }),
    );
    env.add(shell);

    const overheadSoftbox = new THREE.Mesh(
      new THREE.PlaneGeometry(22, 9.5),
      new THREE.MeshBasicMaterial({
        color: new THREE.Color(2.15, 2.0, 1.78),
        side: THREE.DoubleSide,
      }),
    );
    overheadSoftbox.position.set(0.2, 8.9, -1.8);
    overheadSoftbox.rotation.x = Math.PI / 2;
    env.add(overheadSoftbox);

    const rightWarmSoftbox = new THREE.Mesh(
      new THREE.PlaneGeometry(10.5, 4.8),
      new THREE.MeshBasicMaterial({
        color: new THREE.Color(1.85, 1.48, 1.02),
        side: THREE.DoubleSide,
      }),
    );
    rightWarmSoftbox.position.set(12.2, 5.8, -8.5);
    rightWarmSoftbox.lookAt(0, 0.4, 0);
    env.add(rightWarmSoftbox);

    const leftFillSoftbox = new THREE.Mesh(
      new THREE.PlaneGeometry(11.0, 4.2),
      new THREE.MeshBasicMaterial({
        color: new THREE.Color(1.25, 1.38, 1.62),
        side: THREE.DoubleSide,
      }),
    );
    leftFillSoftbox.position.set(-12.2, 7.2, -5.2);
    leftFillSoftbox.lookAt(0, 0.4, 0);
    env.add(leftFillSoftbox);

    const target = pmrem.fromScene(env, 0.06);
    env.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry.dispose();
        (obj.material as THREE.Material).dispose();
      }
    });
    pmrem.dispose();
    return target;
  }

  private setupLightingAndPlinth(): void {
    const fallbackSlate = createMuseumSlateTextures();
    this.ownedTextures.push(fallbackSlate.map, fallbackSlate.bumpMap);
    if (fallbackSlate.roughnessMap) this.ownedTextures.push(fallbackSlate.roughnessMap);

    const slateMat = new THREE.MeshStandardMaterial({
      color: 0xd0d6de,
      map: fallbackSlate.map,
      roughnessMap: fallbackSlate.roughnessMap,
      roughness: 0.90,
      metalness: 0.06,
      envMapIntensity: 0.58,
    });

    // Load real CC0 natural cleft charcoal slate PBR texture set
    const texLoader = new THREE.TextureLoader();
    const configureRepeat = (t: THREE.Texture, isColor: boolean) => {
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.repeat.set(4.5, 3.2);
      t.anisotropy = 8;
      if (isColor) t.colorSpace = THREE.SRGBColorSpace;
      this.ownedTextures.push(t);
    };
    texLoader.load('/assets/textures/slate_slab_diff_1k.jpg', (t) => {
      if (this.disposed) { t.dispose(); return; }
      configureRepeat(t, true);
      slateMat.map = t;
      slateMat.needsUpdate = true;
    });
    texLoader.load('/assets/textures/slate_slab_nor_gl_1k.jpg', (t) => {
      if (this.disposed) { t.dispose(); return; }
      configureRepeat(t, false);
      slateMat.normalMap = t;
      slateMat.normalScale.set(1.15, 1.15);
      slateMat.needsUpdate = true;
    });
    texLoader.load('/assets/textures/slate_slab_rough_1k.jpg', (t) => {
      if (this.disposed) { t.dispose(); return; }
      configureRepeat(t, false);
      slateMat.roughnessMap = t;
      slateMat.needsUpdate = true;
    });

    this.plinthMesh = new THREE.Mesh(new THREE.BoxGeometry(92, 0.8, 68), slateMat);
    this.plinthMesh.position.set(0, -0.4, 2.0);
    this.plinthMesh.receiveShadow = true;
    this.scene.add(this.plinthMesh);

    const shadowCanvas = document.createElement('canvas');
    shadowCanvas.width = 512;
    shadowCanvas.height = 512;
    const sctx = shadowCanvas.getContext('2d')!;
    const sg = sctx.createRadialGradient(256, 256, 65, 256, 256, 248);
    sg.addColorStop(0, 'rgba(0, 0, 0, 0.92)');
    sg.addColorStop(0.58, 'rgba(0, 0, 0, 0.56)');
    sg.addColorStop(1, 'rgba(0, 0, 0, 0)');
    sctx.fillStyle = sg;
    sctx.fillRect(0, 0, 512, 512);
    const shadowTex = new THREE.CanvasTexture(shadowCanvas);
    this.ownedTextures.push(shadowTex);

    this.contactShadowMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(18.8, 10.6),
      new THREE.MeshBasicMaterial({
        map: shadowTex,
        transparent: true,
        depthWrite: false,
      }),
    );
    this.contactShadowMesh.rotation.x = -Math.PI / 2;
    this.contactShadowMesh.position.set(-0.05, 0.005, 0.12);
    this.scene.add(this.contactShadowMesh);

    // Architectural studio photography lighting rig matching concept_hero_3q.jpg
    const hemi = new THREE.HemisphereLight(0xdce4f0, 0x261f1a, 0.62);
    this.scene.add(hemi);

    const warmKey = new THREE.SpotLight(0xfff1dc, 36, 46, Math.PI * 0.44, 0.92, 1.35);
    warmKey.position.set(5.4, 13.6, 5.8);
    warmKey.target.position.set(0.0, 0.35, 0.0);
    warmKey.castShadow = true;
    warmKey.shadow.mapSize.set(2048, 2048);
    warmKey.shadow.bias = -0.0004;
    this.scene.add(warmKey, warmKey.target);

    const studioBackRim = new THREE.DirectionalLight(0xdde8f8, 1.05);
    studioBackRim.position.set(-5.2, 12.4, -9.8);
    this.scene.add(studioBackRim);

    const frontFill = new THREE.DirectionalLight(0xffebd2, 0.72);
    frontFill.position.set(1.6, 9.6, 10.6);
    this.scene.add(frontFill);

    this.accentLight = new THREE.PointLight(0xffb84c, 1.6, 18, 1.7);
    this.accentLight.position.set(0.0, 3.6, 1.8);
    this.scene.add(this.accentLight);
  }

  private buildChassisAndCenterOled(brassMaterial: THREE.MeshStandardMaterial): void {
    const fallbackWood = createEbonyWalnutLacquerTextures();
    this.ownedTextures.push(fallbackWood.map, fallbackWood.bumpMap);
    if (fallbackWood.roughnessMap) this.ownedTextures.push(fallbackWood.roughnessMap);

    const chassisGeom = buildSculptedChassisGeometry();
    const ebonyWalnutLacquerMat = new THREE.MeshPhysicalMaterial({
      color: 0x462916, // Warm dark hand-rubbed walnut woodgrain beneath glossy piano lacquer
      map: fallbackWood.map,
      metalness: 0.02,
      roughness: 0.16,
      clearcoat: 1.0,
      clearcoatRoughness: 0.048,
      reflectivity: 0.48,
      envMapIntensity: 0.44,
    });

    // Load real CC0 photographed Black Walnut Veneer PBR texture set beneath clearcoat lacquer
    const texLoader = new THREE.TextureLoader();
    const configureWood = (t: THREE.Texture, isColor: boolean) => {
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.repeat.set(1.8, 1.8);
      t.anisotropy = 8;
      if (isColor) t.colorSpace = THREE.SRGBColorSpace;
      this.ownedTextures.push(t);
    };
    texLoader.load('/assets/textures/black_walnut_diff_1k.jpg', (t) => {
      if (this.disposed) { t.dispose(); return; }
      configureWood(t, true);
      ebonyWalnutLacquerMat.map = t;
      ebonyWalnutLacquerMat.needsUpdate = true;
    });
    texLoader.load('/assets/textures/black_walnut_nor_gl_1k.jpg', (t) => {
      if (this.disposed) { t.dispose(); return; }
      configureWood(t, false);
      ebonyWalnutLacquerMat.normalMap = t;
      ebonyWalnutLacquerMat.normalScale.set(0.18, 0.18);
      ebonyWalnutLacquerMat.needsUpdate = true;
    });
    texLoader.load('/assets/textures/black_walnut_rough_1k.jpg', (t) => {
      if (this.disposed) { t.dispose(); return; }
      configureWood(t, false);
      ebonyWalnutLacquerMat.roughnessMap = t;
      ebonyWalnutLacquerMat.needsUpdate = true;
    });

    const chassisMesh = new THREE.Mesh(chassisGeom, ebonyWalnutLacquerMat);
    chassisMesh.name = 'sculpted_chassis';
    chassisMesh.castShadow = true;
    chassisMesh.receiveShadow = true;
    this.instrumentRoot.add(chassisMesh);

    const { screenGeom, bezelGeom } = buildCenterOledArchGeometry();
    const oledMat = new THREE.MeshStandardMaterial({
      map: this.tensionDisplay.texture,
      emissiveMap: this.tensionDisplay.texture,
      emissive: new THREE.Color(0xffffff),
      emissiveIntensity: 1.12,
      roughness: 0.08,
      metalness: 0.02,
      envMapIntensity: 0.10,
    });
    const oledMesh = new THREE.Mesh(screenGeom, oledMat);
    oledMesh.name = 'center_oled_screen';
    this.instrumentRoot.add(oledMesh);

    const bezelMesh = new THREE.Mesh(bezelGeom, brassMaterial);
    bezelMesh.name = 'center_oled_bezel';
    bezelMesh.castShadow = true;
    this.instrumentRoot.add(bezelMesh);
  }

  private buildLeftTonnetzWing(brassMaterial: THREE.MeshStandardMaterial): THREE.Vector3[] {
    this.leftDeckGroup.position.set(LEFT_DECK_CENTER.x, LEFT_DECK_CENTER.y, LEFT_DECK_CENTER.z);
    this.leftDeckGroup.rotation.order = 'YXZ';
    this.leftDeckGroup.rotation.set(LEFT_DECK_CENTER.tiltX, LEFT_DECK_CENTER.yawY, 0);
    this.instrumentRoot.add(this.leftDeckGroup);

    // Top surface of left teardrop deckMesh is flush at local y = 0.000
    const deckGeom = buildLeftBrassDeckGeometry();
    const deckMesh = new THREE.Mesh(deckGeom, brassMaterial);
    deckMesh.name = 'left_brass_deck';
    deckMesh.position.y = -0.14;
    deckMesh.castShadow = true;
    deckMesh.receiveShadow = true;
    this.leftDeckGroup.add(deckMesh);

    this.leftDeckGroup.add(this.phaseWheelRig.group);
    this.interactableMeshes.push(this.phaseWheelRig.wheelHitMesh, this.phaseWheelRig.ribbonHitMesh);

    // Tall chunky brushed champagne-gold collars cradling recessed smoked-sapphire glass caps (concept_hero_3q.jpg)
    const collarGeom = buildHexPrismGeometry(HEX_COLLAR_RADIUS, 0.072, HEX_COLLAR_BEVEL);
    const capGeom = buildHexPrismGeometry(HEX_CAP_RADIUS, 0.095, HEX_CAP_BEVEL);
    const glowRingGeom = buildHexPrismGeometry(HEX_CAP_RADIUS * 1.07, 0.018, 0.005);
    const topLabelGeom = new THREE.CircleGeometry(HEX_CAP_RADIUS * 0.94, 6);
    topLabelGeom.rotateX(-Math.PI / 2);
    topLabelGeom.rotateY(Math.PI / 6);

    const hitGeo = new THREE.CylinderGeometry(
      HEX_COLLAR_OUTER_RADIUS * 0.98,
      HEX_COLLAR_OUTER_RADIUS * 0.98,
      0.24,
      6,
    );
    const hitMat = new THREE.MeshBasicMaterial({
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });

    const localPositions: THREE.Vector3[] = [];
    const flat = prefersFlat(this.homeTonicPc, this.isMinorMode);

    for (const key of TONNETZ_KEYS) {
      const { x: lx, z: lz } = hexLocalXZ(key.q, key.r);

      // Reference Y = 0.00 (brass deck top); HarmonicOverlay adds +0.24 cleanly above capTopY = +0.215
      localPositions.push(new THREE.Vector3(lx, 0.0, lz));

      const collar = new THREE.Mesh(collarGeom, brassMaterial);
      collar.position.set(lx, 0.018, lz); // bottom at +0.004, gleaming top lip at +0.104
      collar.castShadow = true;
      collar.receiveShadow = true;
      this.leftDeckGroup.add(collar);

      const keyGroup = new THREE.Group();
      keyGroup.position.set(lx, 0.096, lz); // glass cap bottom +0.074, domed top +0.213
      this.leftDeckGroup.add(keyGroup);

      const isTonic = key.q === 0 && key.r === 0;
      const glowMat = new THREE.MeshBasicMaterial({
        color: isTonic ? 0xffbe54 : 0x62d0ff,
        transparent: true,
        opacity: isTonic ? 0.22 : 0.05,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        toneMapped: false,
      });
      const glowMesh = new THREE.Mesh(glowRingGeom, glowMat);
      glowMesh.position.y = 0.004;
      keyGroup.add(glowMesh);

      const capMat = new THREE.MeshPhysicalMaterial({
        color: 0x0a101b,
        metalness: 0.08,
        roughness: 0.11,
        clearcoat: 1.0,
        clearcoatRoughness: 0.03,
        reflectivity: 0.72,
        emissive: new THREE.Color(0x040914),
        emissiveIntensity: 0.12,
        envMapIntensity: 1.25,
      });
      const capMesh = new THREE.Mesh(capGeom, capMat);
      capMesh.castShadow = true;
      capMesh.receiveShadow = true;
      keyGroup.add(capMesh);

      const labelCanvas = document.createElement('canvas');
      labelCanvas.width = 256;
      labelCanvas.height = 256;
      const symbol = pitchName(mod12(this.homeTonicPc + key.relPc), flat || key.isBorrowed);
      paintSmokedSapphireHexCanvas(labelCanvas, symbol, key.romanLabel, isTonic, key.isBorrowed);
      const glassTex = new THREE.CanvasTexture(labelCanvas);
      glassTex.colorSpace = THREE.SRGBColorSpace;
      glassTex.anisotropy = 8;
      this.ownedTextures.push(glassTex);

      const topMat = new THREE.MeshBasicMaterial({
        map: glassTex,
        transparent: true,
        opacity: 0.90,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -1,
      });
      const topMesh = new THREE.Mesh(topLabelGeom, topMat);
      topMesh.position.y = 0.118; // 0.096 + 0.118 = +0.214, flush over capTopY = +0.213
      keyGroup.add(topMesh);

      const hexHitMesh = new THREE.Mesh(hitGeo, hitMat);
      hexHitMesh.position.set(lx, 0.12, lz);
      hexHitMesh.userData = { interactType: 'hex_key', hexIndex: key.index };
      this.leftDeckGroup.add(hexHitMesh);
      this.interactableMeshes.push(hexHitMesh);

      this.hexStates.push({
        group: keyGroup,
        capMesh,
        glowMesh,
        hitMesh: hexHitMesh,
        localX: lx,
        localZ: lz,
        baseCapColor: new THREE.Color(0x0a101b),
        baseY: 0.096,
        pos: 0,
        vel: 0,
        target: 0,
        glow: isTonic ? 0.22 : 0.04,
        glowColor: new THREE.Color(isTonic ? 0xffbe54 : 0x62d0ff),
        labelCanvas,
        labelTexture: glassTex,
        ownedTextures: [glassTex],
      });
    }

    this.lastPaintedTonicKey = `${this.homeTonicPc}:${this.isMinorMode ? 1 : 0}`;
    return localPositions;
  }

  private buildRightMelodicWing(brassMaterial: THREE.MeshStandardMaterial): THREE.Vector3[] {
    this.rightDeckGroup.position.set(
      RIGHT_DECK_CENTER.x,
      RIGHT_DECK_CENTER.y,
      RIGHT_DECK_CENTER.z,
    );
    this.rightDeckGroup.rotation.order = 'YXZ';
    this.rightDeckGroup.rotation.set(RIGHT_DECK_CENTER.tiltX, RIGHT_DECK_CENTER.yawY, 0);
    this.instrumentRoot.add(this.rightDeckGroup);

    // Top surface of swept curved-fan right brass deckMesh is flush at local y = 0.000
    const deckGeom = buildRightBrassDeckGeometry();
    const deckMesh = new THREE.Mesh(deckGeom, brassMaterial);
    deckMesh.name = 'right_brass_deck';
    deckMesh.position.y = -0.14;
    deckMesh.castShadow = true;
    deckMesh.receiveShadow = true;
    this.rightDeckGroup.add(deckMesh);

    const underglowTex = createKeyUnderglowTexture();
    this.ownedTextures.push(underglowTex);

    const underglowPlaneGeom = new THREE.PlaneGeometry(RIGHT_PAD_W * 1.36, RIGHT_PAD_D * 1.36);
    underglowPlaneGeom.rotateX(-Math.PI / 2);

    const ledSkirtGeom = buildRoundedKeyGeometry(
      RIGHT_PAD_W * 1.02,
      RIGHT_PAD_D * 1.02,
      0.018,
      0.14,
      0.008,
    );

    const capGeom = buildRoundedKeyGeometry(
      RIGHT_PAD_W,
      RIGHT_PAD_D,
      0.105,
      0.14,
      RIGHT_PAD_BEVEL,
    );
    const topPlaneGeom = new THREE.PlaneGeometry(RIGHT_PAD_W * 0.86, RIGHT_PAD_D * 0.86);
    topPlaneGeom.rotateX(-Math.PI / 2);

    const hitGeo = new THREE.BoxGeometry(RIGHT_PAD_W * 1.06, 0.22, RIGHT_PAD_D * 1.06);
    const hitMat = new THREE.MeshBasicMaterial({
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });

    const localPositions: THREE.Vector3[] = [];

    for (const pad of MELODY_PADS_20) {
      const { x: lx, z: lz, rotY } = rightPadLocalPose(pad.row, pad.col);

      // Reference Y = 0.00 (brass deck top); MelodicArcs lifts +0.22 cleanly above capTopY = +0.205
      localPositions.push(new THREE.Vector3(lx, 0.0, lz));

      // Soft warm-amber LED spill pool on bright brushed champagne-gold plate
      const poolMat = new THREE.MeshBasicMaterial({
        map: underglowTex,
        color: pad.isAccidental ? 0xff9a44 : 0xffb854,
        transparent: true,
        opacity: pad.isHomeRow ? 0.78 : 0.56,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        toneMapped: false,
      });
      const poolMesh = new THREE.Mesh(underglowPlaneGeom, poolMat);
      poolMesh.position.set(lx, 0.008, lz);
      poolMesh.rotation.y = rotY;
      this.rightDeckGroup.add(poolMesh);

      const keyGroup = new THREE.Group();
      keyGroup.position.set(lx, 0.068, lz); // floating cleanly above warm backlit gold plate, top at +0.200
      keyGroup.rotation.y = rotY;
      this.rightDeckGroup.add(keyGroup);

      // Luminous warm-amber LED under-key diffuser rim peeking beneath each matte obsidian cap (concept_hero_3q.jpg)
      const glowMat = new THREE.MeshBasicMaterial({
        color: pad.isAccidental ? 0xff9a44 : 0xffb854,
        transparent: true,
        opacity: pad.isHomeRow ? 0.84 : 0.62,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        toneMapped: false,
      });
      const glowMesh = new THREE.Mesh(ledSkirtGeom, glowMat);
      glowMesh.position.y = -0.022;
      keyGroup.add(glowMesh);

      const capMat = new THREE.MeshPhysicalMaterial({
        color: 0x16171c,
        metalness: 0.08,
        roughness: 0.34,
        clearcoat: 0.34,
        clearcoatRoughness: 0.22,
        emissive: new THREE.Color(0x1e1104),
        emissiveIntensity: 0.14,
        envMapIntensity: 0.95,
      });
      const capMesh = new THREE.Mesh(capGeom, capMat);
      capMesh.castShadow = true;
      capMesh.receiveShadow = true;
      keyGroup.add(capMesh);

      const padTex = createObsidianPadTexture(pad.symbol, pad.isHomeRow, pad.isAccidental);
      this.ownedTextures.push(padTex);
      const topMat = new THREE.MeshBasicMaterial({
        map: padTex,
        transparent: true,
        opacity: 0.94,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -1,
      });
      const topPlane = new THREE.Mesh(topPlaneGeom, topMat);
      topPlane.position.y = 0.132; // flush over sculpted matte obsidian key top
      keyGroup.add(topPlane);

      const melodyHitMesh = new THREE.Mesh(hitGeo, hitMat);
      melodyHitMesh.position.set(lx, 0.115, lz);
      melodyHitMesh.rotation.y = rotY;
      melodyHitMesh.userData = { interactType: 'melody_key', melodyIndex: pad.index };
      this.rightDeckGroup.add(melodyHitMesh);
      this.interactableMeshes.push(melodyHitMesh);

      this.melodyStates.push({
        group: keyGroup,
        capMesh,
        glowMesh,
        hitMesh: melodyHitMesh,
        localX: lx,
        localZ: lz,
        baseCapColor: new THREE.Color(0x16171c),
        baseY: 0.068,
        pos: 0,
        vel: 0,
        target: 0,
        glow: pad.isHomeRow ? 0.56 : 0.42,
        glowColor: new THREE.Color(pad.isAccidental ? 0xff9a44 : 0xffb854),
        ownedTextures: [padTex],
      });
    }

    return localPositions;
  }

  private refreshHexKeyLabels(): void {
    const key = `${this.homeTonicPc}:${this.isMinorMode ? 1 : 0}`;
    if (key === this.lastPaintedTonicKey) return;
    this.lastPaintedTonicKey = key;

    const flat = prefersFlat(this.homeTonicPc, this.isMinorMode);
    for (let i = 0; i < TONNETZ_KEYS.length; i++) {
      const hex = TONNETZ_KEYS[i];
      const st = this.hexStates[i];
      if (!st?.labelCanvas || !st.labelTexture) continue;
      const isTonic = hex.q === 0 && hex.r === 0;
      const symbol = pitchName(mod12(this.homeTonicPc + hex.relPc), flat || hex.isBorrowed);
      paintSmokedSapphireHexCanvas(
        st.labelCanvas,
        symbol,
        hex.romanLabel,
        isTonic,
        hex.isBorrowed,
      );
      st.labelTexture.needsUpdate = true;
    }
  }

  public setInstrumentContext(context: StageInstrumentContext): void {
    this.locale = context.locale;
    this.homeTonicPc = context.homeTonicPc;
    this.isMinorMode = context.isMinorMode;
    this.refreshHexKeyLabels();

    this.activeInstrumentName =
      context.activeInstrumentNames.length > 1
        ? context.activeInstrumentNames.slice(0, 3).join(' + ')
        : context.activeInstrumentName;
    this.activeCategory = context.activeCategory;
    this.activeBranch = context.activeBranch;

    const palette = getInstrumentPalette(context.activeCategory);
    this.targetAccentColor.setHex(palette.primaryHex);
    this.melodicArcs.setPaletteColors(palette.arcCoreHex, palette.arcHaloHex);
  }

  public handleActionEvent(event: ActionEvent): void {
    const isNoteOn = event.isNoteOn && event.velocity > 0;
    const isLeftChord = event.hand === 'left' || event.hand === 'ensemble';

    if (isLeftChord) {
      const relPc = mod12(event.midi - this.homeTonicPc);
      const colorHex = HAND_COLORS[event.hand] ?? HAND_COLORS.left;
      for (let i = 0; i < TONNETZ_KEYS.length; i++) {
        if (TONNETZ_KEYS[i].relPc === relPc) {
          const st = this.hexStates[i];
          if (!st) continue;
          if (isNoteOn) {
            const velNorm = Math.max(0.25, Math.min(1, event.velocity / 127));
            st.target = Math.max(st.target, 0.35 + velNorm * 0.6);
            st.vel += 4.5;
            st.glow = Math.max(st.glow, 0.88);
            st.glowColor.setHex(colorHex);
            this.activityEnergy = Math.min(1, this.activityEnergy + 0.24);
            this.leftRipples.spawn(st.localX, 0.215, st.localZ, colorHex, velNorm);
          } else {
            st.target = this.activeChordHexSet.has(i) ? 0.22 : 0;
          }
        }
      }
      return;
    }

    const { pad, isChromatic } = mapMidiToPad20(event.midi, this.homeTonicPc);
    const st = this.melodyStates[pad.index];
    if (!st) return;

    if (isNoteOn) {
      const velNorm = Math.max(0.2, Math.min(1, event.velocity / 127));
      st.target = Math.min(1, 0.48 + velNorm * 0.55);
      st.vel += 6.4 * velNorm;
      st.glow = 1.0;
      const palette = getInstrumentPalette(this.activeCategory);
      const strikeHex = isChromatic ? 0xff7b66 : palette.primaryHex;
      st.glowColor.setHex(strikeHex);
      this.activityEnergy = Math.min(1, this.activityEnergy + 0.32 * velNorm);
      this.rightRipples.spawn(st.localX, 0.215, st.localZ, strikeHex, velNorm);

      const intervalSemi =
        this.lastMelodyMidi !== null ? event.midi - this.lastMelodyMidi : null;
      this.lastMelodyMidi = event.midi;

      const now = performance.now();
      if (now - this.lastArcBatchAt > 24 && this.pendingArcBatch.length > 0) {
        this.flushArcBatch();
      }
      this.lastArcBatchAt = now;
      this.pendingArcBatch.push({
        keyIndex: pad.index,
        velocity: velNorm,
        isChromatic,
        intervalSemitones: intervalSemi,
      });
    } else {
      st.target = 0;
    }
  }

  private flushArcBatch(): void {
    if (this.pendingArcBatch.length === 0) return;
    const batch = this.pendingArcBatch;
    this.pendingArcBatch = [];
    if (batch.length === 1) {
      const s = batch[0];
      this.melodicArcs.onMelodyStrike(s.keyIndex, s.velocity, s.isChromatic, s.intervalSemitones);
    } else {
      this.melodicArcs.onMelodyPolyphonyStrike(batch);
    }
  }

  public updateTelemetry(telemetry: ConductorTelemetry): void {
    this.activeBranch = telemetry.activeBranch;
    this.currentBpm = telemetry.currentBpm || 80;
    this.sustainPedal = Math.max(0, Math.min(1, telemetry.sustainPedal));
    this.leftRowColor = telemetry.leftRowColor ?? 0;
    this.rightOctaveShift = telemetry.rightOctaveShift ?? 0;

    if (telemetry.chordSymbol) this.chordSymbol = telemetry.chordSymbol;
    if (telemetry.romanNumeral) this.romanNumeral = telemetry.romanNumeral;
    if (typeof telemetry.chordTension === 'number') {
      this.chordTension = Math.max(0, Math.min(1, telemetry.chordTension));
    }
    if (telemetry.tensionPhase) this.tensionPhase = telemetry.tensionPhase;
    if (typeof telemetry.chordIsBorrowed === 'boolean') {
      this.chordIsBorrowed = telemetry.chordIsBorrowed;
    }

    this.phaseWheelRig.setPressureLevel(
      Math.max(this.sustainPedal * 0.75, this.chordTension * 0.65, this.analogPressure),
    );

    const rootPc = telemetry.chordRootRelPc ?? 0;
    const quality = telemetry.chordQuality ?? 'maj';
    const isBorrowed = Boolean(telemetry.chordIsBorrowed);
    const nextRoot = telemetry.nextChordRootRelPc ?? null;
    const nextQuality = telemetry.nextChordQuality ?? null;

    this.applyChordGeometryUpdate(rootPc, quality, isBorrowed, nextRoot, nextQuality);

    const activeMidiSet = new Set(telemetry.activeMidiNotes);
    for (let i = 0; i < this.melodyStates.length; i++) {
      if (this.activePointerMelody?.padIdx === i) continue;
      const pad = MELODY_PADS_20[i];
      const padMidi = pad20ToMidi(pad, this.homeTonicPc, this.rightOctaveShift);
      const baseMidi = pad20ToMidi(pad, this.homeTonicPc, 0);
      if (!activeMidiSet.has(padMidi) && !activeMidiSet.has(baseMidi)) {
        this.melodyStates[i].target = 0;
      }
    }
  }

  private applyChordGeometryUpdate(
    rootRelPc: number,
    quality: string,
    isBorrowed: boolean,
    nextRootRelPc: number | null,
    nextQuality: string | null,
  ): void {
    const currKey = `${this.homeTonicPc}:${rootRelPc}:${quality}:${isBorrowed}`;
    const nextKey =
      nextRootRelPc !== null && nextQuality
        ? `${this.homeTonicPc}:${nextRootRelPc}:${nextQuality}`
        : '';

    if (currKey === this.currChordKey && nextKey === this.nextChordKey) return;

    if (currKey !== this.currChordKey) {
      if (this.currChordGeom) {
        this.prevChordGeom = this.currChordGeom;
      }
      this.currChordGeom = resolveChordGeometry(
        rootRelPc,
        quality,
        isBorrowed,
        this.homeTonicPc,
        this.isMinorMode,
        this.prevChordGeom?.centroid ?? null,
      );
      this.currChordKey = currKey;

      this.activeChordHexSet.clear();
      for (const idx of this.currChordGeom.hexIndices) {
        this.activeChordHexSet.add(idx);
      }

      const shapeColor =
        this.currChordGeom.shapeType === 'borrowed_crimson'
          ? this.hexColorBorrowed
          : this.currChordGeom.shapeType === 'minor_tri'
            ? this.hexColorMinor
            : this.currChordGeom.shapeType === 'rhombus_7th'
              ? this.hexColorRhombus
              : this.hexColorMajor;

      for (let i = 0; i < this.hexStates.length; i++) {
        const st = this.hexStates[i];
        if (this.activeChordHexSet.has(i)) {
          st.target = Math.max(st.target, 0.24);
          st.glow = Math.max(st.glow, 0.65);
          st.glowColor.copy(shapeColor);
        } else if (this.activePointerHex?.hexIdx !== i) {
          st.target = 0;
        }
      }
    }

    if (nextKey !== this.nextChordKey) {
      this.nextChordKey = nextKey;
      this.nextChordGeom =
        nextRootRelPc !== null && nextQuality
          ? resolveChordGeometry(
              nextRootRelPc,
              nextQuality,
              false,
              this.homeTonicPc,
              this.isMinorMode,
              this.currChordGeom?.centroid ?? null,
            )
          : null;
    }

    this.harmonicOverlay.setChords(this.prevChordGeom, this.currChordGeom, this.nextChordGeom);
  }

  public setAnalogPressure(pressure: number, bend = 0): void {
    const prevP = this.analogPressure;
    this.analogPressure = Math.max(0, Math.min(1, pressure));
    this.analogBend = Math.max(-1, Math.min(1, bend));
    this.phaseWheelRig.setPressureLevel(
      Math.max(this.sustainPedal * 0.75, this.chordTension * 0.65, this.analogPressure),
    );
    this.phaseWheelRig.setAnalogInput(this.analogPressure, this.analogBend);
    if (this.analogPressure > prevP + 0.08) {
      this.activityEnergy = Math.min(1, this.activityEnergy + (this.analogPressure - prevP) * 0.55);
    }
  }

  public setShowEnergyRibbons(enabled: boolean): void {
    this.showEnergyRibbons = enabled;
    this.melodicArcs.group.visible = enabled;
  }

  public setBackdropPreset(preset: BackdropPreset): void {
    this.backdropPreset = preset;
    // Disable UnrealBloomPass cleanly in BOTH transparent AND chroma_green to avoid green halo bleed
    this.bloomPass.enabled = preset !== 'transparent' && preset !== 'chroma_green';

    if (preset === 'transparent') {
      this.scene.background = null;
      this.scene.fog = null;
      this.scene.environmentIntensity = 0.92;
      this.renderer.setClearColor(0x000000, 0);
      if (this.plinthMesh) this.plinthMesh.visible = false;
      if (this.contactShadowMesh) this.contactShadowMesh.visible = false;
      return;
    }
    if (preset === 'chroma_green') {
      this.scene.background = new THREE.Color(0x00b140);
      this.scene.fog = null;
      this.scene.environmentIntensity = 0.92;
      this.renderer.setClearColor(0x00b140, 1);
      if (this.plinthMesh) this.plinthMesh.visible = false;
      if (this.contactShadowMesh) this.contactShadowMesh.visible = false;
      return;
    }
    if (preset === 'studio_warm') {
      this.scene.background = new THREE.Color(0x130e0b);
      this.scene.fog = new THREE.FogExp2(0x130e0b, 0.025);
      this.scene.environmentIntensity = 0.84;
      this.renderer.setClearColor(0x130e0b, 1);
      if (this.plinthMesh) {
        this.plinthMesh.visible = true;
        (this.plinthMesh.material as THREE.MeshStandardMaterial).color.setHex(0x6e6258);
      }
      if (this.contactShadowMesh) this.contactShadowMesh.visible = true;
      return;
    }
    // concert_dark — moody charcoal cleft slate fading gracefully into studio depth (zero sharp horizon bar)
    this.scene.background = new THREE.Color(0x07090d);
    this.scene.fog = new THREE.FogExp2(0x07090d, 0.028);
    this.scene.environmentIntensity = 0.70;
    this.renderer.setClearColor(0x07090d, 1);
    if (this.plinthMesh) {
      this.plinthMesh.visible = true;
      (this.plinthMesh.material as THREE.MeshStandardMaterial).color.setHex(0x525864);
    }
    if (this.contactShadowMesh) this.contactShadowMesh.visible = true;
  }

  public setCameraPreset(preset: CameraPreset): void {
    const cfg = CAMERA_PRESETS[preset];
    if (!cfg) return;
    this.activeCameraGoal = {
      pos: new THREE.Vector3(...cfg.pos),
      target: new THREE.Vector3(...cfg.target),
    };
  }

  private raycastPointer(clientX: number, clientY: number): THREE.Intersection | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this._pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this._pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    this._raycaster.setFromCamera(this._pointer, this.camera);
    const hits = this._raycaster.intersectObjects(this.interactableMeshes, false);
    return hits.length > 0 ? hits[0] : null;
  }

  private bindPointerEvents(): void {
    const dom = this.renderer.domElement;

    const onPointerDown = (e: PointerEvent) => {
      if (e.button !== 0) return;
      const hit = this.raycastPointer(e.clientX, e.clientY);
      if (!hit) return;

      const data = hit.object.userData;
      if (data.interactType === 'phase_wheel' || data.interactType === 'pressure_strip') {
        e.stopPropagation();
        this.controls.enabled = false;
        this.draggingWheel = true;
        this.lastDragX = e.clientX;
        this.lastDragY = e.clientY;
        dom.style.cursor = 'grabbing';
        return;
      }

      if (data.interactType === 'hex_key') {
        e.stopPropagation();
        this.controls.enabled = false;
        const hexIdx = data.hexIndex as number;
        const key = TONNETZ_KEYS[hexIdx];
        if (key) {
          const mod = e.shiftKey ? 'parallel' : e.altKey ? 'seventh' : 'none';
          const trigger = buildChordTriggerFromHex(key, mod);
          const vel = e.shiftKey ? 104 : 88;
          this.activePointerHex = {
            rootRelPc: trigger.rootRelPc,
            quality: trigger.quality,
            hexIdx,
          };

          const st = this.hexStates[hexIdx];
          if (st) {
            st.target = 0.92;
            st.vel += 5.0;
            st.glow = 1.0;
            this.leftRipples.spawn(
              st.localX,
              0.215,
              st.localZ,
              trigger.isBorrowed ? 0xff4c5e : 0xffbe54,
              vel / 127,
            );
          }
          this.applyChordGeometryUpdate(
            trigger.rootRelPc,
            trigger.quality,
            trigger.isBorrowed,
            null,
            null,
          );
          if (this.currChordGeom) {
            this.chordSymbol = this.currChordGeom.symbol;
            this.romanNumeral = key.romanLabel;
            this.chordIsBorrowed = trigger.isBorrowed;
          }
          this.callbacks.onTriggerChordPad(trigger.rootRelPc, trigger.quality, vel, true);
        }
        return;
      }

      if (data.interactType === 'melody_key') {
        e.stopPropagation();
        this.controls.enabled = false;
        const padIdx = data.melodyIndex as number;
        const pad = MELODY_PADS_20[padIdx];
        if (pad) {
          const midi = pad20ToMidi(pad, this.homeTonicPc, this.rightOctaveShift);
          const velocity = e.shiftKey ? 114 : 92;
          this.activePointerMelody = { padIdx, midi };
          this.triggerLocalMelodyPadVisual(padIdx, velocity);
          this.callbacks.onDirectNote(midi, velocity, true);
        }
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      if (this.callbacks.onMouseBaton) {
        const now = performance.now();
        if (now - this.lastBatonSentAt >= 18) {
          const rect = dom.getBoundingClientRect();
          const xNorm = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
          const yNorm = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
          const dx = e.clientX - this.lastPointerX;
          const dy = e.clientY - this.lastPointerY;
          this.lastPointerX = e.clientX;
          this.lastPointerY = e.clientY;
          this.lastBatonSentAt = now;
          if (Math.abs(dx) > 0.2 || Math.abs(dy) > 0.2) {
            this.callbacks.onMouseBaton(
              dx,
              dy,
              xNorm,
              yNorm,
              0,
              (e.buttons & 1) !== 0,
              (e.buttons & 2) !== 0,
            );
          }
        }
      }

      if (this.draggingWheel) {
        const dy = this.lastDragY - e.clientY;
        const dx = e.clientX - this.lastDragX;
        this.lastDragX = e.clientX;
        this.lastDragY = e.clientY;
        const deltaPhase = dy * 0.0042 + dx * 0.0025;
        if (Math.abs(deltaPhase) > 0.0005) {
          this.phaseWheelRig.onPhasePulse(deltaPhase, 0.85);
          this.callbacks.onPhaseWheel(deltaPhase, 92);
        }
        return;
      }

      if (this.activePointerMelody) {
        const hit = this.raycastPointer(e.clientX, e.clientY);
        if (hit && hit.object.userData.interactType === 'melody_key') {
          const padIdx = hit.object.userData.melodyIndex as number;
          if (padIdx !== this.activePointerMelody.padIdx) {
            const prev = this.activePointerMelody;
            const prevState = this.melodyStates[prev.padIdx];
            if (prevState) prevState.target = 0;
            this.callbacks.onDirectNote(prev.midi, 0, false);

            const nextPad = MELODY_PADS_20[padIdx];
            if (nextPad) {
              const nextMidi = pad20ToMidi(nextPad, this.homeTonicPc, this.rightOctaveShift);
              const vel = 90;
              this.activePointerMelody = { padIdx, midi: nextMidi };
              this.triggerLocalMelodyPadVisual(padIdx, vel);
              this.callbacks.onDirectNote(nextMidi, vel, true);
            }
          }
        }
        return;
      }

      const hit = this.raycastPointer(e.clientX, e.clientY);
      const data = hit?.object.userData;
      this.hoveredHexIdx = data?.interactType === 'hex_key' ? (data.hexIndex as number) : null;
      this.hoveredMelodyIdx =
        data?.interactType === 'melody_key' ? (data.melodyIndex as number) : null;
      if (data?.interactType === 'phase_wheel' || data?.interactType === 'pressure_strip') {
        dom.style.cursor = 'ns-resize';
      } else if (hit) {
        dom.style.cursor = 'pointer';
      } else {
        dom.style.cursor = 'grab';
      }
    };

    const onPointerUp = () => {
      if (this.draggingWheel) {
        this.draggingWheel = false;
        this.controls.enabled = true;
        dom.style.cursor = 'grab';
      }
      if (this.activePointerHex) {
        const held = this.activePointerHex;
        this.activePointerHex = null;
        const st = this.hexStates[held.hexIdx];
        if (st) st.target = this.activeChordHexSet.has(held.hexIdx) ? 0.22 : 0;
        this.callbacks.onTriggerChordPad(held.rootRelPc, held.quality, 0, false);
        this.controls.enabled = true;
      }
      if (this.activePointerMelody) {
        const held = this.activePointerMelody;
        this.activePointerMelody = null;
        const st = this.melodyStates[held.padIdx];
        if (st) st.target = 0;
        this.callbacks.onDirectNote(held.midi, 0, false);
        this.controls.enabled = true;
      }
    };

    const onWheel = (e: WheelEvent) => {
      const hit = this.raycastPointer(e.clientX, e.clientY);
      const type = hit?.object?.userData?.interactType;
      if (type === 'phase_wheel' || type === 'pressure_strip' || e.shiftKey) {
        e.preventDefault();
        e.stopImmediatePropagation();
        const delta = -e.deltaY * 0.0014 + e.deltaX * 0.0009;
        if (Math.abs(delta) > 0.0004) {
          this.phaseWheelRig.onPhasePulse(delta, 0.8);
          this.callbacks.onPhaseWheel(delta, 88);
        }
      }
    };

    dom.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    dom.addEventListener('wheel', onWheel, { passive: false });

    this.cleanupPointers = () => {
      dom.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      dom.removeEventListener('wheel', onWheel);
    };
  }

  private cleanupPointers: () => void = () => {};

  private triggerLocalMelodyPadVisual(padIdx: number, velocity: number): void {
    const st = this.melodyStates[padIdx];
    if (!st) return;
    const velNorm = Math.max(0.2, Math.min(1, velocity / 127));
    st.target = Math.min(1, 0.5 + velNorm * 0.55);
    st.vel += 6.5 * velNorm;
    st.glow = 1.0;
    const palette = getInstrumentPalette(this.activeCategory);
    st.glowColor.setHex(palette.primaryHex);
    this.activityEnergy = Math.min(1, this.activityEnergy + 0.3);
    this.rightRipples.spawn(st.localX, 0.215, st.localZ, palette.primaryHex, velNorm);
    this.melodicArcs.onMelodyStrike(padIdx, velNorm, MELODY_PADS_20[padIdx]?.isAccidental ?? false, null);
  }

  private computeResponsiveFov(aspect: number): number {
    // Keep horizontal FOV >= ~59.5° across 16:10 / 16:9 / 21:9 so full-bleed Concert Mode never crops the outer wings
    const refTanHalfH = Math.tan(THREE.MathUtils.degToRad(30) * 0.5) * 2.14;
    const vFovDeg = THREE.MathUtils.radToDeg(2 * Math.atan(refTanHalfH / Math.max(0.85, aspect)));
    return Math.max(30, Math.min(48, vFovDeg));
  }

  public resize(width: number, height: number): void {
    if (this.disposed) return;
    const w = Math.max(width, 1);
    const h = Math.max(height, 1);
    const aspect = w / h;
    this.camera.aspect = aspect;
    this.camera.fov = this.computeResponsiveFov(aspect);
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.composer.setSize(w, h);
    this.bloomPass.setSize(w, h);
  }

  private animate = (): void => {
    if (this.disposed) return;
    this.rafId = window.requestAnimationFrame(this.animate);

    const now = performance.now();
    const dt = Math.min(0.05, Math.max(0.001, (now - this.lastFrameMs) * 0.001));
    this.lastFrameMs = now;

    if (this.pendingArcBatch.length > 0 && now - this.lastArcBatchAt > 18) {
      this.flushArcBatch();
    }

    if (this.activeCameraGoal) {
      const lerp = 1 - Math.exp(-dt * 4.8);
      this.camera.position.lerp(this.activeCameraGoal.pos, lerp);
      this.controls.target.lerp(this.activeCameraGoal.target, lerp);
      if (
        this.camera.position.distanceTo(this.activeCameraGoal.pos) < 0.025 &&
        this.controls.target.distanceTo(this.activeCameraGoal.target) < 0.025
      ) {
        this.activeCameraGoal = null;
      }
    }
    this.controls.update();

    const pressureFloor = 0.06 + this.analogPressure * 0.45;
    this.activityEnergy = Math.max(pressureFloor, this.activityEnergy * Math.pow(0.18, dt));
    this.currentAccentColor.lerp(this.targetAccentColor, 1 - Math.exp(-dt * 5.0));

    if (this.accentLight) {
      this.accentLight.color.copy(this.currentAccentColor);
      this.accentLight.intensity = 2.0 + this.activityEnergy * 3.8 + this.analogPressure * 2.2;
    }

    const stiffness = 280;
    const damping = 22;
    const smoothK = 1 - Math.exp(-dt * 8.5);
    const pressureGlowBoost = this.analogPressure * 0.48;

    for (let i = 0; i < this.hexStates.length; i++) {
      const st = this.hexStates[i];
      const force = (st.target - st.pos) * stiffness - st.vel * damping;
      st.vel += force * dt;
      st.pos = Math.max(0, Math.min(1.15, st.pos + st.vel * dt));
      st.group.position.y = st.baseY - st.pos * 0.048;

      const isHovered = this.hoveredHexIdx === i;
      const isChordMember = this.activeChordHexSet.has(i);
      const restGlow =
        st.target > 0.1
          ? Math.min(1.2, 0.65 + pressureGlowBoost)
          : isChordMember
            ? Math.min(0.95, 0.42 + pressureGlowBoost * 0.65)
            : isHovered
              ? Math.min(0.85, 0.24 + pressureGlowBoost * 0.5)
              : 0.03;
      st.glow += (restGlow - st.glow) * (1 - Math.exp(-dt * 6.5));

      const gMat = st.glowMesh.material as THREE.MeshBasicMaterial;
      gMat.color.copy(st.glowColor);
      gMat.opacity = Math.min(0.95, st.glow * 0.85);

      const cMat = st.capMesh.material as THREE.MeshPhysicalMaterial;
      cMat.color.lerp(st.baseCapColor, smoothK);
      cMat.emissive.copy(st.glowColor);
      cMat.emissiveIntensity = 0.02 + st.glow * 0.44;
    }

    for (let i = 0; i < this.melodyStates.length; i++) {
      const st = this.melodyStates[i];
      const force = (st.target - st.pos) * 320 - st.vel * 24;
      st.vel += force * dt;
      st.pos = Math.max(0, Math.min(1.15, st.pos + st.vel * dt));
      st.group.position.y = st.baseY - st.pos * 0.052;

      const isHovered = this.hoveredMelodyIdx === i;
      const baseWarmth = MELODY_PADS_20[i].isHomeRow ? 0.62 : 0.44;
      const targetGlow =
        st.target > 0.1
          ? Math.min(1.25, 1.0 + pressureGlowBoost * 0.55)
          : isHovered
            ? Math.min(1.0, 0.74 + pressureGlowBoost * 0.45)
            : baseWarmth + this.analogPressure * 0.16;
      st.glow += (targetGlow - st.glow) * (1 - Math.exp(-dt * 6.0));

      this.activePadGlowColor
        .copy(st.glowColor)
        .lerp(this.currentAccentColor, st.target > 0.1 ? 0.2 : 0.38);
      const gMat = st.glowMesh.material as THREE.MeshBasicMaterial;
      gMat.color.copy(this.activePadGlowColor);
      gMat.opacity = Math.min(1.0, st.glow * 1.05);

      const cMat = st.capMesh.material as THREE.MeshPhysicalMaterial;
      cMat.emissive.copy(this.activePadGlowColor);
      cMat.emissiveIntensity = 0.04 + Math.max(0, st.glow - 0.45) * 0.52;
    }

    this.tensionDisplay.update(dt, {
      locale: this.locale,
      tension: this.chordTension,
      tensionPhase: this.tensionPhase,
      chordSymbol: this.chordSymbol,
      romanNumeral: this.romanNumeral,
      isBorrowed: this.chordIsBorrowed,
      bpm: this.currentBpm,
      pedalDepth: this.sustainPedal,
      activityEnergy: this.activityEnergy,
      activeBranch: this.activeBranch,
      instrumentName: this.activeInstrumentName,
      instrumentCategory: this.activeCategory,
      leftRowColor: this.leftRowColor,
      rightOctaveShift: this.rightOctaveShift,
    });

    this.phaseWheelRig.update(dt);
    this.harmonicOverlay.update(dt);
    this.leftRipples.update(dt);
    this.rightRipples.update(dt);
    if (this.showEnergyRibbons) {
      this.melodicArcs.update(dt);
    }

    if (this.backdropPreset === 'transparent' || this.backdropPreset === 'chroma_green') {
      this.renderer.render(this.scene, this.camera);
    } else {
      this.composer.render();
    }
  };

  public dispose(): void {
    this.disposed = true;
    window.cancelAnimationFrame(this.rafId);
    this.cleanupPointers();
    this.controls.dispose();

    this.tensionDisplay.dispose();
    this.phaseWheelRig.dispose();
    this.harmonicOverlay.dispose();
    this.melodicArcs.dispose();
    this.leftRipples.dispose();
    this.rightRipples.dispose();

    for (const tex of this.ownedTextures) {
      tex.dispose();
    }
    this.envRenderTarget?.dispose();
    if (this.studioEnvMap && this.studioEnvMap !== this.envRenderTarget?.texture) {
      this.studioEnvMap.dispose();
    }

    this.scene.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.geometry?.dispose();
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        mats.forEach((m) => m?.dispose());
      }
    });

    this.composer.dispose();
    this.renderer.dispose();
    if (this.renderer.domElement.parentElement === this.container) {
      this.container.removeChild(this.renderer.domElement);
    }
  }
}
