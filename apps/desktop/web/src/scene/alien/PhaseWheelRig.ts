import * as THREE from 'three';
import {
  PHASE_WHEEL_X,
  PHASE_WHEEL_Z,
  PRESSURE_RIBBON_X,
  PRESSURE_RIBBON_Z,
} from './ChassisGeometry';
import { createKnurledBrassTextures } from './ProceduralTextures';

interface SparkParticle {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  life: number;
  maxLife: number;
}

/**
 * Bottom-Left Precision Knurled Brass Continuous Phase-Arpeggio Scroll Wheel
 * + Recessed Liquid-Gold Continuous Pressure Strip & 3D Spark Emitter.
 * Placed strictly in the dedicated lower-front left brass apron at z = +2.35
 * (>= 0.60 units clear of the lowest Tonnetz hex collar — ZERO overlap!).
 */
export class PhaseWheelRig {
  public readonly group = new THREE.Group();
  public readonly wheelHitMesh: THREE.Mesh;
  public readonly ribbonHitMesh: THREE.Mesh;

  private readonly wheelMesh: THREE.Mesh;
  private readonly ribbonCanvas: HTMLCanvasElement;
  private readonly ribbonCtx: CanvasRenderingContext2D;
  private readonly ribbonTexture: THREE.CanvasTexture;
  private readonly stripMat: THREE.MeshBasicMaterial;
  private readonly sparkSprite: THREE.CanvasTexture;
  private readonly knurlTextures: ReturnType<typeof createKnurledBrassTextures>;

  private readonly particles: SparkParticle[] = [];
  private readonly sparkGeom: THREE.BufferGeometry;
  private readonly sparkPositions: Float32Array;
  private readonly sparkColors: Float32Array;
  private readonly maxSparks = 72;

  private wheelAngle = 0;
  private phase = 0.25;
  private phaseVel = 0;
  private energyGlow = 0.25;
  private pressureLevel = 0.25;
  private analogForce = 0;
  private analogBend = 0;
  private lastAnalogSparkAt = 0;
  private time = 0;
  private ribbonAccum = 0;

  constructor(brassMaterial: THREE.MeshStandardMaterial) {
    const housingMat = new THREE.MeshStandardMaterial({
      color: 0x0e0c09,
      metalness: 0.65,
      roughness: 0.42,
    });

    const wheelX = PHASE_WHEEL_X;
    const wheelZ = PHASE_WHEEL_Z;

    // Precision milled recessed slot & chunky champagne-brass roller matching concept_hero_3q.jpg
    const wheelWell = new THREE.Mesh(new THREE.BoxGeometry(0.60, 0.11, 1.16), housingMat);
    wheelWell.position.set(wheelX, 0.058, wheelZ);
    this.group.add(wheelWell);

    const collar = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.045, 1.24), brassMaterial);
    collar.position.set(wheelX, 0.025, wheelZ);
    this.group.add(collar);

    this.knurlTextures = createKnurledBrassTextures();
    this.knurlTextures.map.repeat.set(3.0, 1.6);
    this.knurlTextures.bumpMap.repeat.set(3.0, 1.6);
    const wheelMat = new THREE.MeshStandardMaterial({
      map: this.knurlTextures.map,
      bumpMap: this.knurlTextures.bumpMap,
      bumpScale: 0.042,
      metalness: 0.90,
      roughness: 0.24,
      color: 0xf0deb6,
      envMapIntensity: 1.35,
    });

    const wheelGeom = new THREE.CylinderGeometry(0.255, 0.255, 1.02, 44, 1);
    wheelGeom.rotateX(Math.PI / 2);
    this.wheelMesh = new THREE.Mesh(wheelGeom, wheelMat);
    this.wheelMesh.position.set(wheelX, 0.175, wheelZ);
    this.wheelMesh.castShadow = true;
    this.wheelMesh.receiveShadow = true;
    this.group.add(this.wheelMesh);

    const capGeom = new THREE.CylinderGeometry(0.268, 0.268, 0.055, 36);
    capGeom.rotateX(Math.PI / 2);
    const capFront = new THREE.Mesh(capGeom, brassMaterial);
    capFront.position.set(0, 0, 0.51);
    const capBack = new THREE.Mesh(capGeom, brassMaterial);
    capBack.position.set(0, 0, -0.51);
    this.wheelMesh.add(capFront, capBack);

    const hitMat = new THREE.MeshBasicMaterial({
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });
    this.wheelHitMesh = new THREE.Mesh(new THREE.BoxGeometry(0.76, 0.44, 1.26), hitMat);
    this.wheelHitMesh.position.set(wheelX, 0.18, wheelZ);
    this.wheelHitMesh.userData = { interactType: 'phase_wheel' };
    this.group.add(this.wheelHitMesh);

    // Wide recessed amber-gold glass expression ribbon nestled directly under row +3
    const ribbonX = PRESSURE_RIBBON_X;
    const ribbonZ = PRESSURE_RIBBON_Z;
    const ribbonFrame = new THREE.Mesh(new THREE.BoxGeometry(2.48, 0.055, 0.30), brassMaterial);
    ribbonFrame.position.set(ribbonX, 0.032, ribbonZ);
    this.group.add(ribbonFrame);

    const ribbonWell = new THREE.Mesh(new THREE.BoxGeometry(2.38, 0.05, 0.22), housingMat);
    ribbonWell.position.set(ribbonX, 0.048, ribbonZ);
    this.group.add(ribbonWell);

    this.ribbonCanvas = document.createElement('canvas');
    this.ribbonCanvas.width = 512;
    this.ribbonCanvas.height = 96;
    this.ribbonCtx = this.ribbonCanvas.getContext('2d')!;
    this.ribbonTexture = new THREE.CanvasTexture(this.ribbonCanvas);
    this.ribbonTexture.colorSpace = THREE.SRGBColorSpace;

    this.stripMat = new THREE.MeshBasicMaterial({
      map: this.ribbonTexture,
      transparent: true,
      opacity: 1.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    });
    const stripMesh = new THREE.Mesh(new THREE.PlaneGeometry(2.34, 0.20), this.stripMat);
    stripMesh.rotation.x = -Math.PI / 2;
    stripMesh.position.set(ribbonX, 0.080, ribbonZ);
    this.group.add(stripMesh);

    this.ribbonHitMesh = new THREE.Mesh(new THREE.BoxGeometry(2.50, 0.24, 0.34), hitMat);
    this.ribbonHitMesh.position.set(ribbonX, 0.09, ribbonZ);
    this.ribbonHitMesh.userData = { interactType: 'pressure_strip' };
    this.group.add(this.ribbonHitMesh);

    // 3D Liquid-Gold Spark Particle Emitter
    this.sparkPositions = new Float32Array(this.maxSparks * 3);
    this.sparkColors = new Float32Array(this.maxSparks * 3);
    this.sparkGeom = new THREE.BufferGeometry();
    this.sparkGeom.setAttribute('position', new THREE.BufferAttribute(this.sparkPositions, 3));
    this.sparkGeom.setAttribute('color', new THREE.BufferAttribute(this.sparkColors, 3));

    this.sparkSprite = this.createSparkSpriteTexture();
    const sparkMat = new THREE.PointsMaterial({
      size: 0.14,
      map: this.sparkSprite,
      vertexColors: true,
      transparent: true,
      opacity: 0.95,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    });
    const sparkPoints = new THREE.Points(this.sparkGeom, sparkMat);
    sparkPoints.frustumCulled = false;
    this.group.add(sparkPoints);

    this.paintRibbonCanvas();
  }

  private createSparkSpriteTexture(): THREE.CanvasTexture {
    const c = document.createElement('canvas');
    c.width = 64;
    c.height = 64;
    const ctx = c.getContext('2d')!;
    const g = ctx.createRadialGradient(32, 32, 1, 32, 32, 30);
    g.addColorStop(0.0, 'rgba(255, 250, 232, 1.0)');
    g.addColorStop(0.32, 'rgba(255, 198, 92, 0.92)');
    g.addColorStop(0.7, 'rgba(255, 134, 42, 0.35)');
    g.addColorStop(1.0, 'rgba(255, 100, 20, 0.0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 64, 64);
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    return t;
  }

  public setPressureLevel(level: number): void {
    this.pressureLevel = Math.max(0, Math.min(1, level));
  }

  public setAnalogInput(force: number, bend: number): void {
    this.analogForce = Math.max(0, Math.min(1, force));
    this.analogBend = Math.max(-1, Math.min(1, bend));
    if (this.analogForce > 0.04) {
      this.energyGlow = Math.max(this.energyGlow, 0.32 + this.analogForce * 0.68);
      if (this.analogForce > 0.35 && this.time - this.lastAnalogSparkAt > 0.09) {
        this.lastAnalogSparkAt = this.time;
        const posNorm = Math.max(0.05, Math.min(0.95, this.phase + this.analogBend * 0.22));
        const baseX = PRESSURE_RIBBON_X - 1.15 + posNorm * 2.3;
        const count = this.analogForce > 0.72 ? 3 : 1;
        for (let i = 0; i < count; i++) {
          if (this.particles.length >= this.maxSparks) this.particles.shift();
          this.particles.push({
            x: baseX + (Math.random() - 0.5) * 0.14,
            y: 0.12 + Math.random() * 0.04,
            z: PRESSURE_RIBBON_Z + (Math.random() - 0.5) * 0.07,
            vx: (Math.random() - 0.5) * 0.55 + this.analogBend * 0.6,
            vy: 0.26 + this.analogForce * 0.45,
            vz: (Math.random() - 0.5) * 0.16,
            life: 0,
            maxLife: 0.35 + Math.random() * 0.35,
          });
        }
      }
    }
  }

  public onPhasePulse(delta: number, sparkIntensity: number): void {
    this.phase = ((this.phase + delta) % 1 + 1) % 1;
    this.phaseVel = Math.max(Math.abs(delta) * 18, this.phaseVel);
    if (sparkIntensity > 0.05) {
      this.energyGlow = Math.min(1.0, this.energyGlow + sparkIntensity * 0.55);
      const count = Math.max(2, Math.round(sparkIntensity * 7));
      const baseX = PRESSURE_RIBBON_X - 1.15 + this.phase * 2.3;
      for (let i = 0; i < count; i++) {
        if (this.particles.length >= this.maxSparks) this.particles.shift();
        this.particles.push({
          x: baseX + (Math.random() - 0.5) * 0.16,
          y: 0.12 + Math.random() * 0.04,
          z: PRESSURE_RIBBON_Z + (Math.random() - 0.5) * 0.08,
          vx: (0.45 + Math.random() * 0.95) * (delta >= 0 ? 1 : -1),
          vy: 0.24 + Math.random() * 0.52,
          vz: (Math.random() - 0.5) * 0.18,
          life: 0,
          maxLife: 0.45 + Math.random() * 0.55,
        });
      }
    }
  }

  public update(dt: number): void {
    this.time += dt;
    this.phaseVel *= Math.pow(0.05, dt);
    const floorGlow = 0.22 + Math.max(this.pressureLevel * 0.55, this.analogForce * 0.78);
    this.energyGlow = Math.max(floorGlow, this.energyGlow * Math.pow(0.18, dt));

    this.wheelAngle += (this.phaseVel * 3.8 + 0.08) * dt;
    this.wheelMesh.rotation.z = this.wheelAngle;

    let writeIdx = 0;
    for (let i = 0; i < this.particles.length; i++) {
      const p = this.particles[i];
      p.life += dt;
      if (p.life < p.maxLife) {
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.z += p.vz * dt;
        p.vy -= 0.72 * dt;
        this.particles[writeIdx++] = p;
      }
    }
    this.particles.length = writeIdx;

    for (let i = 0; i < this.maxSparks; i++) {
      const p = this.particles[i];
      if (p) {
        const fade = Math.pow(1 - p.life / p.maxLife, 1.4);
        this.sparkPositions[i * 3] = p.x;
        this.sparkPositions[i * 3 + 1] = p.y;
        this.sparkPositions[i * 3 + 2] = p.z;
        this.sparkColors[i * 3] = 1.65 * fade;
        this.sparkColors[i * 3 + 1] = 1.15 * fade;
        this.sparkColors[i * 3 + 2] = 0.42 * fade;
      } else {
        this.sparkPositions[i * 3] = 0;
        this.sparkPositions[i * 3 + 1] = -20;
        this.sparkPositions[i * 3 + 2] = 0;
        this.sparkColors[i * 3] = 0;
        this.sparkColors[i * 3 + 1] = 0;
        this.sparkColors[i * 3 + 2] = 0;
      }
    }
    this.sparkGeom.attributes.position.needsUpdate = true;
    this.sparkGeom.attributes.color.needsUpdate = true;

    this.ribbonAccum += dt;
    if (this.ribbonAccum >= 0.016) {
      this.ribbonAccum = 0;
      this.paintRibbonCanvas();
    }
  }

  private paintRibbonCanvas(): void {
    const ctx = this.ribbonCtx;
    const w = this.ribbonCanvas.width;
    const h = this.ribbonCanvas.height;
    ctx.clearRect(0, 0, w, h);

    const cursorNorm = Math.max(
      0.05,
      Math.min(0.95, this.phase + (this.analogForce > 0.02 ? this.analogBend * 0.22 : 0)),
    );
    const bed = ctx.createLinearGradient(0, 0, w, 0);
    bed.addColorStop(0.0, 'rgba(255, 136, 36, 0.16)');
    bed.addColorStop(cursorNorm, `rgba(255, 202, 92, ${0.44 + this.energyGlow * 0.46})`);
    bed.addColorStop(1.0, 'rgba(255, 128, 30, 0.16)');
    ctx.fillStyle = bed;
    ctx.fillRect(0, 0, w, h);

    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    for (let pass = 0; pass < 2; pass++) {
      ctx.beginPath();
      const amp = (pass === 0 ? 18 : 12) * (0.55 + this.energyGlow * 0.65);
      for (let i = 0; i <= 80; i++) {
        const u = i / 80;
        const x = u * w;
        const env = Math.sin(u * Math.PI);
        const y =
          h * 0.5 +
          Math.sin(u * Math.PI * 3.2 - this.time * 4.8 + pass * 1.4) * amp * env;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle =
        pass === 0
          ? `rgba(255, 186, 68, ${0.65 + this.energyGlow * 0.35})`
          : `rgba(255, 240, 186, ${0.8 + this.energyGlow * 0.2})`;
      ctx.lineWidth = pass === 0 ? 9 : 3.2;
      ctx.shadowColor = 'rgba(255, 174, 48, 0.95)';
      ctx.shadowBlur = pass === 0 ? 18 : 8;
      ctx.stroke();
    }

    const bx = 20 + cursorNorm * (w - 40);
    const bg = ctx.createRadialGradient(bx, h * 0.5, 2, bx, h * 0.5, 36 + this.analogForce * 14);
    bg.addColorStop(0, 'rgba(255, 252, 234, 1.0)');
    bg.addColorStop(0.4, 'rgba(255, 198, 86, 0.85)');
    bg.addColorStop(1, 'rgba(255, 140, 32, 0)');
    ctx.fillStyle = bg;
    ctx.beginPath();
    ctx.arc(bx, h * 0.5, 36, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    this.ribbonTexture.needsUpdate = true;
  }

  public dispose(): void {
    this.ribbonTexture.dispose();
    this.sparkSprite.dispose();
    this.sparkGeom.dispose();
    this.knurlTextures.map.dispose();
    this.knurlTextures.bumpMap.dispose();
  }
}
