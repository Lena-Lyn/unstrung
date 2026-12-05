import * as THREE from 'three';
import type { BranchKind, InstrumentCategory, Locale } from '../../types/protocol';
import { getInstrumentPalette } from './InstrumentPalette';
import type { TensionPhase } from './TonnetzGrid';

export interface TensionDisplayState {
  locale: Locale;
  tension: number;
  tensionPhase: TensionPhase | string;
  chordSymbol: string;
  romanNumeral: string;
  isBorrowed: boolean;
  bpm: number;
  pedalDepth: number;
  activityEnergy: number;
  activeBranch: BranchKind;
  instrumentName: string;
  instrumentCategory: InstrumentCategory;
  leftRowColor: number;
  rightOctaveShift: number;
}

const BRANCH_LABELS_ZH: Record<BranchKind, string> = {
  sparse: '极简疏朗',
  standard: '标准原谱',
  virtuoso: '华彩八度',
  dark_minor: '暗黑小调',
  jazz: '爵士色彩',
  baroque: '巴洛克对位',
  vamp_improv: '循环即兴',
};

const BRANCH_LABELS_EN: Record<BranchKind, string> = {
  sparse: 'Sparse',
  standard: 'Standard',
  virtuoso: 'Virtuoso',
  dark_minor: 'Dark Minor',
  jazz: 'Jazz',
  baroque: 'Baroque',
  vamp_improv: 'Vamp',
};

const PHASE_LABELS_ZH: Record<string, string> = {
  home: '基准 · 归位',
  departing: '偏离 · 延展',
  critical: '临界 · 属张力',
  borrowed: '借用 · 调式转换',
  resolving: '回归 · 收束',
};

const PHASE_LABELS_EN: Record<string, string> = {
  home: 'HOME · TONIC',
  departing: 'DEPARTING',
  critical: 'DOMINANT PEAK',
  borrowed: 'BORROWED SHIFT',
  resolving: 'RESOLVING',
};

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const n = parseInt(clean, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/**
 * Center Recessed Curved Brass-Bezel OLED Tension & Gravity Wave Display.
 * Renders multi-layered Gaussian harmonic tension waves + horizontal baseline + crisp technical readout.
 */
export class TensionDisplay {
  public readonly texture: THREE.CanvasTexture;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;

  private smoothTension = 0.22;
  private smoothEnergy = 0.0;
  private smoothShift = 0.0;
  private time = 0;
  private redrawAccum = 0;

  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = 1024;
    this.canvas.height = 512;
    this.ctx = this.canvas.getContext('2d')!;

    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.anisotropy = 8;

    this.redrawAccum = 1;
    this.update(0.016, {
      locale: 'zh-CN',
      tension: 0.24,
      tensionPhase: 'home',
      chordSymbol: 'C',
      romanNumeral: 'I',
      isBorrowed: false,
      bpm: 80,
      pedalDepth: 0.0,
      activityEnergy: 0.1,
      activeBranch: 'standard',
      instrumentName: 'Piano',
      instrumentCategory: 'keyboard',
      leftRowColor: 0,
      rightOctaveShift: 0,
    });
  }

  public update(dt: number, state: TensionDisplayState): void {
    this.time += dt;
    const k = 1 - Math.exp(-dt * 6.5);
    this.smoothTension += (Math.max(0, Math.min(1, state.tension)) - this.smoothTension) * k;
    const energy = Math.max(0, Math.min(1, state.activityEnergy));
    this.smoothEnergy += (energy - this.smoothEnergy) * (1 - Math.exp(-dt * 12));

    let targetShift = 0;
    if (state.tensionPhase === 'departing') targetShift = 0.065;
    else if (state.tensionPhase === 'critical') targetShift = 0.10;
    else if (state.tensionPhase === 'borrowed' || state.isBorrowed) targetShift = -0.095;
    else if (state.tensionPhase === 'resolving') targetShift = 0.025;
    this.smoothShift += (targetShift - this.smoothShift) * (1 - Math.exp(-dt * 4.5));

    this.redrawAccum += dt;
    if (this.redrawAccum < 0.016) return;
    this.redrawAccum = 0;

    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const palette = getInstrumentPalette(state.instrumentCategory);
    const [pr, pg, pb] = hexToRgb(palette.primaryCss);

    const bg = ctx.createRadialGradient(w * 0.5, h * 0.56, 30, w * 0.5, h * 0.62, w * 0.58);
    bg.addColorStop(0, '#07121b');
    bg.addColorStop(0.55, '#03060a');
    bg.addColorStop(1, '#010204');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const baseY = h * 0.74;
    ctx.strokeStyle = 'rgba(130, 214, 232, 0.26)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(w * 0.08, baseY);
    ctx.lineTo(w * 0.92, baseY);
    ctx.stroke();

    const isBorrowed = state.isBorrowed || state.tensionPhase === 'borrowed';
    const peakCenterX = w * (0.5 + this.smoothShift);
    const maxAmp = h * (0.34 + this.smoothTension * 0.24 + this.smoothEnergy * 0.14);
    const baseSigma = w * (0.112 - this.smoothTension * 0.016);

    const layers = [
      { scale: 0.36, sigmaMul: 1.32, lw: 1.4, alpha: 0.42, mode: 'base' },
      { scale: 0.50, sigmaMul: 1.22, lw: 1.6, alpha: 0.58, mode: 'base' },
      { scale: 0.66, sigmaMul: 1.12, lw: 1.9, alpha: 0.76, mode: 'mid' },
      { scale: 0.83, sigmaMul: 1.03, lw: 2.2, alpha: 0.90, mode: 'accent' },
      { scale: 1.0, sigmaMul: 0.94, lw: 2.9, alpha: 1.0, mode: 'crest' },
    ];

    ctx.save();
    ctx.globalCompositeOperation = 'lighter';

    for (let li = 0; li < layers.length; li++) {
      const layer = layers[li];
      const amp = maxAmp * layer.scale;
      const sigma = baseSigma * layer.sigmaMul;

      const strokeGrad = ctx.createLinearGradient(w * 0.08, 0, w * 0.92, 0);
      if (layer.mode === 'crest') {
        strokeGrad.addColorStop(0.0, `rgba(${pr}, ${pg}, ${pb}, 0.34)`);
        strokeGrad.addColorStop(
          0.32,
          isBorrowed ? 'rgba(255, 138, 128, 0.86)' : `rgba(${pr}, ${pg}, ${pb}, 0.88)`,
        );
        strokeGrad.addColorStop(
          0.5,
          isBorrowed ? 'rgba(255, 92, 108, 1.0)' : palette.secondaryCss,
        );
        strokeGrad.addColorStop(
          0.68,
          isBorrowed ? 'rgba(255, 165, 108, 0.86)' : `rgba(${pr}, ${pg}, ${pb}, 0.88)`,
        );
        strokeGrad.addColorStop(1.0, `rgba(${pr}, ${pg}, ${pb}, 0.34)`);
      } else if (layer.mode === 'accent') {
        strokeGrad.addColorStop(0.0, 'rgba(72, 206, 235, 0.25)');
        strokeGrad.addColorStop(
          0.5,
          isBorrowed ? 'rgba(255, 124, 96, 0.88)' : `rgba(${pr}, ${pg}, ${pb}, 0.88)`,
        );
        strokeGrad.addColorStop(1.0, 'rgba(72, 206, 235, 0.25)');
      } else {
        strokeGrad.addColorStop(0.0, `rgba(70, 198, 228, ${layer.alpha * 0.28})`);
        strokeGrad.addColorStop(0.5, `rgba(${Math.round((pr + 98) * 0.5)}, ${Math.round((pg + 232) * 0.5)}, ${Math.round((pb + 246) * 0.5)}, ${layer.alpha})`);
        strokeGrad.addColorStop(1.0, `rgba(70, 198, 228, ${layer.alpha * 0.28})`);
      }

      ctx.strokeStyle = strokeGrad;
      ctx.lineWidth = layer.lw;
      ctx.shadowColor =
        layer.mode === 'crest'
          ? isBorrowed
            ? 'rgba(255, 86, 98, 0.92)'
            : `rgba(${pr}, ${pg}, ${pb}, 0.90)`
          : 'rgba(84, 228, 255, 0.6)';
      ctx.shadowBlur = layer.mode === 'crest' ? 18 : 10;

      ctx.beginPath();
      const samples = 130;
      for (let i = 0; i <= samples; i++) {
        const u = i / samples;
        const x = w * (0.06 + u * 0.88);
        const dx = (x - peakCenterX) / sigma;
        const gauss = Math.exp(-0.5 * dx * dx);
        const shimmer =
          Math.sin(u * 18 - this.time * (3.6 + li * 0.6) + li * 1.1) *
          (1.8 + this.smoothEnergy * 13) *
          gauss;
        const y = baseY - amp * gauss + shimmer;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      if (layer.mode === 'crest') {
        ctx.lineTo(w * 0.94, baseY);
        ctx.lineTo(w * 0.06, baseY);
        ctx.closePath();
        const fillGrad = ctx.createLinearGradient(0, baseY - amp, 0, baseY);
        fillGrad.addColorStop(
          0,
          isBorrowed ? 'rgba(255, 92, 108, 0.19)' : `rgba(${pr}, ${pg}, ${pb}, 0.18)`,
        );
        fillGrad.addColorStop(0.55, 'rgba(72, 212, 240, 0.07)');
        fillGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
        ctx.fillStyle = fillGrad;
        ctx.shadowBlur = 0;
        ctx.fill();
      }
    }
    ctx.restore();

    // Clean minimal bottom-chord telemetry strip (zero curved-rim text distortion)
    const isEn = state.locale === 'en-US';
    const phaseDict = isEn ? PHASE_LABELS_EN : PHASE_LABELS_ZH;
    const phaseText = phaseDict[state.tensionPhase] ?? (isEn ? 'HOME' : '基准');
    const branchLabel = (isEn ? BRANCH_LABELS_EN : BRANCH_LABELS_ZH)[state.activeBranch] ?? 'Standard';
    ctx.textBaseline = 'middle';

    ctx.textAlign = 'left';
    ctx.fillStyle = isBorrowed ? '#ff8e96' : 'rgba(246, 224, 178, 0.92)';
    ctx.font = '600 22px "Inter", -apple-system, sans-serif';
    ctx.fillText(`${state.chordSymbol || 'C'}  ${state.romanNumeral || 'I'}`, w * 0.16, h * 0.865);

    ctx.textAlign = 'center';
    ctx.fillStyle = 'rgba(156, 214, 232, 0.72)';
    ctx.font = '500 16px "Inter", -apple-system, sans-serif';
    ctx.fillText(`${phaseText} · ${branchLabel}`, w * 0.52, h * 0.868);

    ctx.textAlign = 'right';
    ctx.fillStyle = 'rgba(232, 204, 152, 0.76)';
    ctx.font = '500 16px "JetBrains Mono", monospace';
    ctx.fillText(`${Math.round(state.bpm)} BPM`, w * 0.84, h * 0.868);

    this.texture.needsUpdate = true;
  }

  public dispose(): void {
    this.texture.dispose();
  }
}
