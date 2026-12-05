import * as THREE from 'three';

export interface MaterialTextureSet {
  map: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
  roughnessMap?: THREE.CanvasTexture;
}

/**
 * Rich, warm dark Makassar-ebony / espresso-walnut woodgrain textures placed under
 * glossy glossy dark-walnut piano lacquer (`#120906` / `#2c160c` / `#442313` / `#1b0e08`).
 */
export function createEbonyWalnutLacquerTextures(): MaterialTextureSet {
  const w = 1024;
  const h = 1024;

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = w;
  albedoCanvas.height = h;
  const ctx = albedoCanvas.getContext('2d')!;

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = w;
  bumpCanvas.height = h;
  const bCtx = bumpCanvas.getContext('2d')!;

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = w;
  roughCanvas.height = h;
  const rCtx = roughCanvas.getContext('2d')!;

  // Rich warm dark espresso-walnut base gradient so woodgrain clearly reads under mirror clearcoat
  const baseGrad = ctx.createLinearGradient(0, 0, 0, h);
  baseGrad.addColorStop(0.0, '#120906');
  baseGrad.addColorStop(0.24, '#2b150b');
  baseGrad.addColorStop(0.50, '#1b0e08');
  baseGrad.addColorStop(0.76, '#361b0e');
  baseGrad.addColorStop(1.0, '#120906');
  ctx.fillStyle = baseGrad;
  ctx.fillRect(0, 0, w, h);

  bCtx.fillStyle = '#808080';
  bCtx.fillRect(0, 0, w, h);

  rCtx.fillStyle = '#2d2d2d';
  rCtx.fillRect(0, 0, w, h);

  let seed = 0x51a9c3;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  // Bold Makassar-ebony & warm walnut heartwood cathedral figure bands
  for (let i = 0; i < 96; i++) {
    const yBase = (i / 96) * h + (nextRand() - 0.5) * 14;
    const bandWidth = 6 + nextRand() * 24;
    const waveAmp = 10 + nextRand() * 32;
    const waveFreq = 0.004 + nextRand() * 0.008;
    const wavePhase = nextRand() * Math.PI * 2;
    const isWarmStreak = nextRand() > 0.36;

    ctx.beginPath();
    for (let x = 0; x <= w; x += 20) {
      const cathedral =
        Math.sin(x * waveFreq + wavePhase) * waveAmp +
        Math.cos(x * waveFreq * 0.43 - wavePhase * 0.7) * (waveAmp * 0.55);
      const y = yBase + cathedral;
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }

    if (isWarmStreak) {
      const alpha = 0.34 + nextRand() * 0.44;
      ctx.strokeStyle =
        nextRand() > 0.45
          ? `rgba(68, 35, 19, ${alpha.toFixed(3)})` // #442313 warm chestnut-walnut figure
          : `rgba(44, 22, 12, ${alpha.toFixed(3)})`; // #2c160c rich walnut band
    } else {
      const alpha = 0.42 + nextRand() * 0.48;
      ctx.strokeStyle =
        nextRand() > 0.5
          ? `rgba(18, 9, 6, ${alpha.toFixed(3)})` // #120906 dark Makassar streak
          : `rgba(27, 14, 8, ${alpha.toFixed(3)})`; // #1b0e08 espresso grain
    }
    ctx.lineWidth = bandWidth;
    ctx.lineCap = 'round';
    ctx.stroke();
  }

  // Fine quarter-sawn woodgrain fibers & subtle mineral pores
  for (let i = 0; i < 2000; i++) {
    const y = nextRand() * h;
    const x = nextRand() * w;
    const len = 80 + nextRand() * 300;
    const drift = (nextRand() - 0.5) * 9;
    const warm = nextRand() > 0.40;
    const alpha = 0.12 + nextRand() * 0.26;

    ctx.strokeStyle = warm
      ? `rgba(82, 43, 23, ${alpha.toFixed(3)})`
      : `rgba(14, 7, 4, ${(alpha * 1.15).toFixed(3)})`;
    ctx.lineWidth = 0.8 + nextRand() * 1.8;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.quadraticCurveTo(x + len * 0.5, y + drift * 0.6, x + len, y + drift);
    ctx.stroke();

    if (i % 3 === 0) {
      const bv = warm ? 142 : 114;
      bCtx.strokeStyle = `rgba(${bv}, ${bv}, ${bv}, 0.28)`;
      bCtx.lineWidth = 0.9;
      bCtx.beginPath();
      bCtx.moveTo(x, y);
      bCtx.lineTo(x + len * 0.8, y + drift * 0.7);
      bCtx.stroke();

      const rv = warm ? 56 : 32;
      rCtx.strokeStyle = `rgba(${rv}, ${rv}, ${rv}, 0.28)`;
      rCtx.lineWidth = 1.0;
      rCtx.beginPath();
      rCtx.moveTo(x, y);
      rCtx.lineTo(x + len * 0.8, y + drift * 0.7);
      rCtx.stroke();
    }
  }

  const map = new THREE.CanvasTexture(albedoCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.anisotropy = 8;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.wrapS = bumpMap.wrapT = THREE.RepeatWrapping;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = roughnessMap.wrapT = THREE.RepeatWrapping;

  return { map, bumpMap, roughnessMap };
}

export function createBrushedBrassTextures(): MaterialTextureSet {
  const w = 1024;
  const h = 1024;

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = w;
  albedoCanvas.height = h;
  const ctx = albedoCanvas.getContext('2d')!;

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = w;
  bumpCanvas.height = h;
  const bCtx = bumpCanvas.getContext('2d')!;

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = w;
  roughCanvas.height = h;
  const rCtx = roughCanvas.getContext('2d')!;

  // Bright, luxury brushed pale champagne-gold sheet matching concept_hero_3q.jpg & concept_topdown.jpg
  const grad = ctx.createLinearGradient(0, 0, w, h * 0.7);
  grad.addColorStop(0.0, '#efe1be');
  grad.addColorStop(0.38, '#e4cf9f');
  grad.addColorStop(0.72, '#f1e3c2');
  grad.addColorStop(1.0, '#d8be88');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  // Gentle metallic studio light sheen across plate
  const radial = ctx.createRadialGradient(w * 0.46, h * 0.42, w * 0.06, w * 0.5, h * 0.5, w * 0.68);
  radial.addColorStop(0.0, 'rgba(255, 250, 236, 0.16)');
  radial.addColorStop(0.65, 'rgba(236, 212, 162, 0.03)');
  radial.addColorStop(1.0, 'rgba(148, 122, 76, 0.10)');
  ctx.fillStyle = radial;
  ctx.fillRect(0, 0, w, h);

  bCtx.fillStyle = '#808080';
  bCtx.fillRect(0, 0, w, h);

  rCtx.fillStyle = '#3c3c3c';
  rCtx.fillRect(0, 0, w, h);

  let seed = 0x7c3119;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  // Continuous ultra-fine horizontal brushed satin micro-grain spanning full sheet width
  for (let i = 0; i < 8200; i++) {
    const y = nextRand() * h;
    const x = nextRand() * w;
    const len = 140 + nextRand() * 760;
    const bright = nextRand() > 0.48;
    const alpha = 0.022 + nextRand() * 0.055;

    ctx.strokeStyle = bright
      ? `rgba(255, 251, 238, ${alpha.toFixed(3)})`
      : `rgba(138, 110, 62, ${(alpha * 0.8).toFixed(3)})`;
    ctx.lineWidth = 0.45 + nextRand() * 0.75;
    ctx.beginPath();
    ctx.moveTo(x - len * 0.5, y);
    ctx.lineTo(x + len * 0.5, y + (nextRand() - 0.5) * 0.45);
    ctx.stroke();

    const bv = bright ? 162 : 98;
    bCtx.strokeStyle = `rgba(${bv}, ${bv}, ${bv}, ${(alpha * 1.4).toFixed(3)})`;
    bCtx.lineWidth = 0.6;
    bCtx.beginPath();
    bCtx.moveTo(x - len * 0.5, y);
    bCtx.lineTo(x + len * 0.5, y);
    bCtx.stroke();

    const rv = bright ? 52 : 92;
    rCtx.strokeStyle = `rgba(${rv}, ${rv}, ${rv}, ${(alpha * 1.2).toFixed(3)})`;
    rCtx.beginPath();
    rCtx.moveTo(x - len * 0.5, y);
    rCtx.lineTo(x + len * 0.5, y);
    rCtx.stroke();
  }

  const map = new THREE.CanvasTexture(albedoCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.ClampToEdgeWrapping;
  map.repeat.set(1, 1);
  map.anisotropy = 8;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.wrapS = bumpMap.wrapT = THREE.ClampToEdgeWrapping;
  bumpMap.repeat.set(1, 1);

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = roughnessMap.wrapT = THREE.ClampToEdgeWrapping;
  roughnessMap.repeat.set(1, 1);

  return { map, bumpMap, roughnessMap };
}

export function createKnurledBrassTextures(): MaterialTextureSet {
  const w = 512;
  const h = 512;

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = w;
  albedoCanvas.height = h;
  const ctx = albedoCanvas.getContext('2d')!;

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = w;
  bumpCanvas.height = h;
  const bCtx = bumpCanvas.getContext('2d')!;

  ctx.fillStyle = '#c8ae7d';
  ctx.fillRect(0, 0, w, h);
  bCtx.fillStyle = '#383838';
  bCtx.fillRect(0, 0, w, h);

  const cols = 32;
  const rows = 20;
  const cw = w / cols;
  const ch = h / rows;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const cx = (c + 0.5) * cw;
      const cy = (r + 0.5) * ch;

      const g = ctx.createRadialGradient(cx - cw * 0.12, cy - ch * 0.12, 1, cx, cy, cw * 0.65);
      g.addColorStop(0, '#f3e2bc');
      g.addColorStop(0.55, '#c4a774');
      g.addColorStop(1, '#5d4a2c');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.moveTo(cx, cy - ch * 0.48);
      ctx.lineTo(cx + cw * 0.48, cy);
      ctx.lineTo(cx, cy + ch * 0.48);
      ctx.lineTo(cx - cw * 0.48, cy);
      ctx.closePath();
      ctx.fill();

      const bg = bCtx.createRadialGradient(cx, cy, 0.5, cx, cy, cw * 0.52);
      bg.addColorStop(0, '#ffffff');
      bg.addColorStop(0.6, '#a0a0a0');
      bg.addColorStop(1, '#151515');
      bCtx.fillStyle = bg;
      bCtx.beginPath();
      bCtx.moveTo(cx, cy - ch * 0.46);
      bCtx.lineTo(cx + cw * 0.46, cy);
      bCtx.lineTo(cx, cy + ch * 0.46);
      bCtx.lineTo(cx - cw * 0.46, cy);
      bCtx.closePath();
      bCtx.fill();
    }
  }

  const map = new THREE.CanvasTexture(albedoCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.anisotropy = 8;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.wrapS = bumpMap.wrapT = THREE.RepeatWrapping;

  return { map, bumpMap };
}

export function createMuseumSlateTextures(): MaterialTextureSet {
  const w = 1024;
  const h = 1024;

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = w;
  albedoCanvas.height = h;
  const ctx = albedoCanvas.getContext('2d')!;

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = w;
  bumpCanvas.height = h;
  const bCtx = bumpCanvas.getContext('2d')!;

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = w;
  roughCanvas.height = h;
  const rCtx = roughCanvas.getContext('2d')!;

  ctx.fillStyle = '#14171c';
  ctx.fillRect(0, 0, w, h);
  bCtx.fillStyle = '#7c7c7c';
  bCtx.fillRect(0, 0, w, h);
  rCtx.fillStyle = '#b4b4b4';
  rCtx.fillRect(0, 0, w, h);

  let seed = 0x229b41;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  for (let i = 0; i < 480; i++) {
    const x = nextRand() * w;
    const y = nextRand() * h;
    const rx = 30 + nextRand() * 190;
    const ry = 10 + nextRand() * 55;
    const angle = (nextRand() - 0.5) * 0.25;
    const shade = 16 + Math.floor(nextRand() * 20);
    const alpha = 0.08 + nextRand() * 0.16;

    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    ctx.fillStyle = `rgba(${shade}, ${shade + 3}, ${shade + 7}, ${alpha.toFixed(3)})`;
    ctx.beginPath();
    ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    const bv = 85 + Math.floor(nextRand() * 85);
    bCtx.save();
    bCtx.translate(x, y);
    bCtx.rotate(angle);
    bCtx.fillStyle = `rgba(${bv}, ${bv}, ${bv}, ${(alpha * 1.1).toFixed(3)})`;
    bCtx.beginPath();
    bCtx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
    bCtx.fill();
    bCtx.restore();

    const rv = 135 + Math.floor(nextRand() * 85);
    rCtx.save();
    rCtx.translate(x, y);
    rCtx.rotate(angle);
    rCtx.fillStyle = `rgba(${rv}, ${rv}, ${rv}, ${alpha.toFixed(3)})`;
    rCtx.beginPath();
    rCtx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
    rCtx.fill();
    rCtx.restore();
  }

  for (let i = 0; i < 9000; i++) {
    const x = nextRand() * w;
    const y = nextRand() * h;
    const v = 14 + Math.floor(nextRand() * 34);
    ctx.fillStyle = `rgba(${v}, ${v + 2}, ${v + 5}, 0.28)`;
    ctx.fillRect(x, y, 2, 1.5);
    const bv = 75 + Math.floor(nextRand() * 105);
    bCtx.fillStyle = `rgba(${bv}, ${bv}, ${bv}, 0.25)`;
    bCtx.fillRect(x, y, 2, 1.5);
  }

  for (let i = 0; i < 65; i++) {
    let x = nextRand() * w;
    let y = nextRand() * h;
    ctx.strokeStyle = `rgba(38, 44, 54, ${(0.14 + nextRand() * 0.14).toFixed(3)})`;
    ctx.lineWidth = 0.7 + nextRand() * 1.4;
    bCtx.strokeStyle = 'rgba(35, 35, 35, 0.38)';
    bCtx.lineWidth = 1.1;
    ctx.beginPath();
    bCtx.beginPath();
    ctx.moveTo(x, y);
    bCtx.moveTo(x, y);
    for (let s = 0; s < 8; s++) {
      x += 22 + nextRand() * 44;
      y += (nextRand() - 0.5) * 14;
      ctx.lineTo(x, y);
      bCtx.lineTo(x, y);
    }
    ctx.stroke();
    bCtx.stroke();
  }

  const map = new THREE.CanvasTexture(albedoCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(2.4, 1.8);
  map.anisotropy = 8;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.wrapS = bumpMap.wrapT = THREE.RepeatWrapping;
  bumpMap.repeat.set(2.4, 1.8);

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.wrapS = roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.repeat.set(2.4, 1.8);

  return { map, bumpMap, roughnessMap };
}

/**
 * Paint a smoked-sapphire Tonnetz hex keycap canvas with crisp recessed musical pitch
 * class, Roman numeral, harmonic edge ticks, and corner chevron etching (ZERO QWERTY letters!).
 */
export function paintSmokedSapphireHexCanvas(
  canvas: HTMLCanvasElement,
  symbol: string,
  roman: string,
  isTonic: boolean,
  isBorrowed: boolean,
): void {
  const s = canvas.width;
  const ctx = canvas.getContext('2d')!;
  const cx = s / 2;
  const cy = s / 2;

  ctx.clearRect(0, 0, s, s);

  // Deep smoked obsidian-sapphire crystal glass matching concept_hero_3q.jpg (not flat bright blue)
  const grad = ctx.createRadialGradient(cx - s * 0.14, cy - s * 0.18, s * 0.04, cx, cy, s * 0.52);
  if (isTonic) {
    grad.addColorStop(0, '#222e42');
    grad.addColorStop(0.54, '#101826');
    grad.addColorStop(1, '#060a12');
  } else if (isBorrowed) {
    grad.addColorStop(0, '#221c2a');
    grad.addColorStop(0.54, '#12121e');
    grad.addColorStop(1, '#070810');
  } else {
    grad.addColorStop(0, '#1c2638');
    grad.addColorStop(0.54, '#0f1623');
    grad.addColorStop(1, '#060910');
  }
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, s, s);

  // Subtle smoked-glass specular upper-left sheen across crystal facet
  const sheen = ctx.createLinearGradient(s * 0.14, s * 0.10, s * 0.82, s * 0.86);
  sheen.addColorStop(0, 'rgba(218, 232, 255, 0.13)');
  sheen.addColorStop(0.35, 'rgba(180, 206, 240, 0.03)');
  sheen.addColorStop(1, 'rgba(0, 0, 0, 0.14)');
  ctx.fillStyle = sheen;
  ctx.fillRect(0, 0, s, s);

  // Ultra-fine recessed geometric facet hairline inside glass cap
  const r = s * 0.39;
  ctx.strokeStyle = isTonic
    ? 'rgba(248, 214, 150, 0.36)'
    : isBorrowed
      ? 'rgba(236, 156, 146, 0.20)'
      : 'rgba(176, 206, 240, 0.18)';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  const vertices: Array<{ x: number; y: number }> = [];
  for (let i = 0; i < 6; i++) {
    const a = (Math.PI / 3) * i - Math.PI / 2;
    const px = cx + Math.cos(a) * r;
    const py = cy + Math.sin(a) * r;
    vertices.push({ x: px, y: py });
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.stroke();

  // Delicate luminous corner chevron etchings matching concept_hero_3q.jpg
  ctx.strokeStyle = isTonic
    ? 'rgba(255, 224, 158, 0.58)'
    : isBorrowed
      ? 'rgba(246, 166, 142, 0.34)'
      : 'rgba(168, 214, 248, 0.30)';
  ctx.lineWidth = 2.0;
  for (let i = 0; i < 6; i += 2) {
    const v = vertices[i];
    const prev = vertices[(i + 5) % 6];
    const next = vertices[(i + 1) % 6];
    const aX = v.x + (prev.x - v.x) * 0.24;
    const aY = v.y + (prev.y - v.y) * 0.24;
    const bX = v.x + (next.x - v.x) * 0.24;
    const bY = v.y + (next.y - v.y) * 0.24;
    ctx.beginPath();
    ctx.moveTo(aX, aY);
    ctx.lineTo(v.x, v.y);
    ctx.lineTo(bX, bY);
    ctx.stroke();
  }

  // Tonic center subtle ring marker
  if (isTonic) {
    ctx.strokeStyle = 'rgba(255, 214, 142, 0.34)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, s * 0.27, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Crisp etched musical pitch class (C, G, D, Bb, F#...)
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = isTonic
    ? '#ffe9bd'
    : isBorrowed
      ? 'rgba(245, 212, 206, 0.90)'
      : 'rgba(224, 234, 248, 0.88)';
  ctx.font = `600 ${symbol.length > 2 ? Math.round(s * 0.19) : Math.round(s * 0.23)}px "Inter", -apple-system, sans-serif`;
  ctx.fillText(symbol, cx, cy - s * 0.055);

  // Subtle etched Roman degree (I, V, vi, IV, bVII, iv6...)
  ctx.fillStyle = isTonic
    ? 'rgba(255, 208, 128, 0.90)'
    : isBorrowed
      ? 'rgba(240, 152, 140, 0.82)'
      : 'rgba(156, 204, 238, 0.74)';
  ctx.font = `600 ${roman.length > 4 ? Math.round(s * 0.10) : Math.round(s * 0.115)}px "JetBrains Mono", monospace`;
  ctx.fillText(roman, cx, cy + s * 0.145);
}

/**
 * Create a smoked-sapphire Tonnetz hex cap texture with crisp musical pitch & Roman degree symbols.
 */
export function createSmokedSapphireHexTexture(
  symbol: string,
  roman: string,
  isTonic: boolean,
  isBorrowed: boolean,
): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  paintSmokedSapphireHexCanvas(canvas, symbol, roman, isTonic, isBorrowed);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

/**
 * Sleek satin matte-obsidian right-wing melodic keycap texture (NO cheap yellow box outline!)
 * with subtle concave specular shading and engraved champagne-silver musical scale degree glyph.
 */
export function createObsidianPadTexture(
  symbol: string,
  isHomeRow: boolean,
  isAccidental = false,
): THREE.CanvasTexture {
  const w = 256;
  const h = 256;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;

  // Soft sculpted concave satin matte-obsidian dish shading
  const bg = ctx.createRadialGradient(w * 0.46, h * 0.42, w * 0.06, w * 0.5, h * 0.5, w * 0.68);
  if (isAccidental) {
    bg.addColorStop(0, '#18191e');
    bg.addColorStop(0.65, '#111216');
    bg.addColorStop(1, '#0b0c10');
  } else {
    bg.addColorStop(0, isHomeRow ? '#22242b' : '#1d1f25');
    bg.addColorStop(0.65, '#14151a');
    bg.addColorStop(1, '#0c0d11');
  }
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  // Subtle top-edge chamfer micro-highlight (organic luxury keycap feel)
  const rimSheen = ctx.createLinearGradient(0, 0, 0, h * 0.28);
  rimSheen.addColorStop(0, 'rgba(255, 244, 224, 0.08)');
  rimSheen.addColorStop(1, 'rgba(255, 244, 224, 0.0)');
  ctx.fillStyle = rimSheen;
  ctx.fillRect(0, 0, w, h * 0.28);

  // Refined laser-etched pale champagne-silver musical scale degree glyph
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = isHomeRow
    ? 'rgba(246, 228, 192, 0.92)'
    : isAccidental
      ? 'rgba(224, 198, 158, 0.84)'
      : 'rgba(216, 206, 186, 0.82)';
  const fontSize = symbol.length > 1 ? 74 : 88;
  ctx.font = `500 ${fontSize}px "Cormorant Garamond", "Georgia", "Noto Serif SC", serif`;
  ctx.fillText(symbol, w * 0.5, h * 0.51);

  // Subtle home-row tactile locating pip
  if (isHomeRow) {
    ctx.fillStyle = 'rgba(242, 204, 134, 0.58)';
    ctx.beginPath();
    ctx.arc(w * 0.5, h - 30, 4.0, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

/**
 * Warm golden soft under-key LED backlight halo spilled onto the bright brushed-gold right deck
 * around each matte-obsidian keycap (exact signature look of concept_hero_3q.jpg & concept_topdown.jpg).
 */
export function createKeyUnderglowTexture(): THREE.CanvasTexture {
  const s = 256;
  const canvas = document.createElement('canvas');
  canvas.width = s;
  canvas.height = s;
  const ctx = canvas.getContext('2d')!;

  ctx.clearRect(0, 0, s, s);
  const g = ctx.createRadialGradient(s * 0.5, s * 0.5, s * 0.16, s * 0.5, s * 0.5, s * 0.5);
  g.addColorStop(0.0, 'rgba(255, 188, 92, 0.92)');
  g.addColorStop(0.56, 'rgba(255, 168, 66, 0.72)');
  g.addColorStop(0.80, 'rgba(255, 146, 44, 0.28)');
  g.addColorStop(1.0, 'rgba(255, 130, 30, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, s, s);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
