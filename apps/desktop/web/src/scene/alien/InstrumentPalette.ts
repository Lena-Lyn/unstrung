import type { InstrumentCategory } from '../../types/protocol';

export interface InstrumentPaletteSpec {
  primaryHex: number;
  primaryCss: string;
  secondaryCss: string;
  glowHex: number;
  arcCoreHex: number;
  arcHaloHex: number;
  labelZh: string;
  labelEn: string;
}

export const INSTRUMENT_PALETTES: Record<InstrumentCategory, InstrumentPaletteSpec> = {
  keyboard: {
    primaryHex: 0xffb84c,
    primaryCss: '#ffb84c',
    secondaryCss: '#f4ddb1',
    glowHex: 0xffaa3e,
    arcCoreHex: 0xfff4d6,
    arcHaloHex: 0xffb946,
    labelZh: '键盘乐器',
    labelEn: 'Keyboard',
  },
  bowed_string: {
    primaryHex: 0x5ee2ff,
    primaryCss: '#5ee2ff',
    secondaryCss: '#ccf6ff',
    glowHex: 0x4ddbff,
    arcCoreHex: 0xe6fbff,
    arcHaloHex: 0x4cd4ff,
    labelZh: '拉弦乐器',
    labelEn: 'Bowed String',
  },
  plucked_string: {
    primaryHex: 0x4ee6b2,
    primaryCss: '#4ee6b2',
    secondaryCss: '#e8f5b8',
    glowHex: 0x44d8a2,
    arcCoreHex: 0xe8fff2,
    arcHaloHex: 0x42dba4,
    labelZh: '弹拨乐器',
    labelEn: 'Plucked String',
  },
  bass: {
    primaryHex: 0x7d8eff,
    primaryCss: '#7d8eff',
    secondaryCss: '#c7d0ff',
    glowHex: 0x6b7eff,
    arcCoreHex: 0xe2e8ff,
    arcHaloHex: 0x6e80ff,
    labelZh: '低音声部',
    labelEn: 'Bass',
  },
  woodwind: {
    primaryHex: 0x38e296,
    primaryCss: '#38e296',
    secondaryCss: '#c5ffe3',
    glowHex: 0x2ed488,
    arcCoreHex: 0xdcffee,
    arcHaloHex: 0x34d88f,
    labelZh: '木管乐器',
    labelEn: 'Woodwind',
  },
  brass: {
    primaryHex: 0xff8e52,
    primaryCss: '#ff8e52',
    secondaryCss: '#ffd9bf',
    glowHex: 0xff7e3e,
    arcCoreHex: 0xffebdc,
    arcHaloHex: 0xff8448,
    labelZh: '铜管乐器',
    labelEn: 'Brass',
  },
  percussion: {
    primaryHex: 0xff6e5a,
    primaryCss: '#ff6e5a',
    secondaryCss: '#ffd2c8',
    glowHex: 0xff604c,
    arcCoreHex: 0xffe4de,
    arcHaloHex: 0xff6854,
    labelZh: '打击乐器',
    labelEn: 'Percussion',
  },
  synth: {
    primaryHex: 0xb388ff,
    primaryCss: '#b388ff',
    secondaryCss: '#e4d8ff',
    glowHex: 0x9f70ff,
    arcCoreHex: 0xf2ebff,
    arcHaloHex: 0xa67cff,
    labelZh: '合成器',
    labelEn: 'Synth',
  },
};

export function getInstrumentPalette(category?: InstrumentCategory): InstrumentPaletteSpec {
  return INSTRUMENT_PALETTES[category ?? 'keyboard'] ?? INSTRUMENT_PALETTES.keyboard;
}
