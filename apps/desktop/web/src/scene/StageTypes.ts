import type {
  ActionEvent,
  BranchKind,
  ConductorTelemetry,
  HandRole,
  InstrumentCategory,
  Locale,
} from '../types/protocol';

export type StageViewMode = 'alien' | 'piano';

export type BackdropPreset =
  | 'concert_dark'
  | 'studio_warm'
  | 'transparent'
  | 'chroma_green';

export type CameraPreset =
  | 'concert_3q'
  | 'overhead_88'
  | 'hands_closeup'
  | 'side_hammers';

export interface DirectNoteHandler {
  (midi: number, velocity: number, isNoteOn: boolean): void;
}

export interface TriggerChordPadHandler {
  (rootRelPc: number, quality: string, velocity: number, isNoteOn: boolean): void;
}

export interface PhaseWheelHandler {
  (delta: number, velocity: number): void;
}

export interface MouseBatonHandler {
  (
    dx: number,
    dy: number,
    xNorm: number,
    yNorm: number,
    wheelDelta: number,
    leftDown: boolean,
    rightDown: boolean,
  ): void;
}

export interface StageInstrumentContext {
  locale: Locale;
  homeTonicPc: number;
  isMinorMode: boolean;
  activeInstrumentName: string;
  activeCategory: InstrumentCategory;
  activeInstrumentNames: string[];
  activeBranch: BranchKind;
}

export interface StageController {
  handleActionEvent(event: ActionEvent): void;
  updateTelemetry(telemetry: ConductorTelemetry): void;
  setAnalogPressure?(pressure: number, bend?: number): void;
  setInstrumentContext?(context: StageInstrumentContext): void;
  setBackdropPreset(preset: BackdropPreset): void;
  setCameraPreset(preset: CameraPreset): void;
  setShowEnergyRibbons?(enabled: boolean): void;
  resize(width: number, height: number): void;
  dispose(): void;
}

export interface ExternalModelResult {
  loaded: boolean;
  boundKeys: number;
  message: string;
}

export const HAND_COLORS: Record<HandRole, number> = {
  left: 0xe6a84c,
  right: 0x5cb8ff,
  ensemble: 0xa78bfa,
  direct: 0x34d399,
};
