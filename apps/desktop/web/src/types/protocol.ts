export type Locale = 'zh-CN' | 'en-US';

export interface ApiErrorPayload {
  code: string;
  message: string;
  detail?: string;
  actionHint?: string;
}

/* ===========================
 * Config (matches unstrung_protocol::config — snake_case)
 * =========================== */

export interface ServerConfig {
  bind_addr: string;
  osc_bind_addr: string;
}

export interface StorageConfig {
  data_dir: string;
  repertoire_seed_dir: string;
  soundbank_dir: string;
}

export interface AudioConfig {
  output_device: string;
  input_device: string;
  sample_rate: number;
  buffer_frames: number;
  mlock_samples: boolean;
  reverb_mix: number;
}

export type InstrumentCategory =
  | 'keyboard'
  | 'bowed_string'
  | 'plucked_string'
  | 'bass'
  | 'woodwind'
  | 'brass'
  | 'percussion'
  | 'synth';

export type SoundBankFormat = 'sf2' | 'sfz' | 'exs24';

export interface SoundBankEntry {
  channel: number;
  instrument: string;
  name: string;
  category?: InstrumentCategory;
  format: SoundBankFormat;
  path: string;
  sample_path?: string | null;
  program: number;
}

export type LlmMode = 'disabled' | 'openai_compatible';

export interface LlmConfig {
  mode: LlmMode;
  endpoint: string;
  model: string;
  api_key: string;
  api_key_env: string;
  timeout_ms: number;
  disable_thinking?: boolean;
}

export interface GpuWorkerConfig {
  endpoint: string;
  api_key: string;
  api_key_env: string;
  timeout_ms: number;
}

export interface UnstrungConfig {
  locale: Locale;
  server: ServerConfig;
  storage: StorageConfig;
  audio: AudioConfig;
  soundbanks: SoundBankEntry[];
  llm: LlmConfig;
  gpu_worker: GpuWorkerConfig;
}

/* ===========================
 * Audio & SoundBanks (camelCase)
 * =========================== */

export interface AudioDeviceInfo {
  id: string;
  name: string;
  isDefault: boolean;
  isBluetoothSuspect: boolean;
  sampleRate: number;
  channels: number;
}

export interface AudioDevicesResponse {
  outputDevices: AudioDeviceInfo[];
  inputDevices: AudioDeviceInfo[];
}

export interface SoundBankStatus {
  channel: number;
  instrument: string;
  name: string;
  category?: InstrumentCategory;
  format: SoundBankFormat;
  path: string;
  loaded: boolean;
  zoneCount: number;
  memoryBytes: number;
  mlocked: boolean;
  error?: ApiErrorPayload;
}

export interface AudioEngineStatus {
  running: boolean;
  outputDeviceName: string;
  outputIsBluetoothSuspect: boolean;
  inputDeviceName: string;
  sampleRate: number;
  bufferFrames: number;
  estimatedOutputLatencyMs: number;
  activeVoices: number;
  peakLevelDb: number;
  xrunCount: number;
  soundbanks: SoundBankStatus[];
}

export interface HummingCaptureStatus {
  recording: boolean;
  durationSec: number;
  rms: number;
  pitchHz: number;
  captureId?: string;
}

/* ===========================
 * Continuous Analog Hardware Inputs (matches unstrung_protocol::hardware)
 * =========================== */

export type AnalogInputSource =
  | 'force_touch_trackpad'
  | 'gamepad_analog'
  | 'midi_mpe'
  | 'hall_effect_hid'
  | 'pico_fsr_binary'
  | 'osc_hardware';

export interface AnalogForceSample {
  source: AnalogInputSource;
  pressure: number;
  x: number;
  y: number;
  contactArea: number;
  pedal?: number | null;
  wheelDelta: number;
  hexIndex?: number | null;
  padIndex?: number | null;
  timestampMs: number;
}

export interface HardwareInputDeviceInfo {
  id: string;
  name: string;
  source: AnalogInputSource;
  connected: boolean;
  detail: string;
  channels: number;
  sampleRateHz: number;
}

export interface HardwareInputStatus {
  devices: HardwareInputDeviceInfo[];
  oscUdpAddr: string | null;
  binaryPacketCount: number;
  oscPacketCount: number;
  activePressure: number;
  activeBend: number;
  activePedal: number;
  activeSource: AnalogInputSource | null;
  forceTouchReady: boolean;
}

/* ===========================
 * Music Domain & Actions (snake_case enums, camelCase structs)
 * =========================== */

export type BranchKind =
  | 'sparse'
  | 'standard'
  | 'virtuoso'
  | 'dark_minor'
  | 'jazz'
  | 'baroque'
  | 'vamp_improv';

export const ALL_BRANCHES: readonly BranchKind[] = [
  'sparse',
  'standard',
  'virtuoso',
  'dark_minor',
  'jazz',
  'baroque',
  'vamp_improv',
];

export type Difficulty = 'beginner' | 'intermediate' | 'advanced' | 'concert';

export type PieceSource =
  | 'seed'
  | 'midi_import'
  | 'audio_separation'
  | 'humming_storyboard'
  | 'llm_composed'
  | 'user_edited';

export interface ChordSpec {
  rootRelPc: number;
  quality: string;
  bassRelPc?: number | null;
  roman: string;
  isBorrowed: boolean;
  tension: number;
  tensionPhase: string;
}

export interface ChordEvent {
  beat: number;
  duration: number;
  chord: ChordSpec;
  arpStyle: string;
  dynamics: number;
  pedalDepth: number;
  pedalRefresh: boolean;
  arpDensity?: number | null;
}

export interface MelodyNote {
  beat: number;
  duration: number;
  relSemitone: number;
  velocity: number;
  articulation: string;
  midiOverride?: number | null;
  channel: number;
}

export interface MeasureScore {
  measureIndex: number;
  sectionName: string;
  beatsPerMeasure: number;
  rubatoFactor: number;
  causalNote: string;
  chords: ChordEvent[];
  melody: MelodyNote[];
}

export interface ConcertPiece {
  schemaVersion: number;
  id: string;
  title: string;
  titleEn: string;
  subtitle: string;
  composer: string;
  composerEn: string;
  homeTonicPc: number;
  isMinorMode: boolean;
  baseBpm: number;
  beatsPerMeasure: number;
  defaultArpStyle: string;
  difficulty: Difficulty;
  tags: string[];
  durationSec: number;
  favorite: boolean;
  source: PieceSource;
  description: string;
  measures: MeasureScore[];
}

export interface PieceSummary {
  id: string;
  title: string;
  titleEn: string;
  composer: string;
  composerEn: string;
  homeTonicPc: number;
  isMinorMode: boolean;
  baseBpm: number;
  measureCount: number;
  durationSec: number;
  difficulty: Difficulty;
  tags: string[];
  favorite: boolean;
  source: PieceSource;
  updatedAt: string;
}

export interface BranchLeftEvent {
  beat: number;
  notes: number[];
  velocities: number[];
  durationBeats: number;
  arpeggioSpreadMs: number;
  pedalDepth: number;
}

export interface BranchRightEvent {
  beat: number;
  notes: number[];
  velocities: number[];
  durationBeats: number;
  articulation: string;
  ornamentNotes: number[];
}

export interface OrchestraHints {
  stringsGain: number;
  erhuGain: number;
  guzhengGain: number;
  clarinetGain: number;
}

export interface MeasureBranch {
  chordSymbol: string;
  harmonyNote: string;
  leftEvents: BranchLeftEvent[];
  rightEvents: BranchRightEvent[];
  orchestraHints: OrchestraHints;
}

export type BranchSet = Partial<Record<BranchKind, MeasureBranch>>;

export type HandRole = 'left' | 'right' | 'ensemble' | 'direct';

export interface ActionEvent {
  timestampMs: number;
  hand: HandRole;
  channel: number;
  midi: number;
  velocity: number;
  isNoteOn: boolean;
  measureIndex: number;
  branch: BranchKind;
}

export interface ControlFrame {
  timestampMs: number;
  channel: number;
  cc: number;
  value: number;
}

export interface ActionSequence {
  schemaVersion: number;
  pieceId: string;
  title: string;
  bpm: number;
  durationMs: number;
  events: ActionEvent[];
  controls: ControlFrame[];
}

export interface RelativeControlPoint {
  timestampMs: number;
  measureIndex: number;
  beatInMeasure: number;
  density: number;
  dynamics: number;
  sustain: number;
  leftRowColor: number;
  rightOctaveShift: number;
  fingerCount: number;
}

export interface FingerAssignment {
  hand: HandRole;
  finger: number;
  midi: number;
  keyXMm: number;
  keyDepthMm: number;
}

export interface HandKeyframe {
  timestampMs: number;
  leftWristXMm: number;
  rightWristXMm: number;
  sustainPedal: number;
  fingers: FingerAssignment[];
}

export interface UnstrungActFile {
  schemaVersion: number;
  pieceId: string;
  title: string;
  bpm: number;
  durationMs: number;
  scoreChecksum: string;
  broadcastDelayMs: number;
  relativeTrajectory: RelativeControlPoint[];
  soundEvents: ActionEvent[];
  controls: ControlFrame[];
  handKeyframes: HandKeyframe[];
}

/* ===========================
 * Conductor & Telemetry (camelCase)
 * =========================== */

export type ControlMode =
  | 'free_conductor'
  | 'typing_music'
  | 'direct_play'
  | 'showcase_replay';

export type StepAdvancementMode = 'phrase_flow' | 'elastic_step';

export type TypingSubMode = 'score_follow' | 'semantic_variation' | 'llm_compose';

export interface InstrumentBlend {
  piano: number;
  strings: number;
  erhu: number;
  guzheng: number;
  clarinet: number;
  channelGains?: Record<number, number>;
}

export interface PhraseShapingConfig {
  minStepGuardMs: number;
  elasticQuantizeStrength: number;
  phraseArcDepth: number;
  melodyLift: number;
  velocityMin: number;
  velocityMax: number;
  phraseFlowBeatsPerTrigger: number;
}

export interface ConductorConfig {
  mode: ControlMode;
  advancement: StepAdvancementMode;
  typingSubMode: TypingSubMode;
  micBreathEnabled: boolean;
  mouseBatonEnabled: boolean;
  antiMispressMs: number;
  antiMispressMm: number;
  zeroInputHardGate: boolean;
  rapidTapToAccompaniment: boolean;
  rowChordColorShift: boolean;
  rightHandOctaveDrift: boolean;
  globalKeyboardCapture: boolean;
  broadcastDelayMs: number;
  typingSustainHoldSec: number;
  typingFadeOutSec: number;
  phraseShaping: PhraseShapingConfig;
}

export type KeyAction = 'down' | 'up';

export type KeyKind =
  | 'char'
  | 'space'
  | 'enter'
  | 'backspace'
  | 'punct_comma'
  | 'punct_period'
  | 'punct_question'
  | 'punct_exclaim'
  | 'control';

export interface RawKeyEvent {
  action: KeyAction;
  code: string;
  timestampMs: number;
  keyKind?: KeyKind;
  dwellMs?: number;
}

export interface RawMouseBaton {
  dx: number;
  dy: number;
  xNorm: number;
  yNorm: number;
  wheelDelta: number;
  leftDown: boolean;
  rightDown: boolean;
}

export interface RawGamepadState {
  lt: number;
  rt: number;
  lsx: number;
  lsy: number;
  rsx: number;
  rsy: number;
  buttons: number;
}

export interface BreathTelemetry {
  active: boolean;
  rms: number;
  relPitchSemi: number;
  vibrato: number;
}

export interface HandClusterTelemetry {
  leftCentroidX: number;
  rightCentroidX: number;
  fingerCount: number;
  mispressMerged: number;
}

export interface TypingTelemetry {
  subMode: TypingSubMode;
  wpm: number;
  pausePhase: string;
  stepIndex: number;
  totalSteps: number;
  sustainTail: number;
  autoBranch: BranchKind;
}

export interface ConductorTelemetry {
  mode: ControlMode;
  advancement: StepAdvancementMode;
  pieceId: string;
  measureIndex: number;
  totalMeasures: number;
  beatInMeasure: number;
  phraseProgress: number;
  activeBranch: BranchKind;
  vampHold: boolean;
  zeroGateOpen: boolean;
  isRecording: boolean;
  isReplaying: boolean;
  sustainPedal: number;
  currentBpm: number;
  handClusters: HandClusterTelemetry;
  breath: BreathTelemetry;
  residual: number[];
  instrumentBlend: InstrumentBlend;
  inferenceLatencyUs: number;
  activeMidiNotes: number[];
  typing: TypingTelemetry;
  chordSymbol?: string;
  romanNumeral?: string;
  chordRootRelPc?: number;
  chordQuality?: string;
  chordIsBorrowed?: boolean;
  chordTension?: number;
  tensionPhase?: string;
  causalNote?: string;
  sectionName?: string;
  nextChordRootRelPc?: number | null;
  nextChordQuality?: string | null;
  leftRowColor?: number;
  rightOctaveShift?: number;
  globalHidActive?: boolean;
  rapidAccompanimentCount?: number;
  activeInstrumentChannels?: number[];
}

/* ===========================
 * Providers, AI Coach, Humming, Style, Vocal, MARW
 * =========================== */

export interface SongSectionAnalysis {
  name: string;
  startMeasure: number;
  endMeasure: number;
  role: string;
  harmonicSummary: string;
  rhythmDifficulty: string;
  expressionTips: string;
  targetEnergy: number;
}

export interface SongAnalysis {
  pieceId: string;
  locale: string;
  overview: string;
  keyAndHarmony: string;
  technicalFocus: string[];
  practiceSteps: string[];
  sections: SongSectionAnalysis[];
  generatedByModel: string;
  createdAt: string;
}

export interface StyleFingerprint {
  id: string;
  name: string;
  sourceFiles: string[];
  createdAt: string;
  harmonicTransitions: Record<string, number>;
  onsetSubdivisionHist: number[];
  accompanimentVoicings: number[][];
  leftRegister: [number, number];
  rightRegister: [number, number];
  phraseVelocityCurve: number[];
  avgBpm: number;
  polyphonyDensity: number;
  syncopationIndex: number;
  summary: string;
}

export interface TranscribedNote {
  startSec: number;
  endSec: number;
  midi: number;
  velocity: number;
  confidence: number;
  pitchBendCents?: number;
}

export interface HummingTranscription {
  backend: string;
  durationSec: number;
  estimatedBpm: number;
  keyTonicPc: number;
  isMinor: boolean;
  notes: TranscribedNote[];
  tempoCurve: [number, number][];
  pitchContour: [number, number][];
}

export interface StoryboardSection {
  name: string;
  role: string;
  bars: number;
  energy: number;
  branch: BranchKind;
  instruments: string[];
  chordProgression: string[];
  arrangementNote: string;
}

export interface StoryboardPlan {
  title: string;
  styleLabel: string;
  bpm: number;
  timeSignature: string;
  keyTonicPc: number;
  isMinor: boolean;
  sections: StoryboardSection[];
  generatedByModel: string;
}

export interface StoryboardResult {
  plan: StoryboardPlan;
  piece: ConcertPiece;
}

export type AudioExportFormat = 'm4a' | 'wav';

export interface LlmModelEntry {
  id: string;
  loaded?: boolean;
  engine?: string;
  station?: {
    engine?: string;
    loaded?: boolean;
  };
}

export interface LlmProbeResult {
  reachable: boolean;
  endpoint: string;
  models: string[];
  loadedModels?: string[];
  modelDetails?: LlmModelEntry[];
  latencyMs: number;
}

export interface BranchGenerationResult {
  model: string;
  latencyMs: number;
  illegalNotesRepaired: number;
  branches: BranchSet;
}

export type VocalSynthMode = 'svs' | 'svc' | 'audio_reference';

export interface VocalSynthRequest {
  mode: VocalSynthMode;
  lyrics?: string;
  prompt?: string;
  notes?: TranscribedNote[];
  bpm?: number;
  sourceAudioBase64?: string;
  referenceVoiceBase64?: string;
  voiceBank?: string;
}

export interface VocalSynthResponse {
  mode: VocalSynthMode;
  backend: string;
  sampleRate: number;
  audioBase64: string;
  format: string;
  isSymbolicAligned: boolean;
}

export interface GpuBackendCapability {
  available: boolean;
  backendName: string;
  installHint?: string;
}

export interface GpuWorkerCapabilities {
  reachable: boolean;
  endpoint: string;
  device: string;
  deviceName: string;
  backends: Record<string, GpuBackendCapability>;
}

export interface WeightSnapshotMeta {
  profileId: string;
  version: number;
  createdAt: string;
  trainSec: number;
  loss: number;
  validatorPassed: boolean;
  isActive: boolean;
}

/* ===========================
 * WebSocket Wire Messages (tagged `type`, snake_case)
 * =========================== */

export type TransportAction = 'play' | 'pause' | 'reset' | 'seek_measure';
export type RecordAction = 'start' | 'stop' | 'replay' | 'clear';
export type HummingAction = 'start' | 'stop' | 'discard';

export type WsClientMessage =
  | { type: 'ping' }
  | ({ type: 'raw_key_event' } & RawKeyEvent)
  | ({ type: 'raw_mouse_baton' } & RawMouseBaton)
  | ({ type: 'raw_gamepad_state' } & RawGamepadState)
  | ({ type: 'analog_force' } & AnalogForceSample)
  | {
      type: 'direct_note';
      channel: number;
      midi: number;
      velocity: number;
      isNoteOn: boolean;
    }
  | { type: 'pitch_bend'; channel: number; value: number }
  | { type: 'set_conductor_config'; config: ConductorConfig }
  | { type: 'set_instrument_blend'; blend: InstrumentBlend }
  | { type: 'set_channel_gains'; gains: Record<number, number> }
  | {
      type: 'trigger_chord_pad';
      rootRelPc: number;
      quality: string;
      velocity: number;
      isNoteOn: boolean;
    }
  | { type: 'phase_wheel'; delta: number; velocity: number }
  | { type: 'set_active_branch'; branch: BranchKind; vampHold: boolean }
  | { type: 'select_piece'; pieceId: string }
  | { type: 'transport'; action: TransportAction; measureIndex?: number }
  | { type: 'action_record'; action: RecordAction }
  | { type: 'humming_capture'; action: HummingAction }
  | {
      type: 'update_branch_cache';
      pieceId: string;
      measureIndex: number;
      branches: BranchSet;
    }
  | {
      type: 'append_composed_measures';
      pieceId: string;
      measures: MeasureScore[];
      recommendedBranch: BranchKind;
      instrumentBlend: InstrumentBlend;
      moodLabel: string;
    };

export type WsServerMessage =
  | { type: 'pong' }
  | {
      type: 'hello';
      version: string;
      locale: Locale;
      activePieceId: string | null;
    }
  | {
      type: 'status';
      audio: AudioEngineStatus;
      llmConfigured: boolean;
      gpuWorkerConfigured: boolean;
    }
  | ({ type: 'telemetry' } & ConductorTelemetry)
  | ({ type: 'action_event' } & ActionEvent)
  | ({ type: 'humming_status' } & HummingCaptureStatus)
  | ({ type: 'hardware_status' } & HardwareInputStatus)
  | ({ type: 'error' } & ApiErrorPayload);

/* ===========================
 * REST API Auxiliary DTOs
 * =========================== */

export interface HealthResponse {
  ok: boolean;
  version: string;
  locale?: Locale;
  activePieceId?: string | null;
  llmConfigured?: boolean;
  gpuWorkerConfigured?: boolean;
  audio?: AudioEngineStatus;
}

export interface ConfigEnvelope {
  config: UnstrungConfig;
  loadedPaths?: string[];
  userConfigPath?: string;
}

export interface RepertoireFilter {
  q?: string;
  tag?: string;
  difficulty?: Difficulty | '';
  key?: number | '';
  favorite?: boolean;
  source?: PieceSource | '';
}

export interface PieceMetaPatch {
  title?: string;
  titleEn?: string;
  tags?: string[];
  favorite?: boolean;
  difficulty?: Difficulty;
  description?: string;
}

export interface PieceVersionMeta {
  versionId: string;
  id?: string;
  pieceId: string;
  versionNum?: number;
  label: string;
  measureCount?: number;
  createdAt: string;
}

export interface TextComposeRequest {
  pieceId?: string;
  text: string;
  homeTonicPc?: number;
  isMinorMode?: boolean;
  baseBpm?: number;
  measureCount?: number;
  startingMeasureIndex?: number;
  recentMeasures?: MeasureScore[];
  cursorMeasure?: number;
  locale: Locale;
}

export interface TextComposeResult {
  measures: MeasureScore[];
  recommendedBranch: BranchKind;
  instrumentBlend: InstrumentBlend;
  moodLabel: string;
  model: string;
  latencyMs?: number;
}

export interface AudioSeparationStem {
  name: string;
  role?: string;
  noteCount: number;
  audioBase64?: string;
  format?: string;
}

export interface AudioSeparationResult {
  backend: string;
  durationSec: number;
  estimatedBpm: number;
  stems: AudioSeparationStem[];
  actionSequence: ActionSequence;
  piece: ConcertPiece;
}

export interface ProfileCalibrateRequest {
  profileId: string;
  pieceId?: string;
  steps?: number;
}

export interface ProfileDpoRequest {
  profileId: string;
  steps?: number;
}

export interface ProfileActionResult {
  ok: boolean;
  profileId: string;
  snapshotVersion: number;
  trainSec?: number;
  loss?: number;
  validatorPassed?: boolean;
  snapshot?: WeightSnapshotMeta;
}

export interface ProfileListResponse {
  activeProfileId: string;
  profiles: string[];
  snapshots: WeightSnapshotMeta[];
}

export const DEFAULT_CONDUCTOR_CONFIG: ConductorConfig = {
  mode: 'free_conductor',
  advancement: 'phrase_flow',
  typingSubMode: 'score_follow',
  micBreathEnabled: false,
  mouseBatonEnabled: true,
  antiMispressMs: 14,
  antiMispressMm: 24,
  zeroInputHardGate: true,
  rapidTapToAccompaniment: true,
  rowChordColorShift: true,
  rightHandOctaveDrift: true,
  globalKeyboardCapture: false,
  broadcastDelayMs: 240,
  typingSustainHoldSec: 1.6,
  typingFadeOutSec: 2.2,
  phraseShaping: {
    minStepGuardMs: 85,
    elasticQuantizeStrength: 0.72,
    phraseArcDepth: 0.65,
    melodyLift: 0.35,
    velocityMin: 44,
    velocityMax: 112,
    phraseFlowBeatsPerTrigger: 1.0,
  },
};

export const DEFAULT_INSTRUMENT_BLEND: InstrumentBlend = {
  piano: 1.0,
  strings: 0.0,
  erhu: 0.0,
  guzheng: 0.0,
  clarinet: 0.0,
  channelGains: { 0: 1.0 },
};
