import type {
  ActionEvent,
  ActionSequence,
  AnalogForceSample,
  ApiErrorPayload,
  AudioDevicesResponse,
  AudioEngineStatus,
  AudioExportFormat,
  AudioSeparationResult,
  BranchGenerationResult,
  BranchKind,
  BranchSet,
  ConcertPiece,
  ConductorConfig,
  ConfigEnvelope,
  GpuWorkerCapabilities,
  HardwareInputStatus,
  HealthResponse,
  HummingAction,
  HummingCaptureStatus,
  HummingTranscription,
  InstrumentBlend,
  LlmProbeResult,
  Locale,
  UnstrungActFile,
  UnstrungConfig,
  MeasureScore,
  PieceMetaPatch,
  PieceSummary,
  PieceVersionMeta,
  ProfileActionResult,
  ProfileCalibrateRequest,
  ProfileDpoRequest,
  ProfileListResponse,
  RawGamepadState,
  RawKeyEvent,
  RawMouseBaton,
  RecordAction,
  RepertoireFilter,
  SongAnalysis,
  SoundBankStatus,
  StoryboardResult,
  StyleFingerprint,
  TextComposeRequest,
  TextComposeResult,
  TransportAction,
  VocalSynthRequest,
  VocalSynthResponse,
  WeightSnapshotMeta,
  WsClientMessage,
  WsServerMessage,
} from '../types/protocol';
import { downloadBlob, sanitizeDownloadFilename } from '../utils/musicFormat';

const API_BASE_STORAGE_KEY = 'unstrung.apiBaseUrl';

declare global {
  interface Window {
    __UNSTRUNG_BACKEND_URL__?: string;
  }
}

export function resolveApiBaseUrl(): string {
  if (typeof window !== 'undefined') {
    const stored = window.localStorage.getItem(API_BASE_STORAGE_KEY)?.trim();
    if (stored) {
      return stored.replace(/\/+$/, '');
    }
    if (window.__UNSTRUNG_BACKEND_URL__?.trim()) {
      return window.__UNSTRUNG_BACKEND_URL__.trim().replace(/\/+$/, '');
    }
  }
  const envUrl = import.meta.env.VITE_UNSTRUNG_API_URL as string | undefined;
  if (envUrl?.trim()) {
    return envUrl.trim().replace(/\/+$/, '');
  }
  if (typeof window !== 'undefined' && window.location.origin) {
    return window.location.origin.replace(/\/+$/, '');
  }
  return '';
}

export function setConfiguredApiBaseUrl(url: string): void {
  if (typeof window === 'undefined') return;
  const trimmed = url.trim().replace(/\/+$/, '');
  if (trimmed) {
    window.localStorage.setItem(API_BASE_STORAGE_KEY, trimmed);
  } else {
    window.localStorage.removeItem(API_BASE_STORAGE_KEY);
  }
}

export function getStoredApiBaseUrl(): string {
  if (typeof window === 'undefined') return '';
  return window.localStorage.getItem(API_BASE_STORAGE_KEY) ?? '';
}

export function resolveWsUrl(): string {
  const base = resolveApiBaseUrl();
  if (!base) {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${proto}//${window.location.host}/ws`;
  }
  const url = new URL(base);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  url.pathname = `${url.pathname.replace(/\/+$/, '')}/ws`;
  return url.toString();
}

export class UnstrungApiError extends Error {
  public readonly payload: ApiErrorPayload;
  public readonly status: number;

  constructor(payload: ApiErrorPayload, status = 0) {
    super(payload.message);
    this.name = 'UnstrungApiError';
    this.payload = payload;
    this.status = status;
  }
}

function normalizeApiError(status: number, body: unknown, fallbackText: string): ApiErrorPayload {
  if (body && typeof body === 'object') {
    const obj = body as Record<string, unknown>;
    if (typeof obj.code === 'string' && typeof obj.message === 'string') {
      return {
        code: obj.code,
        message: obj.message,
        detail: typeof obj.detail === 'string' ? obj.detail : undefined,
        actionHint: typeof obj.actionHint === 'string' ? obj.actionHint : undefined,
      };
    }
    if (obj.error && typeof obj.error === 'object') {
      return normalizeApiError(status, obj.error, fallbackText);
    }
  }
  return {
    code: status === 501 ? 'CAPABILITY_NOT_INSTALLED' : `HTTP_${status || 'ERROR'}`,
    message: fallbackText || `HTTP request failed (${status})`,
  };
}

export class UnstrungRestClient {
  private buildUrl(path: string): string {
    const base = resolveApiBaseUrl();
    const normalizedPath = path.startsWith('/') ? path : `/${path}`;
    return `${base}${normalizedPath}`;
  }

  private async requestJson<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    if (!(init?.body instanceof FormData) && !headers.has('Content-Type') && init?.body !== undefined) {
      headers.set('Content-Type', 'application/json');
    }

    let resp: Response;
    try {
      resp = await fetch(this.buildUrl(path), { ...init, headers });
    } catch (err) {
      throw new UnstrungApiError(
        {
          code: 'BACKEND_UNREACHABLE',
          message: 'Failed to reach UNSTRUNG backend service.',
          detail: err instanceof Error ? err.message : String(err),
          actionHint: 'Verify unstrung-server is running or update Backend URL in Settings.',
        },
        0,
      );
    }

    const contentType = resp.headers.get('content-type') ?? '';
    const text = await resp.text();
    let parsed: unknown = null;
    if (text && (contentType.includes('application/json') || text.trim().startsWith('{') || text.trim().startsWith('['))) {
      try {
        parsed = JSON.parse(text);
      } catch {
        parsed = null;
      }
    }

    if (!resp.ok) {
      throw new UnstrungApiError(
        normalizeApiError(resp.status, parsed, text || resp.statusText),
        resp.status,
      );
    }

    return parsed as T;
  }

  /* ---- System & Config ---- */

  public getHealth(): Promise<HealthResponse> {
    return this.requestJson<HealthResponse>('/api/v1/health');
  }

  public async getConfig(): Promise<ConfigEnvelope> {
    const raw = await this.requestJson<ConfigEnvelope | UnstrungConfig>('/api/v1/config');
    if ('config' in raw && raw.config) {
      return raw;
    }
    return { config: raw as UnstrungConfig };
  }

  public updateConfig(config: UnstrungConfig): Promise<ConfigEnvelope | UnstrungConfig> {
    return this.requestJson('/api/v1/config', {
      method: 'PUT',
      body: JSON.stringify(config),
    });
  }

  public getAudioDevices(): Promise<AudioDevicesResponse> {
    return this.requestJson<AudioDevicesResponse>('/api/v1/audio/devices');
  }

  public selectAudioDevice(params: {
    outputDevice?: string;
    inputDevice?: string;
    sampleRate?: number;
    bufferFrames?: number;
  }): Promise<AudioEngineStatus> {
    return this.requestJson<AudioEngineStatus>('/api/v1/audio/device', {
      method: 'POST',
      body: JSON.stringify(params),
    });
  }

  public getSoundBanks(): Promise<SoundBankStatus[]> {
    return this.requestJson<SoundBankStatus[]>('/api/v1/soundbanks');
  }

  public reloadSoundBanks(): Promise<SoundBankStatus[]> {
    return this.requestJson<SoundBankStatus[]>('/api/v1/soundbanks/reload', {
      method: 'POST',
    });
  }

  public getHardwareInputs(): Promise<HardwareInputStatus> {
    return this.requestJson<HardwareInputStatus>('/api/v1/hardware/inputs');
  }

  public rescanHardwareInputs(): Promise<HardwareInputStatus> {
    return this.requestJson<HardwareInputStatus>('/api/v1/hardware/rescan', {
      method: 'POST',
    });
  }

  /* ---- Repertoire & Versions & Analysis ---- */

  public async listRepertoire(filter?: RepertoireFilter): Promise<PieceSummary[]> {
    const params = new URLSearchParams();
    if (filter?.q) params.set('q', filter.q);
    if (filter?.tag) params.set('tag', filter.tag);
    if (filter?.difficulty) params.set('difficulty', filter.difficulty);
    if (filter?.key !== undefined && filter.key !== '') params.set('key', String(filter.key));
    if (filter?.favorite !== undefined) params.set('favorite', String(filter.favorite));
    if (filter?.source) params.set('source', filter.source);
    const qs = params.toString();
    const res = await this.requestJson<PieceSummary[] | { items: PieceSummary[] }>(
      `/api/v1/repertoire${qs ? `?${qs}` : ''}`,
    );
    return Array.isArray(res) ? res : res.items ?? [];
  }

  public getPiece(id: string): Promise<ConcertPiece> {
    return this.requestJson<ConcertPiece>(`/api/v1/repertoire/${encodeURIComponent(id)}`);
  }

  public importPieceJson(piece: ConcertPiece): Promise<ConcertPiece> {
    return this.requestJson<ConcertPiece>('/api/v1/repertoire', {
      method: 'POST',
      body: JSON.stringify(piece),
    });
  }

  public importMidi(file: File, title?: string): Promise<ConcertPiece> {
    const form = new FormData();
    form.append('file', file, file.name);
    if (title) form.append('title', title);
    return this.requestJson<ConcertPiece>('/api/v1/repertoire/import-midi', {
      method: 'POST',
      body: form,
    });
  }

  public updatePieceMeta(id: string, patch: PieceMetaPatch): Promise<ConcertPiece | PieceSummary> {
    return this.requestJson(`/api/v1/repertoire/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify(patch),
    });
  }

  public deletePiece(id: string): Promise<void> {
    return this.requestJson<void>(`/api/v1/repertoire/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
  }

  public async listPieceVersions(id: string): Promise<PieceVersionMeta[]> {
    const res = await this.requestJson<PieceVersionMeta[] | { versions: PieceVersionMeta[] }>(
      `/api/v1/repertoire/${encodeURIComponent(id)}/versions`,
    );
    return Array.isArray(res) ? res : res.versions ?? [];
  }

  public savePieceVersion(id: string, label: string): Promise<PieceVersionMeta> {
    return this.requestJson<PieceVersionMeta>(
      `/api/v1/repertoire/${encodeURIComponent(id)}/versions`,
      {
        method: 'POST',
        body: JSON.stringify({ action: 'save', label }),
      },
    );
  }

  public restorePieceVersion(id: string, versionId: string): Promise<ConcertPiece> {
    return this.requestJson<ConcertPiece>(
      `/api/v1/repertoire/${encodeURIComponent(id)}/versions`,
      {
        method: 'POST',
        body: JSON.stringify({ action: 'restore', versionId }),
      },
    );
  }

  public getSongAnalysis(id: string, locale: Locale): Promise<SongAnalysis> {
    const qs = new URLSearchParams({ locale }).toString();
    return this.requestJson<SongAnalysis>(
      `/api/v1/repertoire/${encodeURIComponent(id)}/analysis?${qs}`,
    );
  }

  public generateSongAnalysis(id: string, locale: Locale, force = false): Promise<SongAnalysis> {
    return this.requestJson<SongAnalysis>(
      `/api/v1/repertoire/${encodeURIComponent(id)}/analysis`,
      {
        method: 'POST',
        body: JSON.stringify({ locale, force }),
      },
    );
  }

  /* ---- Action Sequences & Recordings ---- */

  public getRecording(): Promise<ActionSequence> {
    return this.requestJson<ActionSequence>('/api/v1/recording');
  }

  public getExportRecordingMidiUrl(): string {
    return this.buildUrl('/api/v1/recording/export-midi');
  }

  public exportRecordingAudioUrl(format: AudioExportFormat = 'm4a'): string {
    const qs = new URLSearchParams({ format }).toString();
    return this.buildUrl(`/api/v1/recording/export-audio?${qs}`);
  }

  public exportPieceAudioUrl(pieceId: string, format: AudioExportFormat = 'm4a'): string {
    const qs = new URLSearchParams({ format }).toString();
    return this.buildUrl(`/api/v1/repertoire/${encodeURIComponent(pieceId)}/export-audio?${qs}`);
  }

  private async fetchBinaryOrThrow(
    url: string,
    unreachableMsg: string,
    recordingMode = false,
  ): Promise<{ blob: Blob; contentType: string; contentDisposition: string }> {
    let resp: Response;
    try {
      resp = await fetch(url);
    } catch (err) {
      throw new UnstrungApiError(
        {
          code: 'BACKEND_UNREACHABLE',
          message: unreachableMsg,
          detail: err instanceof Error ? err.message : String(err),
          actionHint: 'Verify unstrung-server is running or update Backend URL in Settings.',
        },
        0,
      );
    }

    if (!resp.ok) {
      const text = await resp.text();
      let parsed: unknown = null;
      if (text && (text.trim().startsWith('{') || text.trim().startsWith('['))) {
        try {
          parsed = JSON.parse(text);
        } catch {
          parsed = null;
        }
      }
      const normalized = normalizeApiError(resp.status, parsed, text || resp.statusText);
      if (resp.status === 400 && recordingMode && normalized.code === 'HTTP_400') {
        normalized.code = 'NO_RECORDING_EVENTS';
        if (!text.trim()) {
          normalized.message = '尚未录制任何演奏动作，请先点击录制并弹奏后再导出音频。';
        }
      }
      throw new UnstrungApiError(normalized, resp.status);
    }

    const blob = await resp.blob();
    return {
      blob,
      contentType: resp.headers.get('content-type') ?? '',
      contentDisposition: resp.headers.get('content-disposition') ?? '',
    };
  }

  public async downloadRecordingMidi(): Promise<Blob> {
    const { blob } = await this.fetchBinaryOrThrow(
      this.getExportRecordingMidiUrl(),
      'Failed to download recorded MIDI.',
      true,
    );
    return blob;
  }

  public async downloadRecordingAudio(format: AudioExportFormat = 'm4a'): Promise<Blob> {
    const { blob, contentType, contentDisposition } = await this.fetchBinaryOrThrow(
      this.exportRecordingAudioUrl(format),
      'Failed to render recorded audio.',
      true,
    );
    const resolvedExt: AudioExportFormat =
      format === 'wav' ||
      contentType.toLowerCase().includes('wav') ||
      /\.wav["']?$/i.test(contentDisposition)
        ? 'wav'
        : 'm4a';
    downloadBlob(blob, `unstrung-recording.${resolvedExt}`);
    return blob;
  }

  public async downloadPieceAudio(
    pieceId: string,
    title: string,
    format: AudioExportFormat = 'm4a',
  ): Promise<Blob> {
    const { blob, contentType, contentDisposition } = await this.fetchBinaryOrThrow(
      this.exportPieceAudioUrl(pieceId, format),
      'Failed to render piece audio.',
      false,
    );
    const resolvedExt: AudioExportFormat =
      format === 'wav' ||
      contentType.toLowerCase().includes('wav') ||
      /\.wav["']?$/i.test(contentDisposition)
        ? 'wav'
        : 'm4a';
    const safeTitle = sanitizeDownloadFilename(title, pieceId || 'unstrung-piece');
    downloadBlob(blob, `${safeTitle}.${resolvedExt}`);
    return blob;
  }

  public async exportComposedSnippetAudio(params: {
    activePiece: ConcertPiece;
    measures: MeasureScore[];
    moodLabel: string;
    model: string;
    promptText: string;
    locale: Locale;
    cachedPiece?: ConcertPiece | null;
    format?: AudioExportFormat;
  }): Promise<ConcertPiece> {
    const format = params.format ?? 'm4a';
    let targetPiece = params.cachedPiece ?? null;

    if (!targetPiece) {
      const normalizedMeasures = params.measures.map((m, idx) => ({
        ...m,
        measureIndex: idx,
      }));
      const totalBeats = normalizedMeasures.reduce(
        (acc, m) => acc + (m.beatsPerMeasure > 0 ? m.beatsPerMeasure : 4),
        0,
      );
      const bpm = params.activePiece.baseBpm > 0 ? params.activePiece.baseBpm : 80;
      const baseTitleZh = params.activePiece.title || '即兴乐段';
      const baseTitleEn = params.activePiece.titleEn || baseTitleZh;
      const suffixZh = params.moodLabel ? `LLM 续写 · ${params.moodLabel}` : `${baseTitleZh} · LLM 续写`;
      const suffixEn = params.moodLabel
        ? `LLM Compose - ${params.moodLabel}`
        : `${baseTitleEn} (LLM Compose)`;

      targetPiece = await this.importPieceJson({
        schemaVersion: 4,
        id: '',
        title: suffixZh,
        titleEn: suffixEn,
        subtitle: params.promptText.trim().slice(0, 64),
        composer: params.model || 'LLM',
        composerEn: params.model || 'LLM',
        homeTonicPc: params.activePiece.homeTonicPc,
        isMinorMode: params.activePiece.isMinorMode,
        baseBpm: bpm,
        beatsPerMeasure: params.activePiece.beatsPerMeasure || 4,
        defaultArpStyle: params.activePiece.defaultArpStyle || 'lyrical_roll',
        difficulty: params.activePiece.difficulty || 'intermediate',
        tags: ['llm', 'typing'],
        durationSec: (totalBeats * 60) / Math.max(30, bpm),
        favorite: false,
        source: 'llm_composed',
        description: params.promptText.trim(),
        measures: normalizedMeasures,
      });
    }

    const downloadTitle =
      params.locale === 'en-US' && targetPiece.titleEn
        ? targetPiece.titleEn
        : targetPiece.title;
    await this.downloadPieceAudio(targetPiece.id, downloadTitle, format);
    return targetPiece;
  }

  public importRecording(sequence: ActionSequence): Promise<ActionSequence> {
    return this.requestJson<ActionSequence>('/api/v1/recording/import', {
      method: 'POST',
      body: JSON.stringify(sequence),
    });
  }

  public getUnstrungAct(): Promise<UnstrungActFile> {
    return this.requestJson<UnstrungActFile>('/api/v1/recording/unstrung-act');
  }

  public importUnstrungAct(act: UnstrungActFile): Promise<UnstrungActFile> {
    return this.requestJson<UnstrungActFile>('/api/v1/recording/unstrung-act', {
      method: 'POST',
      body: JSON.stringify(act),
    });
  }

  /* ---- LLM, Humming & Storyboard ---- */

  public probeLlm(override?: { endpoint?: string; apiKey?: string; model?: string }): Promise<LlmProbeResult> {
    return this.requestJson<LlmProbeResult>('/api/v1/llm/probe', {
      method: 'POST',
      body: JSON.stringify(override ?? {}),
    });
  }

  public generateBranches(pieceId: string, measureIndex: number): Promise<BranchGenerationResult> {
    return this.requestJson<BranchGenerationResult>('/api/v1/llm/branches', {
      method: 'POST',
      body: JSON.stringify({ pieceId, measureIndex }),
    });
  }

  public composeFromText(req: TextComposeRequest): Promise<TextComposeResult> {
    return this.requestJson<TextComposeResult>('/api/v1/llm/text-compose', {
      method: 'POST',
      body: JSON.stringify(req),
    });
  }

  public transcribeHumming(opts?: { file?: File; captureId?: string }): Promise<HummingTranscription> {
    if (opts?.file) {
      const form = new FormData();
      form.append('file', opts.file, opts.file.name);
      return this.requestJson<HummingTranscription>('/api/v1/humming/transcribe', {
        method: 'POST',
        body: form,
      });
    }
    return this.requestJson<HummingTranscription>('/api/v1/humming/transcribe', {
      method: 'POST',
      body: JSON.stringify({ captureId: opts?.captureId ?? null }),
    });
  }

  public generateStoryboard(req: {
    transcription: HummingTranscription;
    prompt: string;
    styleId?: string | null;
    locale: Locale;
    title?: string;
  }): Promise<StoryboardResult> {
    return this.requestJson<StoryboardResult>('/api/v1/storyboard/generate', {
      method: 'POST',
      body: JSON.stringify(req),
    });
  }

  /* ---- GPU Worker, Audio Separation, Styles & Vocal ---- */

  public getGpuCapabilities(): Promise<GpuWorkerCapabilities> {
    return this.requestJson<GpuWorkerCapabilities>('/api/v1/gpu-worker/capabilities');
  }

  public separateAndTranscribeAudio(file: File, title?: string): Promise<AudioSeparationResult> {
    const form = new FormData();
    form.append('file', file, file.name);
    if (title) form.append('title', title);
    return this.requestJson<AudioSeparationResult>('/api/v1/audio/import-separate', {
      method: 'POST',
      body: form,
    });
  }

  public async listStyles(): Promise<StyleFingerprint[]> {
    const res = await this.requestJson<StyleFingerprint[] | { styles: StyleFingerprint[] }>(
      '/api/v1/styles',
    );
    return Array.isArray(res) ? res : res.styles ?? [];
  }

  public learnMidiStyle(name: string, files: File[]): Promise<StyleFingerprint> {
    const form = new FormData();
    form.append('name', name);
    for (const file of files) {
      form.append('files', file, file.name);
    }
    return this.requestJson<StyleFingerprint>('/api/v1/styles/learn-midi', {
      method: 'POST',
      body: form,
    });
  }

  public deleteStyle(id: string): Promise<void> {
    return this.requestJson<void>(`/api/v1/styles/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
  }

  public synthesizeVocal(req: VocalSynthRequest): Promise<VocalSynthResponse> {
    return this.requestJson<VocalSynthResponse>('/api/v1/vocal/synthesize', {
      method: 'POST',
      body: JSON.stringify(req),
    });
  }

  /* ---- MARW Personal Residual Weights ---- */

  public async listProfiles(): Promise<ProfileListResponse> {
    const res = await this.requestJson<ProfileListResponse | WeightSnapshotMeta[]>('/api/v1/profiles');
    if (Array.isArray(res)) {
      return {
        activeProfileId: res[0]?.profileId ?? 'default',
        profiles: Array.from(new Set(res.map((s) => s.profileId))),
        snapshots: res,
      };
    }
    return res;
  }

  public calibrateProfile(req: ProfileCalibrateRequest): Promise<ProfileActionResult> {
    return this.requestJson<ProfileActionResult>('/api/v1/profiles/calibrate', {
      method: 'POST',
      body: JSON.stringify(req),
    });
  }

  public dpoUpdateProfile(req: ProfileDpoRequest): Promise<ProfileActionResult> {
    return this.requestJson<ProfileActionResult>('/api/v1/profiles/dpo', {
      method: 'POST',
      body: JSON.stringify(req),
    });
  }

  public rollbackProfile(profileId: string, version: number): Promise<ProfileActionResult> {
    return this.requestJson<ProfileActionResult>('/api/v1/profiles/rollback', {
      method: 'POST',
      body: JSON.stringify({ profileId, version }),
    });
  }
}

export type WsConnectionState = 'connecting' | 'connected' | 'reconnecting' | 'disconnected';

export interface UnstrungWsHandlers {
  onStateChange?: (state: WsConnectionState) => void;
  onLatency?: (rttMs: number) => void;
  onHello?: (msg: Extract<WsServerMessage, { type: 'hello' }>) => void;
  onStatus?: (msg: Extract<WsServerMessage, { type: 'status' }>) => void;
  onTelemetry?: (msg: Extract<WsServerMessage, { type: 'telemetry' }>) => void;
  onActionEvent?: (event: ActionEvent) => void;
  onHummingStatus?: (status: HummingCaptureStatus) => void;
  onHardwareStatus?: (status: HardwareInputStatus) => void;
  onError?: (err: ApiErrorPayload) => void;
}

export class UnstrungWsClient {
  private ws: WebSocket | null = null;
  private handlers: UnstrungWsHandlers = {};
  private reconnectTimer: number | null = null;
  private keepaliveTimer: number | null = null;
  private backoffMs = 300;
  private disposed = false;
  private lastPingAt = 0;

  public setHandlers(handlers: UnstrungWsHandlers): void {
    this.handlers = handlers;
  }

  public connect(): void {
    this.disposed = false;
    this.clearTimers();
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    this.handlers.onStateChange?.('connecting');
    let socket: WebSocket;
    try {
      socket = new WebSocket(resolveWsUrl());
    } catch {
      this.scheduleReconnect();
      return;
    }
    this.ws = socket;

    socket.onopen = () => {
      this.backoffMs = 300;
      this.handlers.onStateChange?.('connected');
      this.sendPing();
      this.keepaliveTimer = window.setInterval(() => {
        this.sendPing();
      }, 3000);
    };

    socket.onmessage = (ev) => {
      if (typeof ev.data !== 'string') return;
      let msg: WsServerMessage;
      try {
        msg = JSON.parse(ev.data) as WsServerMessage;
      } catch {
        return;
      }
      switch (msg.type) {
        case 'pong':
          if (this.lastPingAt > 0) {
            this.handlers.onLatency?.(Math.max(0, Math.round(performance.now() - this.lastPingAt)));
          }
          break;
        case 'hello':
          this.handlers.onHello?.(msg);
          break;
        case 'status':
          this.handlers.onStatus?.(msg);
          break;
        case 'telemetry':
          this.handlers.onTelemetry?.(msg);
          break;
        case 'action_event':
          this.handlers.onActionEvent?.(msg);
          break;
        case 'humming_status':
          this.handlers.onHummingStatus?.(msg);
          break;
        case 'hardware_status':
          this.handlers.onHardwareStatus?.(msg);
          break;
        case 'error':
          this.handlers.onError?.(msg);
          break;
      }
    };

    socket.onclose = () => {
      this.clearKeepalive();
      if (!this.disposed) {
        this.handlers.onStateChange?.('reconnecting');
        this.scheduleReconnect();
      } else {
        this.handlers.onStateChange?.('disconnected');
      }
    };

    socket.onerror = () => {
      // onclose handles reconnect backoff cleanly.
    };
  }

  public reconnectNow(): void {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.backoffMs = 300;
    this.connect();
  }

  public dispose(): void {
    this.disposed = true;
    this.clearTimers();
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.handlers.onStateChange?.('disconnected');
  }

  private clearKeepalive(): void {
    if (this.keepaliveTimer !== null) {
      window.clearInterval(this.keepaliveTimer);
      this.keepaliveTimer = null;
    }
  }

  private clearTimers(): void {
    this.clearKeepalive();
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private scheduleReconnect(): void {
    if (this.disposed || this.reconnectTimer !== null) return;
    const delay = this.backoffMs;
    this.backoffMs = Math.min(5000, Math.round(this.backoffMs * 1.6));
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.disposed) {
        this.connect();
      }
    }, delay);
  }

  public send(msg: WsClientMessage): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    this.ws.send(JSON.stringify(msg));
    return true;
  }

  public sendPing(): void {
    this.lastPingAt = performance.now();
    this.send({ type: 'ping' });
  }

  public sendRawKey(event: RawKeyEvent): boolean {
    return this.send({ type: 'raw_key_event', ...event });
  }

  public sendMouseBaton(baton: RawMouseBaton): boolean {
    return this.send({ type: 'raw_mouse_baton', ...baton });
  }

  public sendGamepad(gamepad: RawGamepadState): boolean {
    return this.send({ type: 'raw_gamepad_state', ...gamepad });
  }

  public sendAnalogForce(sample: AnalogForceSample): boolean {
    return this.send({ type: 'analog_force', ...sample });
  }

  public sendDirectNote(channel: number, midi: number, velocity: number, isNoteOn: boolean): boolean {
    return this.send({ type: 'direct_note', channel, midi, velocity, isNoteOn });
  }

  public sendPitchBend(channel: number, value: number): boolean {
    return this.send({ type: 'pitch_bend', channel, value });
  }

  public setConductorConfig(config: ConductorConfig): boolean {
    return this.send({ type: 'set_conductor_config', config });
  }

  public setInstrumentBlend(blend: InstrumentBlend): boolean {
    return this.send({ type: 'set_instrument_blend', blend });
  }

  public setChannelGains(gains: Record<number, number>): boolean {
    return this.send({ type: 'set_channel_gains', gains });
  }

  public triggerChordPad(
    rootRelPc: number,
    quality: string,
    velocity: number,
    isNoteOn: boolean,
  ): boolean {
    return this.send({ type: 'trigger_chord_pad', rootRelPc, quality, velocity, isNoteOn });
  }

  public sendPhaseWheel(delta: number, velocity: number): boolean {
    return this.send({ type: 'phase_wheel', delta, velocity });
  }

  public setActiveBranch(branch: BranchKind, vampHold: boolean): boolean {
    return this.send({ type: 'set_active_branch', branch, vampHold });
  }

  public selectPiece(pieceId: string): boolean {
    return this.send({ type: 'select_piece', pieceId });
  }

  public transport(action: TransportAction, measureIndex?: number): boolean {
    return this.send({ type: 'transport', action, measureIndex });
  }

  public actionRecord(action: RecordAction): boolean {
    return this.send({ type: 'action_record', action });
  }

  public hummingCapture(action: HummingAction): boolean {
    return this.send({ type: 'humming_capture', action });
  }

  public updateBranchCache(pieceId: string, measureIndex: number, branches: BranchSet): boolean {
    return this.send({ type: 'update_branch_cache', pieceId, measureIndex, branches });
  }

  public appendComposedMeasures(params: {
    pieceId: string;
    measures: MeasureScore[];
    recommendedBranch: BranchKind;
    instrumentBlend: InstrumentBlend;
    moodLabel: string;
  }): boolean {
    return this.send({ type: 'append_composed_measures', ...params });
  }
}

export const unstrungApi = new UnstrungRestClient();
export const unstrungWs = new UnstrungWsClient();

export const exportRecordingAudioUrl = (format: AudioExportFormat = 'm4a'): string =>
  unstrungApi.exportRecordingAudioUrl(format);

export const downloadRecordingAudio = (format: AudioExportFormat = 'm4a'): Promise<Blob> =>
  unstrungApi.downloadRecordingAudio(format);

export const downloadPieceAudio = (
  pieceId: string,
  title: string,
  format: AudioExportFormat = 'm4a',
): Promise<Blob> => unstrungApi.downloadPieceAudio(pieceId, title, format);
