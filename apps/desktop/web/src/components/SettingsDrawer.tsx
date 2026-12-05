import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Loader2,
  Plus,
  RefreshCw,
  Save,
  Search,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  getStoredApiBaseUrl,
  unstrungApi,
  unstrungWs,
  setConfiguredApiBaseUrl,
} from '../api/client';
import { useI18n } from '../i18n';
import type {
  AnalogForceSample,
  ApiErrorPayload,
  AudioDevicesResponse,
  AudioEngineStatus,
  GpuWorkerCapabilities,
  HardwareInputStatus,
  LlmMode,
  LlmProbeResult,
  Locale,
  UnstrungConfig,
  SoundBankEntry,
  SoundBankFormat,
  SoundBankStatus,
} from '../types/protocol';
import { extractErrorMessage, formatBytes } from '../utils/musicFormat';
import { ApiErrorAlert } from './ErrorBanner';

interface SettingsDrawerProps {
  audioStatus: AudioEngineStatus | null;
  hardwareStatus: HardwareInputStatus | null;
  liveAnalogSample: AnalogForceSample | null;
  forceTouchSupported: boolean;
  onHardwareStatusUpdated: (status: HardwareInputStatus) => void;
  onAudioStatusUpdated: (status: AudioEngineStatus) => void;
  onLoadGlbFile: (file: File) => void;
  onResetBuiltInPiano: () => void;
}

const DEFAULT_CONFIG: UnstrungConfig = {
  locale: 'zh-CN',
  server: { bind_addr: '', osc_bind_addr: '' },
  storage: { data_dir: './data', repertoire_seed_dir: './assets/repertoire', soundbank_dir: './assets/soundbanks' },
  audio: { output_device: '', input_device: '', sample_rate: 48000, buffer_frames: 64, mlock_samples: false, reverb_mix: 0.24 },
  soundbanks: [],
  llm: { mode: 'openai_compatible', endpoint: '', model: '', api_key: '', api_key_env: 'UNSTRUNG_LLM_API_KEY', timeout_ms: 60000, disable_thinking: false },
  gpu_worker: { endpoint: '', api_key: '', api_key_env: 'UNSTRUNG_GPU_WORKER_KEY', timeout_ms: 120000 },
};

const OLLAMA_ENDPOINT = 'http://127.0.0.1:11434/v1';
const LM_STUDIO_ENDPOINT = 'http://127.0.0.1:1234/v1';
const LOCAL_OPENAI_ENDPOINT = 'http://127.0.0.1:8000/v1';

interface ProbedModelOption {
  id: string;
  isActive: boolean;
  isLoaded: boolean;
  prefix: string;
  engine?: string;
}

function getModelPrefix(id: string): string {
  const slash = id.indexOf('/');
  if (slash > 0 && slash <= 24) {
    const head = id.slice(0, slash).toLowerCase();
    if (/^[a-z0-9][a-z0-9_-]*$/.test(head)) return head;
  }
  const dot = id.indexOf('.');
  if (dot > 0 && dot <= 20) {
    const head = id.slice(0, dot).toLowerCase();
    const rest = id.slice(dot + 1);
    // Treat `provider.model-name` as a namespace prefix, avoiding version numbers like `gpt-4.1`.
    if (/^[a-z0-9][a-z0-9_-]*$/.test(head) && rest.length >= 2 && /[a-z]/i.test(rest)) {
      return head;
    }
  }
  return '';
}

function normalizeProbedModels(probe: LlmProbeResult, activeModel: string): ProbedModelOption[] {
  const loadedSet = new Set<string>(probe.loadedModels ?? []);
  const engineMap = new Map<string, string>();
  const orderedIds: string[] = [];
  const seen = new Set<string>();

  const registerItem = (raw: unknown) => {
    if (typeof raw === 'string') {
      const id = raw.trim();
      if (id && !seen.has(id)) {
        seen.add(id);
        orderedIds.push(id);
      }
      return;
    }
    if (raw && typeof raw === 'object') {
      const obj = raw as Record<string, unknown>;
      const rawId = typeof obj.id === 'string' ? obj.id : typeof obj.name === 'string' ? obj.name : '';
      const id = rawId.trim();
      if (!id) return;
      if (!seen.has(id)) {
        seen.add(id);
        orderedIds.push(id);
      }
      const station = obj.station && typeof obj.station === 'object' ? (obj.station as Record<string, unknown>) : null;
      if (obj.loaded === true || station?.loaded === true) {
        loadedSet.add(id);
      }
      const engine = typeof obj.engine === 'string' ? obj.engine : typeof station?.engine === 'string' ? station.engine : '';
      if (engine) engineMap.set(id, engine);
    }
  };

  for (const detail of probe.modelDetails ?? []) {
    registerItem(detail);
  }
  const extraData = (probe as unknown as { data?: unknown[] }).data;
  if (Array.isArray(extraData)) {
    for (const item of extraData) {
      registerItem(item);
    }
  }
  for (const m of probe.models ?? []) {
    registerItem(m);
  }

  return orderedIds
    .map((id, index) => ({
      id,
      isActive: id === activeModel,
      isLoaded: loadedSet.has(id),
      prefix: getModelPrefix(id),
      engine: engineMap.get(id),
      index,
    }))
    .sort((a, b) => {
      if (a.isActive !== b.isActive) return a.isActive ? -1 : 1;
      if (a.isLoaded !== b.isLoaded) return a.isLoaded ? -1 : 1;
      const prefixCmp = a.prefix.localeCompare(b.prefix);
      if (prefixCmp !== 0) return prefixCmp;
      return a.index - b.index;
    })
    .map(({ index: _idx, ...rest }) => rest);
}

export const SettingsDrawer: React.FC<SettingsDrawerProps> = ({
  audioStatus,
  hardwareStatus,
  liveAnalogSample,
  forceTouchSupported,
  onHardwareStatusUpdated,
  onAudioStatusUpdated,
  onLoadGlbFile,
  onResetBuiltInPiano,
}) => {
  const { locale, setLocale, t } = useI18n();

  const [backendUrl, setBackendUrl] = useState(getStoredApiBaseUrl);
  const [config, setConfig] = useState<UnstrungConfig>(DEFAULT_CONFIG);
  const [devices, setDevices] = useState<AudioDevicesResponse | null>(null);
  const [soundbankStatuses, setSoundbankStatuses] = useState<SoundBankStatus[]>([]);
  const [llmProbe, setLlmProbe] = useState<LlmProbeResult | null>(null);
  const [probingLlm, setProbingLlm] = useState(false);
  const [llmFilter, setLlmFilter] = useState('');
  const [llmMachineFilter, setLlmMachineFilter] = useState<string>('all');
  const [gpuCaps, setGpuCaps] = useState<GpuWorkerCapabilities | null>(null);
  const [rescanningHardware, setRescanningHardware] = useState(false);
  const [hardwareError, setHardwareError] = useState<ApiErrorPayload | null>(null);

  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [savedToast, setSavedToast] = useState(false);
  const [error, setError] = useState<ApiErrorPayload | null>(null);

  const glbInputRef = useRef<HTMLInputElement | null>(null);

  const loadAll = async () => {
    setLoading(true);
    setError(null);
    setHardwareError(null);
    try {
      const [cfgEnv, devRes, sbRes, hwRes] = await Promise.all([
        unstrungApi.getConfig(),
        unstrungApi.getAudioDevices().catch(() => null),
        unstrungApi.getSoundBanks().catch(() => null),
        unstrungApi.getHardwareInputs().catch((err) => {
          setHardwareError(extractErrorMessage(err));
          return null;
        }),
      ]);
      setConfig(cfgEnv.config);
      if (devRes) setDevices(devRes);
      if (sbRes) setSoundbankStatuses(sbRes);
      if (hwRes) onHardwareStatusUpdated(hwRes);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadAll();
  }, []);

  const handleSaveConfig = async () => {
    setSaving(true);
    setSavedToast(false);
    setError(null);
    try {
      await unstrungApi.updateConfig(config);
      setLocale(config.locale);
      setSavedToast(true);
      const sb = await unstrungApi.getSoundBanks().catch(() => null);
      if (sb) setSoundbankStatuses(sb);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setSaving(false);
    }
  };

  const handleApplyAudio = async () => {
    setError(null);
    try {
      const nextStatus = await unstrungApi.selectAudioDevice({
        outputDevice: config.audio.output_device,
        inputDevice: config.audio.input_device,
        sampleRate: config.audio.sample_rate,
        bufferFrames: config.audio.buffer_frames,
      });
      // Persist and hot-apply reverb_mix and live negotiated audio settings
      await unstrungApi.updateConfig(config);
      onAudioStatusUpdated(nextStatus);
      setSoundbankStatuses(nextStatus.soundbanks);
      setSavedToast(true);
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const handleReloadSoundbanks = async () => {
    setError(null);
    try {
      const res = await unstrungApi.reloadSoundBanks();
      setSoundbankStatuses(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const handleRescanHardware = async () => {
    setRescanningHardware(true);
    setHardwareError(null);
    try {
      const res = await unstrungApi.rescanHardwareInputs();
      onHardwareStatusUpdated(res);
    } catch (err) {
      setHardwareError(extractErrorMessage(err));
    } finally {
      setRescanningHardware(false);
    }
  };

  const handleProbeLlm = async (endpointOverride?: string) => {
    setError(null);
    setProbingLlm(true);
    try {
      const res = await unstrungApi.probeLlm({
        endpoint: endpointOverride ?? config.llm.endpoint,
        apiKey: config.llm.api_key === '***REDACTED***' ? undefined : config.llm.api_key,
        model: config.llm.model,
      });
      setLlmProbe(res);
      setLlmFilter('');
      setLlmMachineFilter('all');
      const normalized = normalizeProbedModels(res, config.llm.model);
      if (normalized.length > 0) {
        const cur = config.llm.model.trim();
        const exact = normalized.find((m) => m.id === cur);
        if (!exact) {
          const curBare = cur.includes('.') ? cur.slice(cur.indexOf('.') + 1) : cur;
          const matched =
            normalized.find((m) => {
              const mBare = m.id.includes('.') ? m.id.slice(m.id.indexOf('.') + 1) : m.id;
              return mBare === curBare;
            }) ??
            normalized.find((m) => m.isLoaded) ??
            normalized[0];
          if (matched) {
            setConfig((prev) => ({
              ...prev,
              llm: { ...prev.llm, model: matched.id },
            }));
          }
        }
      }
    } catch (err) {
      setLlmProbe(null);
      setError(extractErrorMessage(err));
    } finally {
      setProbingLlm(false);
    }
  };

  const applyLlmPreset = (endpoint: string) => {
    setConfig((prev) => ({
      ...prev,
      llm: { ...prev.llm, mode: 'openai_compatible', endpoint },
    }));
    void handleProbeLlm(endpoint);
  };

  const probedModels = useMemo(
    () => (llmProbe ? normalizeProbedModels(llmProbe, config.llm.model) : []),
    [llmProbe, config.llm.model],
  );

  const availablePrefixes = useMemo(() => {
    const counts = new Map<string, number>();
    for (const item of probedModels) {
      if (item.prefix) {
        counts.set(item.prefix, (counts.get(item.prefix) ?? 0) + 1);
      }
    }
    return Array.from(counts.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  }, [probedModels]);

  const loadedCount = useMemo(
    () => probedModels.filter((m) => m.isLoaded).length,
    [probedModels],
  );

  const filteredProbedModels = useMemo(() => {
    const q = llmFilter.trim().toLowerCase();
    return probedModels.filter((m) => {
      if (llmMachineFilter === 'loaded' && !m.isLoaded) return false;
      if (
        llmMachineFilter !== 'all' &&
        llmMachineFilter !== 'loaded' &&
        m.prefix !== llmMachineFilter
      ) {
        return false;
      }
      if (q && !m.id.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [probedModels, llmFilter, llmMachineFilter]);

  const handleProbeGpu = async () => {
    setError(null);
    try {
      const res = await unstrungApi.getGpuCapabilities();
      setGpuCaps(res);
    } catch (err) {
      setGpuCaps(null);
      setError(extractErrorMessage(err));
    }
  };

  const addSoundbankRow = () => {
    const nextChannel = config.soundbanks.length;
    const entry: SoundBankEntry = {
      channel: nextChannel,
      instrument: `channel_${nextChannel}`,
      name: `Bank ${nextChannel}`,
      category: 'keyboard',
      format: 'sf2',
      path: '',
      program: 0,
    };
    setConfig((prev) => ({ ...prev, soundbanks: [...prev.soundbanks, entry] }));
  };

  const updateSoundbankRow = (index: number, patch: Partial<SoundBankEntry>) => {
    setConfig((prev) => ({
      ...prev,
      soundbanks: prev.soundbanks.map((item, idx) =>
        idx === index ? { ...item, ...patch } : item,
      ),
    }));
  };

  const removeSoundbankRow = (index: number) => {
    setConfig((prev) => ({
      ...prev,
      soundbanks: prev.soundbanks.filter((_, idx) => idx !== index),
    }));
  };

  const activeSbStatuses =
    soundbankStatuses.length > 0 ? soundbankStatuses : audioStatus?.soundbanks ?? [];

  return (
    <div className="drawer-content">
      {error && <ApiErrorAlert error={error} />}
      {savedToast && (
        <div className="banner banner--ok">
          <CheckCircle2 size={14} />
          <span>{t.settings.savedOk}</span>
        </div>
      )}

      {/* Backend Connection & Locale */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.settings.backendTitle}</h4>
          <button type="button" className="btn btn--xs" onClick={() => void loadAll()}>
            <RefreshCw size={11} className={loading ? 'spin' : ''} />
            <span>{t.common.refresh}</span>
          </button>
        </div>

        <label className="field-label">
          <span>{t.settings.backendUrlLabel}</span>
          <div className="action-row">
            <input
              type="text"
              className="input input--sm"
              placeholder={t.settings.backendUrlPlaceholder}
              value={backendUrl}
              onChange={(e) => {
                setBackendUrl(e.target.value);
                setConfiguredApiBaseUrl(e.target.value);
              }}
            />
            <button
              type="button"
              className="btn btn--sm"
              onClick={() => {
                setConfiguredApiBaseUrl(backendUrl);
                unstrungWs.reconnectNow();
                void loadAll();
              }}
            >
              {t.settings.reconnectWs}
            </button>
          </div>
        </label>

        <label className="field-label">
          <span>{t.settings.localeLabel}</span>
          <select
            className="select select--sm"
            value={locale}
            onChange={(e) => {
              const next = e.target.value as Locale;
              setLocale(next);
              setConfig((prev) => ({ ...prev, locale: next }));
            }}
          >
            <option value="zh-CN">简体中文 (zh-CN)</option>
            <option value="en-US">English (en-US)</option>
          </select>
        </label>
      </section>

      {/* Audio Hardware */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.settings.audioTitle}</h4>
        </div>

        <label className="field-label">
          <span>{t.settings.outputDeviceLabel}</span>
          <select
            className="select select--sm"
            value={config.audio.output_device}
            onChange={(e) =>
              setConfig((prev) => ({
                ...prev,
                audio: { ...prev.audio, output_device: e.target.value },
              }))
            }
          >
            <option value="">OS Default</option>
            {(devices?.outputDevices ?? []).map((dev) => (
              <option key={dev.id} value={dev.name}>
                {dev.name}
                {dev.isBluetoothSuspect ? ' [Bluetooth High Latency]' : ''}
              </option>
            ))}
          </select>
        </label>

        <label className="field-label">
          <span>{t.settings.inputDeviceLabel}</span>
          <select
            className="select select--sm"
            value={config.audio.input_device}
            onChange={(e) =>
              setConfig((prev) => ({
                ...prev,
                audio: { ...prev.audio, input_device: e.target.value },
              }))
            }
          >
            <option value="">OS Default</option>
            {(devices?.inputDevices ?? []).map((dev) => (
              <option key={dev.id} value={dev.name}>
                {dev.name}
              </option>
            ))}
          </select>
        </label>

        <div className="row-2">
          <label className="field-label">
            <span>{t.settings.sampleRateLabel}</span>
            <select
              className="select select--sm"
              value={config.audio.sample_rate}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  audio: { ...prev.audio, sample_rate: Number(e.target.value) },
                }))
              }
            >
              <option value={44100}>44,100 Hz</option>
              <option value={48000}>48,000 Hz</option>
              <option value={96000}>96,000 Hz</option>
            </select>
          </label>

          <label className="field-label">
            <span>{t.settings.bufferFramesLabel}</span>
            <select
              className="select select--sm"
              value={config.audio.buffer_frames}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  audio: { ...prev.audio, buffer_frames: Number(e.target.value) },
                }))
              }
            >
              <option value={64}>64 frames</option>
              <option value={128}>128 frames</option>
              <option value={256}>256 frames</option>
            </select>
          </label>
        </div>

        <label className="slider-row">
          <div className="slider-row__head">
            <span>{t.settings.reverbMixLabel}</span>
            <span className="slider-row__val">
              {Math.round((config.audio.reverb_mix ?? 0.24) * 100)}%
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.02}
            value={config.audio.reverb_mix ?? 0.24}
            onChange={(e) => {
              const mix = Number(e.target.value);
              setConfig((prev) => ({
                ...prev,
                audio: { ...prev.audio, reverb_mix: mix },
              }));
            }}
          />
        </label>

        <label className="toggle-row">
          <input
            type="checkbox"
            checked={config.audio.mlock_samples}
            onChange={(e) =>
              setConfig((prev) => ({
                ...prev,
                audio: { ...prev.audio, mlock_samples: e.target.checked },
              }))
            }
          />
          <span>{t.settings.mlockSamplesLabel}</span>
        </label>

        <button type="button" className="btn btn--sm" onClick={() => void handleApplyAudio()}>
          {t.settings.applyAudioBtn}
        </button>
      </section>

      {/* Continuous Analog Hardware Inputs */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.settings.hardwareTitle}</h4>
          <button
            type="button"
            className="btn btn--xs"
            disabled={rescanningHardware}
            onClick={() => void handleRescanHardware()}
          >
            <RefreshCw size={11} className={rescanningHardware ? 'spin' : ''} />
            <span>{t.settings.hardwareRescanBtn}</span>
          </button>
        </div>

        {hardwareError && <ApiErrorAlert error={hardwareError} />}

        <div className="stat-grid">
          <div className="stat-box">
            <span className="stat-box__label">{t.settings.hardwareUdpLabel}</span>
            <strong>{hardwareStatus?.oscUdpAddr ?? '--'}</strong>
          </div>
          <div className="stat-box">
            <span className="stat-box__label">
              {t.settings.hardwareBinaryCount} / {t.settings.hardwareOscCount}
            </span>
            <strong>
              {hardwareStatus?.binaryPacketCount ?? 0} / {hardwareStatus?.oscPacketCount ?? 0}
            </strong>
          </div>
        </div>

        <div className="panel-subcard">
          <div className="panel-section__head">
            <span className="muted-inline">{t.settings.hardwareForceTouchLabel}</span>
            <span
              className={`badge ${
                hardwareStatus?.forceTouchReady
                  ? 'badge--ok'
                  : forceTouchSupported
                    ? 'badge--warn'
                    : 'badge--subtle'
              }`}
            >
              {hardwareStatus?.forceTouchReady
                ? t.settings.hardwareForceTouchActive
                : forceTouchSupported
                  ? t.settings.hardwareForceTouchSupported
                  : t.settings.hardwareForceTouchUnsupported}
            </span>
          </div>

          {(() => {
            const livePressure = Math.max(
              0,
              Math.min(
                1,
                Math.max(
                  liveAnalogSample?.pressure ?? 0,
                  hardwareStatus?.activePressure ?? 0,
                ),
              ),
            );
            const liveBend =
              liveAnalogSample && Math.abs(liveAnalogSample.x) > 0.02
                ? liveAnalogSample.x
                : hardwareStatus?.activeBend ?? 0;
            const livePedal = Math.max(
              0,
              Math.min(
                1,
                Math.max(
                  liveAnalogSample?.pedal ?? 0,
                  hardwareStatus?.activePedal ?? 0,
                ),
              ),
            );
            const activeSource =
              (liveAnalogSample && liveAnalogSample.pressure > 0.02
                ? liveAnalogSample.source
                : null) ?? hardwareStatus?.activeSource;

            return (
              <div className="analog-meters">
                <div className="meter-item">
                  <div className="slider-row__head">
                    <span>{t.settings.hardwarePressureMeter}</span>
                    <span className="slider-row__val">
                      {Math.round(livePressure * 100)}%
                      {activeSource ? ` · ${t.settings.hardwareSourceLabels[activeSource]}` : ''}
                    </span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-track__fill"
                      style={{ width: `${Math.round(livePressure * 100)}%` }}
                    />
                  </div>
                </div>

                <div className="meter-item">
                  <div className="slider-row__head">
                    <span>{t.settings.hardwareBendMeter}</span>
                    <span className="slider-row__val">
                      {liveBend >= 0 ? '+' : ''}
                      {(liveBend * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div className="residual-row__track">
                    <div className="residual-row__center" />
                    <div
                      className="residual-row__fill"
                      style={{
                        left: liveBend >= 0 ? '50%' : `${50 + Math.max(-1, liveBend) * 50}%`,
                        width: `${Math.min(50, Math.abs(liveBend) * 50)}%`,
                      }}
                    />
                  </div>
                </div>

                <div className="meter-item">
                  <div className="slider-row__head">
                    <span>{t.settings.hardwarePedalMeter}</span>
                    <span className="slider-row__val">{Math.round(livePedal * 100)}%</span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-track__fill progress-track__fill--cyan"
                      style={{ width: `${Math.round(livePedal * 100)}%` }}
                    />
                  </div>
                </div>
              </div>
            );
          })()}
        </div>

        {(hardwareStatus?.devices ?? []).length === 0 ? (
          <div className="muted-note">{t.settings.hardwareEmptyDevices}</div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>{t.settings.sbName}</th>
                  <th>Source</th>
                  <th>Hz / Ch</th>
                  <th>{t.settings.sbStatus}</th>
                </tr>
              </thead>
              <tbody>
                {(hardwareStatus?.devices ?? []).map((dev) => (
                  <tr key={dev.id}>
                    <td>
                      <div>{dev.name}</div>
                      {dev.detail && <div className="muted-note">{dev.detail}</div>}
                    </td>
                    <td>{t.settings.hardwareSourceLabels[dev.source] ?? dev.source}</td>
                    <td>
                      {dev.sampleRateHz}Hz · {dev.channels}ch
                    </td>
                    <td>
                      <span className={`badge ${dev.connected ? 'badge--ok' : 'badge--subtle'}`}>
                        {dev.connected ? t.common.available : t.common.unavailable}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* SoundBanks */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.settings.soundbanksTitle}</h4>
          <div className="action-row">
            <button type="button" className="btn btn--xs" onClick={addSoundbankRow}>
              <Plus size={12} />
              <span>{t.settings.addSoundbankBtn}</span>
            </button>
            <button
              type="button"
              className="btn btn--xs"
              onClick={() => void handleReloadSoundbanks()}
            >
              <RefreshCw size={11} />
              <span>{t.settings.reloadSoundbanksBtn}</span>
            </button>
          </div>
        </div>

        {activeSbStatuses.length > 0 && (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>{t.settings.sbChannel}</th>
                  <th>{t.settings.sbInstrument}</th>
                  <th>{t.settings.sbFormat}</th>
                  <th>{t.settings.sbZones}</th>
                  <th>{t.settings.sbMemory}</th>
                  <th>{t.settings.sbStatus}</th>
                </tr>
              </thead>
              <tbody>
                {activeSbStatuses.map((sb) => (
                  <tr key={`${sb.channel}-${sb.instrument}`}>
                    <td>{sb.channel}</td>
                    <td>{sb.instrument}</td>
                    <td>{sb.format.toUpperCase()}</td>
                    <td>{sb.zoneCount}</td>
                    <td>
                      {formatBytes(sb.memoryBytes)}
                      {sb.mlocked ? ' [mlock]' : ''}
                    </td>
                    <td>
                      {sb.loaded && !sb.error ? (
                        <span className="badge badge--ok">{t.common.available}</span>
                      ) : (
                        <span
                          className="badge badge--error"
                          title={sb.error?.actionHint ?? sb.error?.message ?? sb.path}
                        >
                          <AlertTriangle size={11} /> {sb.error?.code ?? 'ERR'}
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className="sb-editor-list">
          {config.soundbanks.map((entry, idx) => (
            <div key={idx} className="sb-row">
              <div className="sb-row__top">
                <input
                  type="number"
                  className="input input--xs input--ch"
                  value={entry.channel}
                  min={0}
                  max={15}
                  onChange={(e) =>
                    updateSoundbankRow(idx, { channel: Number(e.target.value) || 0 })
                  }
                />
                <input
                  type="text"
                  className="input input--xs"
                  placeholder={t.settings.sbInstrument}
                  value={entry.instrument}
                  onChange={(e) => updateSoundbankRow(idx, { instrument: e.target.value })}
                />
                <input
                  type="text"
                  className="input input--xs"
                  placeholder={t.settings.sbName}
                  value={entry.name}
                  onChange={(e) => updateSoundbankRow(idx, { name: e.target.value })}
                />
                <select
                  className="select select--xs"
                  value={entry.format}
                  onChange={(e) =>
                    updateSoundbankRow(idx, { format: e.target.value as SoundBankFormat })
                  }
                >
                  <option value="sf2">SF2</option>
                  <option value="sfz">SFZ</option>
                  <option value="exs24">EXS24</option>
                </select>
                <input
                  type="number"
                  className="input input--xs input--ch"
                  title={t.settings.sbProgram}
                  value={entry.program}
                  min={0}
                  max={127}
                  onChange={(e) =>
                    updateSoundbankRow(idx, { program: Number(e.target.value) || 0 })
                  }
                />
                <button
                  type="button"
                  className="btn btn--xs btn--icon"
                  onClick={() => removeSoundbankRow(idx)}
                >
                  <Trash2 size={12} />
                </button>
              </div>
              <input
                type="text"
                className="input input--xs"
                placeholder={t.settings.sbPath}
                value={entry.path}
                onChange={(e) => updateSoundbankRow(idx, { path: e.target.value })}
              />
            </div>
          ))}
        </div>
      </section>

      {/* OpenAI-Compatible LLM */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.settings.llmTitle}</h4>
        </div>

        <label className="field-label">
          <span>{t.settings.llmModeLabel}</span>
          <select
            className="select select--sm"
            value={config.llm.mode}
            onChange={(e) =>
              setConfig((prev) => ({
                ...prev,
                llm: { ...prev.llm, mode: e.target.value as LlmMode },
              }))
            }
          >
            <option value="disabled">{t.settings.llmModeDisabled}</option>
            <option value="openai_compatible">{t.settings.llmModeOpenai}</option>
          </select>
        </label>

        <label className="field-label">
          <span>{t.settings.llmEndpointLabel}</span>
          <input
            type="text"
            className="input input--sm"
            placeholder="http://127.0.0.1:11434/v1 or https://api.openai.com/v1"
            value={config.llm.endpoint}
            onChange={(e) =>
              setConfig((prev) => ({
                ...prev,
                llm: { ...prev.llm, endpoint: e.target.value },
              }))
            }
          />
        </label>

        <div className="preset-pills-row">
          <button
            type="button"
            className={`tag-chip tag-chip--btn ${
              config.llm.endpoint.replace(/\/+$/, '') === OLLAMA_ENDPOINT ? 'is-selected' : ''
            }`}
            onClick={() => applyLlmPreset(OLLAMA_ENDPOINT)}
          >
            {t.settings.llmPresetOllama}
          </button>
          <button
            type="button"
            className={`tag-chip tag-chip--btn ${
              config.llm.endpoint.replace(/\/+$/, '') === LM_STUDIO_ENDPOINT ? 'is-selected' : ''
            }`}
            onClick={() => applyLlmPreset(LM_STUDIO_ENDPOINT)}
          >
            {t.settings.llmPresetLmStudio}
          </button>
          <button
            type="button"
            className={`tag-chip tag-chip--btn ${
              config.llm.endpoint.replace(/\/+$/, '') === LOCAL_OPENAI_ENDPOINT ? 'is-selected' : ''
            }`}
            onClick={() => applyLlmPreset(LOCAL_OPENAI_ENDPOINT)}
          >
            {t.settings.llmPresetLocalOpenai}
          </button>
        </div>
        <div className="muted-note">{t.settings.llmEndpointHint}</div>

        <div className="row-2">
          <label className="field-label">
            <span>{t.settings.llmModelLabel}</span>
            <input
              type="text"
              className="input input--sm"
              value={config.llm.model}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  llm: { ...prev.llm, model: e.target.value },
                }))
              }
            />
          </label>
          <label className="field-label">
            <span>{t.settings.llmTimeoutLabel}</span>
            <input
              type="number"
              className="input input--sm"
              value={config.llm.timeout_ms}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  llm: { ...prev.llm, timeout_ms: Number(e.target.value) || 20000 },
                }))
              }
            />
          </label>
        </div>

        <div className="row-2">
          <label className="field-label">
            <span>{t.settings.llmApiKeyLabel}</span>
            <input
              type="password"
              className="input input--sm"
              value={config.llm.api_key}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  llm: { ...prev.llm, api_key: e.target.value },
                }))
              }
            />
          </label>
          <label className="field-label">
            <span>{t.settings.llmApiKeyEnvLabel}</span>
            <input
              type="text"
              className="input input--sm"
              value={config.llm.api_key_env}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  llm: { ...prev.llm, api_key_env: e.target.value },
                }))
              }
            />
          </label>
        </div>

        <label className="toggle-row">
          <input
            type="checkbox"
            checked={Boolean(config.llm.disable_thinking)}
            onChange={(e) =>
              setConfig((prev) => ({
                ...prev,
                llm: { ...prev.llm, disable_thinking: e.target.checked },
              }))
            }
          />
          <span>{t.settings.llmDisableThinkingLabel}</span>
        </label>

        <button
          type="button"
          className="btn btn--sm"
          disabled={probingLlm}
          onClick={() => void handleProbeLlm()}
        >
          {probingLlm && <Loader2 size={12} className="spin" />}
          <span>{probingLlm ? t.settings.llmProbeBusy : t.settings.llmProbeBtn}</span>
        </button>

        {llmProbe && (
          <div className="panel-subcard">
            <div className="muted-inline">
              {llmProbe.endpoint} · {llmProbe.latencyMs.toFixed(1)} ms · {probedModels.length}
            </div>
            <div className="muted-inline">{t.settings.llmModelsAvailable}</div>

            {probedModels.length > 8 && (
              <div className="model-picker-toolbar">
                <div className="search-row">
                  <Search size={12} />
                  <input
                    type="text"
                    className="input input--xs"
                    placeholder={t.settings.llmModelFilterPlaceholder}
                    value={llmFilter}
                    onChange={(e) => setLlmFilter(e.target.value)}
                  />
                </div>
                <div className="tag-list">
                  <button
                    type="button"
                    className={`tag-chip tag-chip--btn ${
                      llmMachineFilter === 'all' ? 'is-selected' : ''
                    }`}
                    onClick={() => setLlmMachineFilter('all')}
                  >
                    {t.settings.llmFilterAll} ({probedModels.length})
                  </button>
                  {loadedCount > 0 && (
                    <button
                      type="button"
                      className={`tag-chip tag-chip--btn ${
                        llmMachineFilter === 'loaded' ? 'is-selected' : ''
                      }`}
                      onClick={() => setLlmMachineFilter('loaded')}
                    >
                      {t.settings.llmFilterLoaded} ({loadedCount})
                    </button>
                  )}
                  {availablePrefixes.map(([prefix, count]) => (
                    <button
                      key={prefix}
                      type="button"
                      className={`tag-chip tag-chip--btn ${
                        llmMachineFilter === prefix ? 'is-selected' : ''
                      }`}
                      onClick={() => setLlmMachineFilter(prefix)}
                    >
                      {prefix}.* ({count})
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="tag-list">
              {filteredProbedModels.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  className={`tag-chip tag-chip--btn ${
                    m.isActive ? 'is-selected' : m.isLoaded ? 'tag-chip--loaded-model' : ''
                  }`}
                  onClick={() =>
                    setConfig((prev) => ({
                      ...prev,
                      llm: { ...prev.llm, model: m.id },
                    }))
                  }
                >
                  <span>{m.id}</span>
                  {m.isActive && (
                    <span className="model-chip-badge">{t.settings.llmActiveBadge}</span>
                  )}
                  {!m.isActive && m.isLoaded && (
                    <span className="model-chip-badge model-chip-badge--ok">
                      {t.settings.llmLoadedBadge}
                    </span>
                  )}
                </button>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* GPU Worker */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.settings.gpuTitle}</h4>
        </div>

        <label className="field-label">
          <span>{t.settings.gpuEndpointLabel}</span>
          <input
            type="text"
            className="input input--sm"
            placeholder="http://127.0.0.1:17891"
            value={config.gpu_worker.endpoint}
            onChange={(e) =>
              setConfig((prev) => ({
                ...prev,
                gpu_worker: { ...prev.gpu_worker, endpoint: e.target.value },
              }))
            }
          />
        </label>

        <div className="row-2">
          <label className="field-label">
            <span>{t.settings.gpuApiKeyLabel}</span>
            <input
              type="password"
              className="input input--sm"
              value={config.gpu_worker.api_key}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  gpu_worker: { ...prev.gpu_worker, api_key: e.target.value },
                }))
              }
            />
          </label>
          <label className="field-label">
            <span>{t.settings.gpuTimeoutLabel}</span>
            <input
              type="number"
              className="input input--sm"
              value={config.gpu_worker.timeout_ms}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  gpu_worker: {
                    ...prev.gpu_worker,
                    timeout_ms: Number(e.target.value) || 120000,
                  },
                }))
              }
            />
          </label>
        </div>

        <button type="button" className="btn btn--sm" onClick={() => void handleProbeGpu()}>
          {t.settings.gpuProbeBtn}
        </button>

        {gpuCaps && (
          <div className="panel-subcard">
            <div className="muted-inline">
              {t.settings.gpuDeviceLabel}: <strong>{gpuCaps.device}</strong> ({gpuCaps.deviceName})
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>{t.settings.gpuMatrixTitle}</th>
                    <th>Backend</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(gpuCaps.backends).map(([capName, cap]) => (
                    <tr key={capName}>
                      <td>{capName}</td>
                      <td>{cap.backendName || '--'}</td>
                      <td>
                        {cap.available ? (
                          <span className="badge badge--ok">{t.common.available}</span>
                        ) : (
                          <span className="badge badge--error" title={cap.installHint ?? ''}>
                            {t.common.unavailable}
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      {/* External 3D GLB Piano Model */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.settings.stageModelTitle}</h4>
        </div>
        <div className="muted-note">{t.settings.stageModelDesc}</div>
        <div className="action-row">
          <button
            type="button"
            className="btn btn--sm"
            onClick={() => glbInputRef.current?.click()}
          >
            <Upload size={13} />
            <span>{t.topbar.loadGlb}</span>
          </button>
          <button type="button" className="btn btn--sm" onClick={onResetBuiltInPiano}>
            {t.topbar.resetGlb}
          </button>
          <input
            ref={glbInputRef}
            type="file"
            accept=".glb,.gltf"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onLoadGlbFile(file);
              e.target.value = '';
            }}
          />
        </div>
      </section>

      <div className="sticky-footer">
        <button
          type="button"
          className="btn btn--md btn--accent"
          disabled={saving}
          onClick={() => void handleSaveConfig()}
        >
          <Save size={14} />
          <span>{saving ? t.common.loading : t.settings.saveAllConfigBtn}</span>
        </button>
      </div>
    </div>
  );
};
