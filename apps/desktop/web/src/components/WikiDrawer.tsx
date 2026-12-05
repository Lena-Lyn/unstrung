import React, { useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Cpu,
  Gamepad2,
  Keyboard,
  Piano,
  PlayCircle,
  Settings,
  Sliders,
  Type,
  Wrench,
} from 'lucide-react';
import { useI18n } from '../i18n';
import type { WikiTabId } from '../i18n/types';
import type { StageViewMode } from '../scene/StageTypes';
import type {
  AudioEngineStatus,
  ConductorTelemetry,
  ControlMode,
} from '../types/protocol';

interface WikiDrawerProps {
  activeMode: ControlMode;
  viewMode: StageViewMode;
  audioStatus: AudioEngineStatus | null;
  telemetry: ConductorTelemetry | null;
  llmConfigured: boolean;
  gpuWorkerConfigured: boolean;
  s1Status: 'rules' | 'llm' | 'err';
  onSelectMode: (mode: ControlMode) => void;
  onToggleViewMode: () => void;
  onOpenSettings: () => void;
  onClose: () => void;
}

const TAB_ORDER: Array<{ id: WikiTabId; icon: React.ReactNode }> = [
  { id: 'core', icon: <PlayCircle size={13} /> },
  { id: 'conductor', icon: <Gamepad2 size={13} /> },
  { id: 'typing', icon: <Type size={13} /> },
  { id: 'alien_rack', icon: <Piano size={13} /> },
  { id: 'compute', icon: <Cpu size={13} /> },
  { id: 'troubleshoot', icon: <Wrench size={13} /> },
];

export const WikiDrawer: React.FC<WikiDrawerProps> = ({
  activeMode,
  viewMode,
  audioStatus,
  telemetry,
  llmConfigured,
  gpuWorkerConfigured,
  s1Status,
  onSelectMode,
  onToggleViewMode,
  onOpenSettings,
  onClose,
}) => {
  const { t } = useI18n();
  const [tab, setTab] = useState<WikiTabId>('core');

  const w = t.wiki;
  const audioOk = Boolean(audioStatus?.running);
  const hidActive = Boolean(telemetry?.globalHidActive);

  return (
    <div className="drawer-content wiki-drawer">
      <div className="wiki-header">
        <BookOpen size={18} className="text-accent" />
        <div>
          <h3>{w.title}</h3>
          <div className="muted-note">{w.subtitle}</div>
        </div>
      </div>

      {/* Live Engine Status Strip */}
      <div className="wiki-status-grid">
        <div className="wiki-status-chip">
          <span
            className={`wiki-dot ${
              audioStatus?.outputIsBluetoothSuspect
                ? 'is-red'
                : audioOk
                  ? 'is-ok'
                  : 'is-warn'
            }`}
          />
          <span>
            {w.statusStrip.audioEngine}:{' '}
            {audioOk
              ? `${audioStatus?.outputDeviceName || 'CoreAudio'} (${audioStatus?.estimatedOutputLatencyMs.toFixed(1) ?? '--'} ms)`
              : w.statusStrip.disconnected}
          </span>
        </div>
        <div className="wiki-status-chip">
          <Keyboard size={12} className="text-accent" />
          <span>{hidActive ? w.statusStrip.hidReady : w.statusStrip.hidWindowOnly}</span>
        </div>
        <div className="wiki-status-chip">
          <CheckCircle2 size={12} className="text-accent" />
          <span>
            {w.statusStrip.currentMode}: {t.modes[activeMode]}
          </span>
        </div>
        <div className="wiki-status-chip">
          <Activity size={12} />
          <span>
            {w.statusStrip.s1Status}:{' '}
            {!llmConfigured
              ? t.topbar.s1Rules
              : s1Status === 'err'
                ? t.topbar.s1Err
                : s1Status === 'llm'
                  ? t.topbar.s1Llm
                  : t.topbar.s1Rules}{' '}
            · GPU:{' '}
            {gpuWorkerConfigured ? t.common.available : t.common.unavailable}
          </span>
        </div>
      </div>

      {/* 4 One-Click Interactive Actions */}
      <div className="wiki-action-bar">
        <span className="muted-note">{w.actions.label}</span>
        <button
          type="button"
          className={`btn btn--xs ${activeMode === 'free_conductor' ? 'btn--accent' : ''}`}
          onClick={() => {
            onSelectMode('free_conductor');
            onClose();
          }}
        >
          <Keyboard size={11} />
          <span>{w.actions.switchFree}</span>
        </button>
        <button
          type="button"
          className={`btn btn--xs ${activeMode === 'typing_music' ? 'btn--accent' : ''}`}
          onClick={() => {
            onSelectMode('typing_music');
            onClose();
          }}
        >
          <Type size={11} />
          <span>{w.actions.switchTyping}</span>
        </button>
        <button
          type="button"
          className="btn btn--xs"
          onClick={() => {
            onToggleViewMode();
          }}
        >
          <Piano size={11} />
          <span>
            {w.actions.toggleStage} ({viewMode === 'alien' ? t.topbar.viewAlien : t.topbar.viewPiano})
          </span>
        </button>
        <button
          type="button"
          className="btn btn--xs"
          onClick={() => {
            onOpenSettings();
          }}
        >
          <Settings size={11} />
          <span>{w.actions.openSettings}</span>
        </button>
      </div>

      {/* 6 Interactive Tabs */}
      <nav className="wiki-tabs-bar" aria-label={w.title}>
        {TAB_ORDER.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`wiki-tab-btn ${tab === item.id ? 'is-active' : ''}`}
            onClick={() => setTab(item.id)}
          >
            {item.icon}
            <span>{w.tabs[item.id]}</span>
          </button>
        ))}
      </nav>

      {/* Tab Body */}
      {tab === 'core' && (
        <div className="wiki-sections">
          <section className="panel-section">
            <h4>{w.core.archTitle}</h4>
            <p className="wiki-summary">{w.core.archSummary}</p>
            <ul className="compact-list">
              {w.core.archBullets.map((b, i) => (
                <li key={i}>{b}</li>
              ))}
            </ul>
          </section>

          <section className="panel-section">
            <h4>{w.core.stepsTitle}</h4>
            <div className="wiki-steps-grid">
              {w.core.steps.map((s) => (
                <div key={s.num} className="panel-subcard">
                  <span className="badge badge--ok">{s.num}</span>
                  <strong>{s.title}</strong>
                  <div className="muted-note">{s.body}</div>
                </div>
              ))}
            </div>
          </section>
        </div>
      )}

      {tab === 'conductor' && (
        <div className="wiki-sections">
          <section className="panel-section">
            <h4>{w.conductor.title}</h4>
            <ul className="compact-list">
              {w.conductor.bullets.map((b, i) => (
                <li key={i}>{b}</li>
              ))}
            </ul>
          </section>
          <section className="panel-section">
            <div className="wiki-steps-grid">
              {w.conductor.peripherals.map((p) => (
                <div key={p.title} className="panel-subcard">
                  <strong>
                    <Sliders size={12} className="text-accent" /> {p.title}
                  </strong>
                  <div className="muted-note">{p.body}</div>
                </div>
              ))}
            </div>
          </section>
        </div>
      )}

      {tab === 'typing' && (
        <div className="wiki-sections">
          <section className="panel-section">
            <h4>{w.typing.subModesTitle}</h4>
            <div className="wiki-steps-grid">
              {w.typing.subModes.map((sm) => (
                <div key={sm.title} className="panel-subcard">
                  <strong>{sm.title}</strong>
                  <div className="muted-note">{sm.body}</div>
                </div>
              ))}
            </div>
          </section>

          <section className="panel-section">
            <h4>{w.typing.imeTitle}</h4>
            <p className="wiki-summary">{w.typing.imeBody}</p>
          </section>

          <section className="panel-section">
            <h4>{w.typing.tableTitle}</h4>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>{w.typing.tableCols[0]}</th>
                    <th>{w.typing.tableCols[1]}</th>
                    <th>{w.typing.tableCols[2]}</th>
                  </tr>
                </thead>
                <tbody>
                  {w.typing.rows.map((row) => (
                    <tr key={row.action}>
                      <td>
                        <strong>{row.action}</strong>
                      </td>
                      <td className="muted-note">{row.detail}</td>
                      <td>{row.effect}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {tab === 'alien_rack' && (
        <div className="wiki-sections">
          <section className="panel-section">
            <h4>{w.alienRack.alienTitle}</h4>
            <div className="wiki-kv-list">
              {w.alienRack.alienItems.map((item) => (
                <div key={item.label} className="panel-subcard">
                  <strong>{item.label}</strong>
                  <span className="muted-note">{item.desc}</span>
                </div>
              ))}
            </div>
          </section>

          <section className="panel-section">
            <h4>{w.alienRack.rackTitle}</h4>
            <ul className="compact-list">
              {w.alienRack.rackBullets.map((b, i) => (
                <li key={i}>{b}</li>
              ))}
            </ul>
          </section>
        </div>
      )}

      {tab === 'compute' && (
        <div className="wiki-sections">
          <section className="panel-section">
            <h4>{w.compute.marwTitle}</h4>
            <ul className="compact-list">
              {w.compute.marwBullets.map((b, i) => (
                <li key={i}>{b}</li>
              ))}
            </ul>
          </section>

          <section className="panel-section">
            <h4>{w.compute.hummingTitle}</h4>
            <ul className="compact-list">
              {w.compute.hummingBullets.map((b, i) => (
                <li key={i}>{b}</li>
              ))}
            </ul>
          </section>
        </div>
      )}

      {tab === 'troubleshoot' && (
        <div className="wiki-sections">
          <section className="panel-section">
            <h4>
              <AlertTriangle size={13} className="text-accent" /> {w.troubleshoot.faqTitle}
            </h4>
            <div className="wiki-kv-list">
              {w.troubleshoot.faqs.map((item) => (
                <div key={item.q} className="panel-subcard">
                  <strong>{item.q}</strong>
                  <span className="muted-note">{item.a}</span>
                </div>
              ))}
            </div>
          </section>

          <section className="panel-section">
            <h4>{w.troubleshoot.metricsTitle}</h4>
            <div className="table-wrap">
              <table className="data-table">
                <tbody>
                  {w.troubleshoot.metrics.map((m) => (
                    <tr key={m.label}>
                      <td>
                        <strong>{m.label}</strong>
                      </td>
                      <td>{m.value}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}
    </div>
  );
};
