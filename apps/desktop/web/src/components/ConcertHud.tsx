import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  ChevronDown,
  Languages,
  Mic,
  Music2,
  PanelTopOpen,
  Pause,
  Play,
  Plus,
  Settings,
  Sparkles,
  X,
} from 'lucide-react';
import type { WsConnectionState } from '../api/client';
import { useI18n } from '../i18n';
import { getInstrumentPalette } from '../scene/alien/InstrumentPalette';
import type {
  ApiErrorPayload,
  AudioEngineStatus,
  ConcertPiece,
  ConductorTelemetry,
  HardwareInputStatus,
  PieceSummary,
} from '../types/protocol';

interface ConcertHudProps {
  pieces: PieceSummary[];
  activePiece: ConcertPiece | null;
  telemetry: ConductorTelemetry | null;
  isShowcasePlaying: boolean;
  audioStatus: AudioEngineStatus | null;
  channelGains: Record<number, number>;
  wsState: WsConnectionState;
  transientErrors: ApiErrorPayload[];
  liveAnalogPressure: number;
  hardwareStatus: HardwareInputStatus | null;
  onSelectPiece: (pieceId: string) => void;
  onOpenQuickHum: () => void;
  onToggleShowcase: () => void;
  onOpenWorkbench: () => void;
  onOpenSettingsUnderLid: () => void;
  onDismissTransientError: (index: number) => void;
  onSoloChannel: (channel: number) => void;
  onToggleLayerChannel: (channel: number) => void;
}

export const ConcertHud: React.FC<ConcertHudProps> = ({
  pieces,
  activePiece,
  telemetry,
  isShowcasePlaying,
  audioStatus,
  channelGains,
  wsState,
  transientErrors,
  liveAnalogPressure,
  hardwareStatus,
  onSelectPiece,
  onOpenQuickHum,
  onToggleShowcase,
  onOpenWorkbench,
  onOpenSettingsUnderLid,
  onDismissTransientError,
  onSoloChannel,
  onToggleLayerChannel,
}) => {
  const { locale, setLocale, t } = useI18n();

  const [piecePickerOpen, setPiecePickerOpen] = useState(false);
  const [soundbankOpen, setSoundbankOpen] = useState(false);
  const [soundbankPinned, setSoundbankPinned] = useState(false);
  const [errorPopoverOpen, setErrorPopoverOpen] = useState(false);

  const hudRef = useRef<HTMLDivElement | null>(null);
  const hoverCloseTimerRef = useRef<number | null>(null);

  useEffect(() => {
    const onDocPointerDown = (e: PointerEvent) => {
      if (!hudRef.current) return;
      const target = e.target as HTMLElement | null;
      if (target && target.closest('.concert-popover-anchor')) return;
      setPiecePickerOpen(false);
      setErrorPopoverOpen(false);
      setSoundbankPinned(false);
      setSoundbankOpen(false);
    };
    document.addEventListener('pointerdown', onDocPointerDown);
    return () => {
      document.removeEventListener('pointerdown', onDocPointerDown);
      if (hoverCloseTimerRef.current !== null) {
        window.clearTimeout(hoverCloseTimerRef.current);
      }
    };
  }, []);

  const currentPieceId = activePiece?.id ?? telemetry?.pieceId ?? '';
  const activePieceSummary = useMemo(
    () => pieces.find((p) => p.id === currentPieceId) ?? null,
    [pieces, currentPieceId],
  );

  const displayPieceTitle = useMemo(() => {
    const rawZh = activePiece?.title || activePieceSummary?.title;
    const rawEn = activePiece?.titleEn || activePieceSummary?.titleEn;
    const picked = locale === 'en-US' ? rawEn || rawZh : rawZh || rawEn;
    if (!picked) return t.app.noPieceSelected;
    return locale === 'zh-CN' && !picked.startsWith('《') ? `《${picked}》` : picked;
  }, [activePiece, activePieceSummary, locale, t.app.noPieceSelected]);

  const soundbanks = audioStatus?.soundbanks ?? [];

  const activeInstrumentSummary = useMemo(() => {
    const activeBanks = soundbanks
      .map((sb) => ({ sb, gain: channelGains[sb.channel] ?? 0 }))
      .filter((entry) => entry.gain > 0.02)
      .sort((a, b) => b.gain - a.gain || a.sb.channel - b.sb.channel);

    const primary = activeBanks[0]?.sb ?? soundbanks[0] ?? null;
    const palette = getInstrumentPalette(primary?.category);
    const primaryLabel = primary
      ? primary.name || primary.instrument
      : t.feel.instruments.piano;
    const label =
      activeBanks.length > 1
        ? `${primaryLabel} +${activeBanks.length - 1}`
        : primaryLabel;

    return {
      label,
      color: palette.primaryCss,
      layered: activeBanks.length > 1,
    };
  }, [soundbanks, channelGains, t.feel.instruments.piano]);

  const failingSoundbanks = useMemo(
    () => soundbanks.filter((sb) => !sb.loaded || sb.error),
    [soundbanks],
  );
  const wsOffline = wsState !== 'connected' && wsState !== 'connecting';
  const bluetoothWarn = audioStatus?.outputIsBluetoothSuspect ?? false;
  const noSoundbanks = audioStatus !== null && soundbanks.length === 0;

  const diagnosticCount =
    (wsOffline ? 1 : 0) +
    (bluetoothWarn ? 1 : 0) +
    (noSoundbanks ? 1 : 0) +
    failingSoundbanks.length +
    transientErrors.length;

  const hasCriticalError =
    wsOffline || failingSoundbanks.length > 0 || noSoundbanks || transientErrors.length > 0;

  const isActivelyPlaying = Boolean(
    telemetry?.zeroGateOpen ||
      telemetry?.isReplaying ||
      isShowcasePlaying ||
      (telemetry?.activeMidiNotes.length ?? 0) > 0,
  );
  const anyPopoverOpen = piecePickerOpen || soundbankOpen || errorPopoverOpen;
  const shouldDim = isActivelyPlaying && !anyPopoverOpen;

  const effectivePressure = Math.max(
    0,
    Math.min(1, Math.max(liveAnalogPressure, hardwareStatus?.activePressure ?? 0)),
  );

  const openSoundbankPopover = () => {
    if (hoverCloseTimerRef.current !== null) {
      window.clearTimeout(hoverCloseTimerRef.current);
      hoverCloseTimerRef.current = null;
    }
    setSoundbankOpen(true);
  };

  const scheduleCloseSoundbankPopover = () => {
    if (soundbankPinned) return;
    if (hoverCloseTimerRef.current !== null) {
      window.clearTimeout(hoverCloseTimerRef.current);
    }
    hoverCloseTimerRef.current = window.setTimeout(() => {
      hoverCloseTimerRef.current = null;
      setSoundbankOpen(false);
    }, 180);
  };

  return (
    <div ref={hudRef} className="concert-hud" aria-label="Concert Stage HUD">
      {/* Top-Left: Piece Capsule + Hum -> Play + Showcase Toggle */}
      <div className={`concert-hud__top-left concert-capsule ${shouldDim ? 'is-dimmed' : ''}`}>
        <div className="concert-popover-anchor">
          <button
            type="button"
            className={`concert-glass-pill concert-piece-btn ${piecePickerOpen ? 'is-open' : ''}`}
            onClick={() => {
              setPiecePickerOpen((prev) => !prev);
              setErrorPopoverOpen(false);
              setSoundbankOpen(false);
              setSoundbankPinned(false);
            }}
            title={t.concert.selectPieceTitle}
          >
            <Music2 size={14} className="text-accent" />
            <span className="concert-piece-btn__title">{displayPieceTitle}</span>
            <ChevronDown size={13} className="concert-piece-btn__caret" />
          </button>

          {piecePickerOpen && (
            <div className="concert-popover concert-popover--pieces" role="menu">
              <div className="concert-popover__head">
                <span>{t.concert.selectPieceTitle}</span>
                <span className="concert-popover__count">{pieces.length}</span>
              </div>
              <div className="concert-popover__list">
                {pieces.length === 0 ? (
                  <div className="concert-popover__empty">{t.app.noPieceSelected}</div>
                ) : (
                  pieces.map((p) => {
                    const pTitle = locale === 'en-US' && p.titleEn ? p.titleEn : p.title;
                    const pComposer = locale === 'en-US' && p.composerEn ? p.composerEn : p.composer;
                    const isSelected = p.id === currentPieceId;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        className={`concert-piece-item ${isSelected ? 'is-active' : ''}`}
                        onClick={() => {
                          onSelectPiece(p.id);
                          setPiecePickerOpen(false);
                        }}
                      >
                        <div className="concert-piece-item__main">
                          <span className="concert-piece-item__title">{pTitle}</span>
                          <span className="concert-piece-item__meta">
                            {pComposer ? `${pComposer} · ` : ''}
                            {Math.round(p.baseBpm)} BPM · {p.measureCount}
                            {t.repertoire.measuresUnit}
                          </span>
                        </div>
                        {isSelected && <Check size={14} className="text-accent" />}
                      </button>
                    );
                  })
                )}
              </div>
            </div>
          )}
        </div>

        <button
          type="button"
          className="concert-hum-btn"
          onClick={onOpenQuickHum}
          title={t.concert.humTooltip}
        >
          <Mic size={14} />
          <Sparkles size={12} />
          <span>{t.concert.humBtn}</span>
        </button>

        <button
          type="button"
          className={`concert-icon-pill ${isShowcasePlaying ? 'is-playing' : ''}`}
          onClick={onToggleShowcase}
          title={isShowcasePlaying ? t.concert.showcasePause : t.concert.showcasePlay}
          aria-label={isShowcasePlaying ? t.concert.showcasePause : t.concert.showcasePlay}
        >
          {isShowcasePlaying ? <Pause size={14} /> : <Play size={14} />}
        </button>
      </div>

      {/* Top-Right: Truthful Error Toast (if any) + Workbench Lid Button + ZH/EN Toggle */}
      <div className={`concert-hud__top-right concert-capsule ${shouldDim ? 'is-dimmed' : ''}`}>
        {diagnosticCount > 0 && (
          <div className="concert-popover-anchor">
            <button
              type="button"
              className={`concert-error-pill ${hasCriticalError ? 'is-critical' : 'is-warn'}`}
              onClick={() => {
                setErrorPopoverOpen((prev) => !prev);
                setPiecePickerOpen(false);
                setSoundbankOpen(false);
                setSoundbankPinned(false);
              }}
              title={t.concert.alertsTitle}
            >
              <span className="concert-error-pill__dot" />
              <AlertTriangle size={13} />
              <span>{diagnosticCount}</span>
            </button>

            {errorPopoverOpen && (
              <div className="concert-popover concert-popover--errors" role="alert">
                <div className="concert-popover__head">
                  <span>{t.concert.alertsTitle}</span>
                  <button
                    type="button"
                    className="btn btn--xs btn--accent"
                    onClick={() => {
                      setErrorPopoverOpen(false);
                      onOpenSettingsUnderLid();
                    }}
                  >
                    <Settings size={11} />
                    <span>{t.common.openSettings}</span>
                  </button>
                </div>
                <div className="concert-error-list">
                  {wsOffline && (
                    <div className="concert-error-row is-critical">
                      <strong>{t.banners.backendOfflineTitle}</strong>
                      <span>{t.errors.BACKEND_UNREACHABLE.defaultHint}</span>
                    </div>
                  )}
                  {bluetoothWarn && (
                    <div className="concert-error-row is-warn">
                      <strong>{t.banners.bluetoothWarnTitle}</strong>
                      <span>{audioStatus?.outputDeviceName}</span>
                    </div>
                  )}
                  {noSoundbanks && (
                    <div className="concert-error-row is-warn">
                      <strong>{t.banners.noSoundbankTitle}</strong>
                      <span>{t.banners.noSoundbankHint}</span>
                    </div>
                  )}
                  {failingSoundbanks.map((sb) => (
                    <div
                      key={`${sb.channel}-${sb.instrument}`}
                      className="concert-error-row is-critical"
                    >
                      <strong>
                        [{sb.error?.code ?? 'SOUNDBANK_ERROR'}] {sb.name || sb.instrument} (Ch{' '}
                        {sb.channel})
                      </strong>
                      <span>{sb.error?.message ?? sb.path}</span>
                    </div>
                  ))}
                  {transientErrors.map((err, idx) => (
                    <div key={`${err.code}-${idx}`} className="concert-error-row is-critical">
                      <div className="concert-error-row__head">
                        <strong>{err.code}</strong>
                        <button
                          type="button"
                          className="concert-mini-x"
                          onClick={() => onDismissTransientError(idx)}
                          aria-label={t.common.dismiss}
                        >
                          <X size={12} />
                        </button>
                      </div>
                      <span>{err.message}</span>
                      {err.detail && <span className="concert-error-row__detail">{err.detail}</span>}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        <button
          type="button"
          className="concert-glass-pill concert-workbench-btn"
          onClick={onOpenWorkbench}
          title={t.concert.workbenchTooltip}
        >
          <PanelTopOpen size={14} />
          <span>{t.concert.workbenchBtn}</span>
          <kbd className="concert-kbd">Tab</kbd>
        </button>

        <button
          type="button"
          className="concert-glass-pill concert-lang-btn"
          onClick={() => setLocale(locale === 'zh-CN' ? 'en-US' : 'zh-CN')}
          title="ZH / EN"
        >
          <Languages size={13} />
          <span>{locale === 'zh-CN' ? 'ZH' : 'EN'}</span>
        </button>
      </div>

      {/* Bottom-Right: Active Instrument Capsule + Live Force Meter + 13-Soundbank Floating Glass Popover */}
      <div
        className={`concert-hud__bottom-right concert-capsule concert-popover-anchor ${
          shouldDim ? 'is-dimmed' : ''
        }`}
        onMouseEnter={openSoundbankPopover}
        onMouseLeave={scheduleCloseSoundbankPopover}
      >
        {soundbankOpen && (
          <div className="concert-popover concert-popover--soundbanks" role="menu">
            <div className="concert-popover__head">
              <span>{t.concert.soundbanksTitle}</span>
              <span className="concert-popover__hint">{t.concert.soundbanksHint}</span>
            </div>
            <div className="concert-soundbank-list">
              {soundbanks.length === 0 ? (
                <div className="concert-popover__empty">{t.topbar.noInstrumentsLoaded}</div>
              ) : (
                soundbanks.map((sb) => {
                  const gain = channelGains[sb.channel] ?? 0;
                  const isActive = gain > 0.02;
                  const palette = getInstrumentPalette(sb.category);
                  const displayName = sb.name || sb.instrument;
                  return (
                    <div
                      key={`${sb.channel}-${sb.instrument}`}
                      className={`concert-sb-row ${isActive ? 'is-active' : ''} ${
                        !sb.loaded ? 'is-error' : ''
                      }`}
                      style={
                        isActive
                          ? ({ '--inst-color': palette.primaryCss } as React.CSSProperties)
                          : undefined
                      }
                    >
                      <button
                        type="button"
                        className="concert-sb-row__main"
                        onClick={(e) => {
                          if (e.shiftKey || e.ctrlKey || e.metaKey) {
                            onToggleLayerChannel(sb.channel);
                          } else {
                            onSoloChannel(sb.channel);
                          }
                        }}
                      >
                        <span
                          className="concert-sb-dot"
                          style={{ backgroundColor: palette.primaryCss }}
                        />
                        <span className="concert-sb-name">{displayName}</span>
                        <span className="concert-sb-cat">
                          {t.categories[sb.category ?? 'keyboard']}
                        </span>
                      </button>
                      <button
                        type="button"
                        className={`concert-sb-layer ${isActive ? 'is-active' : ''}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          onToggleLayerChannel(sb.channel);
                        }}
                        title="+"
                        aria-label={`Layer ${displayName}`}
                      >
                        {isActive ? <Check size={12} /> : <Plus size={12} />}
                      </button>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        )}

        <button
          type="button"
          className={`concert-inst-capsule ${soundbankOpen ? 'is-open' : ''}`}
          onClick={() => {
            if (soundbankPinned) {
              setSoundbankPinned(false);
              setSoundbankOpen(false);
            } else {
              setSoundbankPinned(true);
              setSoundbankOpen(true);
              setPiecePickerOpen(false);
              setErrorPopoverOpen(false);
            }
          }}
          title={t.concert.soundbanksHint}
        >
          <div className="concert-inst-capsule__row">
            <span
              className="concert-inst-dot"
              style={{
                backgroundColor: activeInstrumentSummary.color,
                boxShadow: `0 0 8px ${activeInstrumentSummary.color}`,
              }}
            />
            <span className="concert-inst-name">{activeInstrumentSummary.label}</span>
            {activeInstrumentSummary.layered && (
              <span className="concert-inst-tag">{t.concert.layeredBadge}</span>
            )}
          </div>
          <div
            className="concert-force-track"
            title={`${t.concert.forceMeterLabel}: ${Math.round(effectivePressure * 100)}%`}
          >
            <div
              className="concert-force-track__fill"
              style={{
                width: `${Math.round(effectivePressure * 100)}%`,
                opacity: effectivePressure > 0.01 ? 1 : 0.16,
              }}
            />
          </div>
        </button>
      </div>
    </div>
  );
};
