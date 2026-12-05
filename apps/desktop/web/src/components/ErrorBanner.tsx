import React from 'react';
import { AlertTriangle, Settings, X } from 'lucide-react';
import { useI18n } from '../i18n';
import type { ApiErrorPayload, AudioEngineStatus } from '../types/protocol';
import type { WsConnectionState } from '../api/client';

interface ErrorBannerProps {
  error: ApiErrorPayload;
  onDismiss?: () => void;
  onOpenSettings?: () => void;
}

export const ApiErrorAlert: React.FC<ErrorBannerProps> = ({
  error,
  onDismiss,
  onOpenSettings,
}) => {
  const { t } = useI18n();
  const known = t.errors[error.code];
  const title = known?.title ?? error.code;
  const hint = error.actionHint ?? known?.defaultHint;

  return (
    <div className="error-alert" role="alert">
      <AlertTriangle size={16} className="error-alert__icon" />
      <div className="error-alert__body">
        <div className="error-alert__head">
          <span className="error-alert__code">{error.code}</span>
          <strong className="error-alert__title">{title}</strong>
        </div>
        <div className="error-alert__msg">{error.message}</div>
        {error.detail && <div className="error-alert__detail">{error.detail}</div>}
        {hint && <div className="error-alert__hint">{hint}</div>}
      </div>
      <div className="error-alert__actions">
        {onOpenSettings && (
          <button type="button" className="btn btn--xs btn--ghost" onClick={onOpenSettings}>
            <Settings size={13} />
            <span>{t.common.openSettings}</span>
          </button>
        )}
        {onDismiss && (
          <button
            type="button"
            className="btn btn--xs btn--icon"
            title={t.common.dismiss}
            onClick={onDismiss}
          >
            <X size={14} />
          </button>
        )}
      </div>
    </div>
  );
};

interface GlobalBannerStackProps {
  wsState: WsConnectionState;
  audioStatus: AudioEngineStatus | null;
  transientErrors: ApiErrorPayload[];
  onDismissError: (index: number) => void;
  onOpenSettings: () => void;
}

export const ErrorBannerStack: React.FC<GlobalBannerStackProps> = ({
  wsState,
  audioStatus,
  transientErrors,
  onDismissError,
  onOpenSettings,
}) => {
  const { t } = useI18n();

  const failingSoundbanks = (audioStatus?.soundbanks ?? []).filter((sb) => !sb.loaded || sb.error);
  const noSoundbanks = audioStatus !== null && audioStatus.soundbanks.length === 0;
  const bluetoothWarn = audioStatus?.outputIsBluetoothSuspect ?? false;

  if (
    wsState === 'connected' &&
    failingSoundbanks.length === 0 &&
    !noSoundbanks &&
    !bluetoothWarn &&
    transientErrors.length === 0
  ) {
    return null;
  }

  return (
    <div className="banner-stack">
      {wsState !== 'connected' && wsState !== 'connecting' && (
        <div className="banner banner--error">
          <AlertTriangle size={15} />
          <div className="banner__text">
            <strong>{t.banners.backendOfflineTitle}</strong>
            <span>{t.errors.BACKEND_UNREACHABLE.defaultHint}</span>
          </div>
          <button type="button" className="btn btn--xs" onClick={onOpenSettings}>
            {t.common.openSettings}
          </button>
        </div>
      )}

      {bluetoothWarn && (
        <div className="banner banner--warn">
          <AlertTriangle size={15} />
          <div className="banner__text">
            <strong>{t.banners.bluetoothWarnTitle}</strong>
            <span>
              {audioStatus?.outputDeviceName} — {t.banners.bluetoothWarnHint}
            </span>
          </div>
          <button type="button" className="btn btn--xs" onClick={onOpenSettings}>
            {t.common.openSettings}
          </button>
        </div>
      )}

      {noSoundbanks && (
        <div className="banner banner--warn">
          <AlertTriangle size={15} />
          <div className="banner__text">
            <strong>{t.banners.noSoundbankTitle}</strong>
            <span>{t.banners.noSoundbankHint}</span>
          </div>
          <button type="button" className="btn btn--xs" onClick={onOpenSettings}>
            {t.common.openSettings}
          </button>
        </div>
      )}

      {failingSoundbanks.map((sb) => (
        <div key={`${sb.channel}-${sb.instrument}`} className="banner banner--error">
          <AlertTriangle size={15} />
          <div className="banner__text">
            <strong>
              [{sb.error?.code ?? 'SOUNDBANK_MISSING'}] {t.banners.soundbankErrorTitle} (Ch{' '}
              {sb.channel} · {sb.instrument})
            </strong>
            <span>
              {sb.error?.message ?? sb.path}
              {sb.error?.actionHint ? ` — ${sb.error.actionHint}` : ''}
            </span>
          </div>
          <button type="button" className="btn btn--xs" onClick={onOpenSettings}>
            {t.common.openSettings}
          </button>
        </div>
      ))}

      {transientErrors.map((err, idx) => (
        <ApiErrorAlert
          key={`${err.code}-${idx}`}
          error={err}
          onDismiss={() => onDismissError(idx)}
          onOpenSettings={onOpenSettings}
        />
      ))}
    </div>
  );
};
