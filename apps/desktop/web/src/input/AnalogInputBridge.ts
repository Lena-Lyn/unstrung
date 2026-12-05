import type { AnalogForceSample, RawGamepadState } from '../types/protocol';

interface WebKitForceMouseEvent extends MouseEvent {
  readonly webkitForce?: number;
}

export interface AnalogInputBridgeOptions {
  stageElement: HTMLElement;
  onAnalogForce: (sample: AnalogForceSample) => void;
  onStagePressure: (pressure: number, bend: number) => void;
  onGamepadState?: (gamepad: RawGamepadState) => void;
  onForceTouchCapability?: (supported: boolean, active: boolean) => void;
}

const MIN_SEND_INTERVAL_MS = 16.5; // <= 60 Hz outbound WS throttle
const SLIDE_RANGE_PX = 72;

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function applyDeadzone(v: number, deadzone: number): number {
  if (Math.abs(v) <= deadzone) return 0;
  const sign = v < 0 ? -1 : 1;
  return clamp((Math.abs(v) - deadzone) / (1 - deadzone), 0, 1) * sign;
}

export function detectForceTouchSupport(): boolean {
  if (typeof window === 'undefined' || typeof document === 'undefined') return false;
  const probe = document.createElement('div');
  if ('onwebkitmouseforcewillbegin' in probe) return true;
  const MouseEvt = window.MouseEvent as unknown as Record<string, unknown> | undefined;
  return Boolean(MouseEvt && 'WEBKIT_FORCE_AT_MOUSE_DOWN' in MouseEvt);
}

/**
 * Bridges macOS Force Touch trackpad events, continuous PointerEvent pressure/slide,
 * and on-demand 60Hz Browser Gamepad analog triggers/sticks to the 3D stage (60fps)
 * and the Rust continuous analog bus (throttled <= 60Hz).
 */
export class AnalogInputBridge {
  private readonly options: AnalogInputBridgeOptions;
  private readonly stageEl: HTMLElement;
  private readonly forceTouchSupported: boolean;

  private forceTouchPressed = false;
  private pointerPressureActive = false;
  private activePointerId: number | null = null;
  private anchorX = 0;
  private anchorY = 0;

  private gamepadRafId = 0;
  private gamepadPolling = false;
  private lastGamepadPollAt = 0;
  private lastGamepadSig = '';
  private gamepadAnalogActive = false;

  private lastWsSentAt = 0;
  private lastSentWasZero = true;
  private disposed = false;

  constructor(options: AnalogInputBridgeOptions) {
    this.options = options;
    this.stageEl = options.stageElement;
    this.forceTouchSupported = detectForceTouchSupport();
    this.options.onForceTouchCapability?.(this.forceTouchSupported, false);

    this.bindEvents();
    this.syncGamepadLoop();
  }

  public isForceTouchSupported(): boolean {
    return this.forceTouchSupported;
  }

  private emitSample(sample: AnalogForceSample, forceFlush = false): void {
    if (this.disposed) return;

    // Zero-latency 60fps local 3D visual feedback
    this.options.onStagePressure(sample.pressure, sample.x);

    const isZero =
      sample.pressure <= 0.005 &&
      Math.abs(sample.x) <= 0.005 &&
      Math.abs(sample.y) <= 0.005 &&
      (sample.pedal ?? 0) <= 0.005;

    if (isZero && this.lastSentWasZero) {
      return;
    }

    const now = performance.now();
    if (!forceFlush && !isZero && now - this.lastWsSentAt < MIN_SEND_INTERVAL_MS) {
      return;
    }

    this.lastWsSentAt = now;
    this.lastSentWasZero = isZero;
    this.options.onAnalogForce(sample);
  }

  private computePointerAxes(e: PointerEvent | MouseEvent): { x: number; y: number } {
    if (this.anchorX === 0 && this.anchorY === 0) {
      return { x: 0, y: 0 };
    }
    return {
      x: clamp((e.clientX - this.anchorX) / SLIDE_RANGE_PX, -1, 1),
      y: clamp((this.anchorY - e.clientY) / SLIDE_RANGE_PX, -1, 1),
    };
  }

  private computeContactArea(e: PointerEvent, pressure: number): number {
    if (e.width > 1 || e.height > 1) {
      return clamp((e.width * e.height) / 900, 0.05, 1);
    }
    return clamp(pressure * 0.72, 0, 1);
  }

  private onWebkitForceWillBegin = (e: Event): void => {
    // Prevent macOS Lookup / Quick Look popup on deep Force Touch click.
    e.preventDefault();
  };

  private onWebkitForceDown = (e: Event): void => {
    const me = e as WebKitForceMouseEvent;
    this.forceTouchPressed = true;
    this.anchorX = me.clientX;
    this.anchorY = me.clientY;
    this.options.onForceTouchCapability?.(true, true);

    const rawForce = typeof me.webkitForce === 'number' ? me.webkitForce : 2.0;
    const pressure = clamp(rawForce / 3.0, 0, 1);
    this.emitSample(
      {
        source: 'force_touch_trackpad',
        pressure,
        x: 0,
        y: 0,
        contactArea: clamp(pressure * 0.85, 0, 1),
        wheelDelta: 0,
        timestampMs: performance.now(),
      },
      true,
    );
  };

  private onWebkitForceChanged = (e: Event): void => {
    const me = e as WebKitForceMouseEvent;
    const rawForce = typeof me.webkitForce === 'number' ? me.webkitForce : 0;
    const active = rawForce > 0.04;
    if (!active && !this.forceTouchPressed) return;

    this.forceTouchPressed = active;
    if (active) {
      this.options.onForceTouchCapability?.(true, true);
    }
    if (this.anchorX === 0 && this.anchorY === 0) {
      this.anchorX = me.clientX;
      this.anchorY = me.clientY;
    }

    const pressure = active ? clamp(rawForce / 3.0, 0, 1) : 0;
    const axes = active ? this.computePointerAxes(me) : { x: 0, y: 0 };
    this.emitSample(
      {
        source: 'force_touch_trackpad',
        pressure,
        x: axes.x,
        y: axes.y,
        contactArea: active ? clamp(pressure * 0.85, 0, 1) : 0,
        wheelDelta: 0,
        timestampMs: performance.now(),
      },
      !active,
    );
  };

  private onWebkitForceUp = (): void => {
    if (!this.forceTouchPressed) return;
    this.forceTouchPressed = false;
    this.emitSample(
      {
        source: 'force_touch_trackpad',
        pressure: 0,
        x: 0,
        y: 0,
        contactArea: 0,
        wheelDelta: 0,
        timestampMs: performance.now(),
      },
      true,
    );
  };

  private onPointerDown = (e: PointerEvent): void => {
    this.anchorX = e.clientX;
    this.anchorY = e.clientY;
    this.activePointerId = e.pointerId;

    const hasContinuousPressure =
      (e.pressure > 0 && Math.abs(e.pressure - 0.5) > 0.001) || e.pointerType === 'pen';
    if (!hasContinuousPressure) return;

    this.pointerPressureActive = true;
    this.options.onForceTouchCapability?.(this.forceTouchSupported || true, true);
    const pressure = clamp(e.pressure, 0, 1);
    this.emitSample(
      {
        source: 'force_touch_trackpad',
        pressure,
        x: 0,
        y: 0,
        contactArea: this.computeContactArea(e, pressure),
        wheelDelta: 0,
        timestampMs: performance.now(),
      },
      true,
    );
  };

  private onPointerMove = (e: PointerEvent): void => {
    if (this.forceTouchPressed) {
      const axes = this.computePointerAxes(e);
      const rawPressure =
        e.pressure > 0 && Math.abs(e.pressure - 0.5) > 0.001 ? clamp(e.pressure, 0, 1) : 0.65;
      this.emitSample({
        source: 'force_touch_trackpad',
        pressure: rawPressure,
        x: axes.x,
        y: axes.y,
        contactArea: this.computeContactArea(e, rawPressure),
        wheelDelta: 0,
        timestampMs: performance.now(),
      });
      return;
    }

    if (this.activePointerId !== e.pointerId) return;
    const isRealPressure =
      this.pointerPressureActive ||
      (e.pressure > 0 && Math.abs(e.pressure - 0.5) > 0.001) ||
      e.pointerType === 'pen';
    if (!isRealPressure) return;

    this.pointerPressureActive = true;
    this.options.onForceTouchCapability?.(this.forceTouchSupported || true, true);
    const pressure = clamp(e.pressure, 0, 1);
    const axes = this.computePointerAxes(e);
    this.emitSample({
      source: 'force_touch_trackpad',
      pressure,
      x: axes.x,
      y: axes.y,
      contactArea: this.computeContactArea(e, pressure),
      wheelDelta: 0,
      timestampMs: performance.now(),
    });
  };

  private onPointerUpOrCancel = (e: PointerEvent): void => {
    if (this.activePointerId !== e.pointerId && !this.forceTouchPressed) return;
    this.activePointerId = null;
    this.anchorX = 0;
    this.anchorY = 0;

    if (this.pointerPressureActive || this.forceTouchPressed) {
      this.pointerPressureActive = false;
      this.forceTouchPressed = false;
      this.emitSample(
        {
          source: 'force_touch_trackpad',
          pressure: 0,
          x: 0,
          y: 0,
          contactArea: 0,
          wheelDelta: 0,
          timestampMs: performance.now(),
        },
        true,
      );
    }
  };

  private hasConnectedGamepad(): boolean {
    if (typeof navigator === 'undefined' || typeof navigator.getGamepads !== 'function') {
      return false;
    }
    const pads = navigator.getGamepads();
    for (let i = 0; i < pads.length; i++) {
      if (pads[i]?.connected) return true;
    }
    return false;
  }

  private onGamepadConnected = (): void => {
    this.syncGamepadLoop();
  };

  private onGamepadDisconnected = (): void => {
    if (!this.hasConnectedGamepad()) {
      this.stopGamepadLoop();
      if (this.gamepadAnalogActive) {
        this.gamepadAnalogActive = false;
        this.emitSample(
          {
            source: 'gamepad_analog',
            pressure: 0,
            x: 0,
            y: 0,
            contactArea: 0,
            pedal: 0,
            wheelDelta: 0,
            timestampMs: performance.now(),
          },
          true,
        );
      }
    }
  };

  private syncGamepadLoop(): void {
    if (this.disposed) return;
    if (this.hasConnectedGamepad()) {
      if (!this.gamepadPolling) {
        this.gamepadPolling = true;
        this.gamepadRafId = window.requestAnimationFrame(this.tickGamepad);
      }
    } else {
      this.stopGamepadLoop();
    }
  }

  private stopGamepadLoop(): void {
    this.gamepadPolling = false;
    if (this.gamepadRafId !== 0) {
      window.cancelAnimationFrame(this.gamepadRafId);
      this.gamepadRafId = 0;
    }
  }

  private tickGamepad = (now: number): void => {
    if (this.disposed || !this.gamepadPolling) return;

    if (typeof navigator.getGamepads !== 'function') {
      this.stopGamepadLoop();
      return;
    }

    const pads = navigator.getGamepads();
    const gp = Array.from(pads).find((p): p is Gamepad => Boolean(p && p.connected));
    if (!gp) {
      this.stopGamepadLoop();
      return;
    }

    this.gamepadRafId = window.requestAnimationFrame(this.tickGamepad);

    if (now - this.lastGamepadPollAt < MIN_SEND_INTERVAL_MS) {
      return;
    }
    this.lastGamepadPollAt = now;

    const lt = clamp(gp.buttons[6]?.value ?? 0, 0, 1);
    const rt = clamp(gp.buttons[7]?.value ?? 0, 0, 1);
    const lsx = gp.axes[0] ?? 0;
    const lsy = gp.axes[1] ?? 0;
    const rsx = gp.axes[2] ?? 0;
    const rsy = gp.axes[3] ?? 0;
    let buttonsMask = 0;
    for (let i = 0; i < Math.min(31, gp.buttons.length); i++) {
      if (gp.buttons[i]?.pressed) buttonsMask |= 1 << i;
    }

    const sig = `${lt.toFixed(2)}:${rt.toFixed(2)}:${lsx.toFixed(2)}:${lsy.toFixed(2)}:${rsx.toFixed(2)}:${rsy.toFixed(2)}:${buttonsMask}`;
    if (sig !== this.lastGamepadSig) {
      this.lastGamepadSig = sig;
      this.options.onGamepadState?.({ lt, rt, lsx, lsy, rsx, rsy, buttons: buttonsMask });
    }

    const xAxis = applyDeadzone(Math.abs(rsx) > Math.abs(lsx) ? rsx : lsx, 0.06);
    const yAxis = applyDeadzone(-lsy, 0.06);
    const stickMag = clamp(Math.hypot(applyDeadzone(rsx, 0.08), applyDeadzone(rsy, 0.08)), 0, 1);
    const pressure = clamp(Math.max(lt, stickMag * 0.85), 0, 1);
    const active =
      pressure > 0.015 || rt > 0.015 || Math.abs(xAxis) > 0.01 || Math.abs(yAxis) > 0.01;

    if (active) {
      this.gamepadAnalogActive = true;
      this.emitSample({
        source: 'gamepad_analog',
        pressure,
        x: xAxis,
        y: yAxis,
        contactArea: lt > 0.02 ? lt : stickMag * 0.6,
        pedal: rt,
        wheelDelta: 0,
        timestampMs: now,
      });
    } else if (this.gamepadAnalogActive) {
      this.gamepadAnalogActive = false;
      this.emitSample(
        {
          source: 'gamepad_analog',
          pressure: 0,
          x: 0,
          y: 0,
          contactArea: 0,
          pedal: 0,
          wheelDelta: 0,
          timestampMs: now,
        },
        true,
      );
    }
  };

  private bindEvents(): void {
    const el = this.stageEl;
    el.addEventListener('webkitmouseforcewillbegin', this.onWebkitForceWillBegin, {
      passive: false,
      capture: true,
    });
    el.addEventListener('webkitmouseforcedown', this.onWebkitForceDown, { capture: true });
    el.addEventListener('webkitmouseforcechanged', this.onWebkitForceChanged, { capture: true });
    el.addEventListener('webkitmouseforceup', this.onWebkitForceUp, { capture: true });
    el.addEventListener('pointerdown', this.onPointerDown, { capture: true });
    window.addEventListener('pointermove', this.onPointerMove, { capture: true });
    window.addEventListener('pointerup', this.onPointerUpOrCancel, { capture: true });
    window.addEventListener('pointercancel', this.onPointerUpOrCancel, { capture: true });
    window.addEventListener('gamepadconnected', this.onGamepadConnected);
    window.addEventListener('gamepaddisconnected', this.onGamepadDisconnected);
  }

  public dispose(): void {
    this.disposed = true;
    this.stopGamepadLoop();

    const el = this.stageEl;
    el.removeEventListener('webkitmouseforcewillbegin', this.onWebkitForceWillBegin, {
      capture: true,
    });
    el.removeEventListener('webkitmouseforcedown', this.onWebkitForceDown, { capture: true });
    el.removeEventListener('webkitmouseforcechanged', this.onWebkitForceChanged, { capture: true });
    el.removeEventListener('webkitmouseforceup', this.onWebkitForceUp, { capture: true });
    el.removeEventListener('pointerdown', this.onPointerDown, { capture: true });
    window.removeEventListener('pointermove', this.onPointerMove, { capture: true });
    window.removeEventListener('pointerup', this.onPointerUpOrCancel, { capture: true });
    window.removeEventListener('pointercancel', this.onPointerUpOrCancel, { capture: true });
    window.removeEventListener('gamepadconnected', this.onGamepadConnected);
    window.removeEventListener('gamepaddisconnected', this.onGamepadDisconnected);
  }
}
