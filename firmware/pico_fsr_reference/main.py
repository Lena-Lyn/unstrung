"""UNSTRUNG v4 Reference Firmware: 250 Hz Pico W / ESP32-S3 FSR + AS5600 + SoftPot Bridge.

Scans:
  - 30 Tonnetz hex FSR channels + 20 right-hand melodic pad FSR channels via CD74HC4067 muxes
  - AS5600 12-bit contactless magnetic rotary encoder over I2C (addr 0x36) for Phase Wheel
  - SoftPot position wiper + backing FSR strip for continuous pitch-bend & expression ribbon

Packs exact 122-byte little-endian `MRHW` v1 UDP frames with CRC-16/CCITT-FALSE
matching `crates/unstrung-protocol/src/hardware.rs` and streams them at 250 Hz (4,000 us).
"""

from __future__ import annotations

import socket
import struct
import time

MRHW_MAGIC = b"MRHW"
MRHW_VERSION = 1
MRHW_PACKET_LEN = 122
DEFAULT_FLAGS = 0x0F  # hex + pad + wheel + ribbon valid

HEX_COUNT = 30
PAD_COUNT = 20
TOTAL_FSR_CHANNELS = HEX_COUNT + PAD_COUNT

AS5600_I2C_ADDR = 0x36
AS5600_RAW_ANGLE_REG = 0x0C
AS5600_COUNTS_PER_REV = 4096.0

SCAN_PERIOD_US = 4000  # 250 Hz
DEFAULT_TARGET_HOST = "127.0.0.1"
DEFAULT_TARGET_PORT = 17899

# Payload layout before CRC-16:
# <4s B B I I 30H 20H h H H  =>  4 + 1 + 1 + 4 + 4 + 60 + 40 + 2 + 2 + 2 = 120 bytes
_FRAME_BODY_STRUCT = struct.Struct("<4sBBII30H20HhHH")
_CRC_STRUCT = struct.Struct("<H")


def crc16_ccitt(data: bytes) -> int:
    """Computes CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over `data`."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def clamp_unit(val: float) -> float:
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


def pack_mrhw_v1(
    seq: int,
    timestamp_us: int,
    hex_forces: list[float] | tuple[float, ...],
    pad_forces: list[float] | tuple[float, ...],
    wheel_delta: float = 0.0,
    ribbon_pos: float = 0.5,
    ribbon_force: float = 0.0,
    flags: int = DEFAULT_FLAGS,
) -> bytes:
    """Packs an exact 122-byte `MRHW` v1 binary frame with trailing CRC-16/CCITT-FALSE."""
    if len(hex_forces) != HEX_COUNT:
        raise ValueError(f"expected {HEX_COUNT} hex_forces, got {len(hex_forces)}")
    if len(pad_forces) != PAD_COUNT:
        raise ValueError(f"expected {PAD_COUNT} pad_forces, got {len(pad_forces)}")

    hex_u16 = [int(round(clamp_unit(f) * 65535.0)) for f in hex_forces]
    pad_u16 = [int(round(clamp_unit(f) * 65535.0)) for f in pad_forces]

    wd = max(-1.0, min(1.0, float(wheel_delta)))
    wheel_i16 = int(round(wd * 32767.0))
    rpos_u16 = int(round(clamp_unit(ribbon_pos) * 65535.0))
    rforce_u16 = int(round(clamp_unit(ribbon_force) * 65535.0))

    body = _FRAME_BODY_STRUCT.pack(
        MRHW_MAGIC,
        MRHW_VERSION,
        flags & 0xFF,
        seq & 0xFFFFFFFF,
        timestamp_us & 0xFFFFFFFF,
        *hex_u16,
        *pad_u16,
        wheel_i16,
        rpos_u16,
        rforce_u16,
    )
    crc = crc16_ccitt(body)
    return body + _CRC_STRUCT.pack(crc)


class MuxFsrScanner:
    """Scans 4x CD74HC4067 16-ch analog muxes + SoftPot ribbon + AS5600 encoder."""

    def __init__(self, noise_floor: float = 0.015, ema_alpha: float = 0.65) -> None:
        self.noise_floor = noise_floor
        self.ema_alpha = ema_alpha
        self.baseline = [0.0] * (TOTAL_FSR_CHANNELS + 2)
        self.filtered = [0.0] * (TOTAL_FSR_CHANNELS + 2)
        self.last_angle_raw: int | None = None

        self._machine = None
        self._sel_pins = []
        self._en_pins = []
        self._adc_channels = []
        self._i2c = None
        self._init_hardware()

    def _init_hardware(self) -> None:
        try:
            import machine  # type: ignore[import-not-found]
        except ImportError:
            return

        self._machine = machine
        # Shared 4-bit CD74HC4067 address lines S0..S3
        self._sel_pins = [machine.Pin(pin_no, machine.Pin.OUT) for pin_no in (2, 3, 4, 5)]
        # Active-low /EN lines for Mux 2 and Mux 3 sharing ADC2
        self._en_pins = [
            machine.Pin(6, machine.Pin.OUT, value=0),  # Mux 2 enabled initially
            machine.Pin(7, machine.Pin.OUT, value=1),  # Mux 3 disabled initially
        ]
        self._adc_channels = [
            machine.ADC(26),  # Mux 0 (hex 0..15)
            machine.ADC(27),  # Mux 1 (hex 16..29 + pad 0..1)
            machine.ADC(28),  # Mux 2 / Mux 3 (pad 2..19 + ribbon)
        ]
        self._i2c = machine.I2C(
            0,
            sda=machine.Pin(0),
            scl=machine.Pin(1),
            freq=400_000,
        )

    def _select_mux_channel(self, ch: int) -> None:
        for bit, pin in enumerate(self._sel_pins):
            pin.value((ch >> bit) & 1)

    def _read_adc_norm(self, adc_idx: int) -> float:
        if not self._adc_channels:
            return 0.0
        raw_u16 = self._adc_channels[adc_idx].read_u16()
        return clamp_unit(raw_u16 / 65535.0)

    def _read_as5600_delta(self) -> float:
        if self._i2c is None:
            return 0.0
        try:
            data = self._i2c.readfrom_mem(AS5600_I2C_ADDR, AS5600_RAW_ANGLE_REG, 2)
            raw = ((data[0] & 0x0F) << 8) | data[1]
        except OSError:
            return 0.0

        if self.last_angle_raw is None:
            self.last_angle_raw = raw
            return 0.0

        delta_counts = raw - self.last_angle_raw
        if delta_counts > 2048:
            delta_counts -= 4096
        elif delta_counts < -2048:
            delta_counts += 4096
        self.last_angle_raw = raw
        return delta_counts / AS5600_COUNTS_PER_REV

    def calibrate_baseline(self, samples: int = 32) -> None:
        if not self._adc_channels:
            return
        accum = [0.0] * (TOTAL_FSR_CHANNELS + 2)
        for _ in range(samples):
            vals, _ = self._sample_raw_bank()
            for idx, v in enumerate(vals):
                accum[idx] += v
        inv = 1.0 / max(1, samples)
        for idx in range(TOTAL_FSR_CHANNELS + 1):
            # Leave SoftPot ribbon_pos (index 50) un-zeroed (centered at 0.5).
            if idx != TOTAL_FSR_CHANNELS:
                self.baseline[idx] = accum[idx] * inv

    def _sample_raw_bank(self) -> tuple[list[float], float]:
        vals = [0.0] * (TOTAL_FSR_CHANNELS + 2)
        if not self._adc_channels:
            return vals, 0.5

        for ch in range(16):
            self._select_mux_channel(ch)
            # Mux 0 -> hex 0..15
            vals[ch] = self._read_adc_norm(0)
            # Mux 1 -> hex 16..29 + pad 0..1
            vals[16 + ch] = self._read_adc_norm(1)
            # Mux 2 -> pad 2..17
            self._en_pins[0].value(0)
            self._en_pins[1].value(1)
            vals[32 + ch] = self._read_adc_norm(2)

        # Mux 3 (channels 0..3 -> pad 18, pad 19, ribbon_pos, ribbon_force)
        self._en_pins[0].value(1)
        self._en_pins[1].value(0)
        for sub_ch in range(4):
            self._select_mux_channel(sub_ch)
            vals[48 + sub_ch] = self._read_adc_norm(2)
        self._en_pins[0].value(0)
        self._en_pins[1].value(1)

        ribbon_pos = vals[50]
        return vals, ribbon_pos

    def scan_frame(self) -> tuple[list[float], list[float], float, float, float]:
        raw_vals, ribbon_pos = self._sample_raw_bank()
        for idx in range(TOTAL_FSR_CHANNELS + 2):
            if idx == 50:
                # Ribbon position is smoothed directly without noise-floor subtraction.
                self.filtered[idx] = self.filtered[idx] * (1.0 - self.ema_alpha) + raw_vals[idx] * self.ema_alpha
                continue
            adj = max(0.0, raw_vals[idx] - self.baseline[idx])
            if adj < self.noise_floor:
                adj = 0.0
            else:
                adj = clamp_unit((adj - self.noise_floor) / (1.0 - self.noise_floor))
            self.filtered[idx] = self.filtered[idx] * (1.0 - self.ema_alpha) + adj * self.ema_alpha

        hex_forces = self.filtered[:HEX_COUNT]
        pad_forces = self.filtered[HEX_COUNT:TOTAL_FSR_CHANNELS]
        ribbon_force = self.filtered[51]
        wheel_delta = self._read_as5600_delta()
        return hex_forces, pad_forces, wheel_delta, ribbon_pos, ribbon_force


def _monotonic_us() -> int:
    if hasattr(time, "ticks_us"):
        return int(time.ticks_us())  # type: ignore[attr-defined]
    return time.monotonic_ns() // 1000


def _sleep_us(us: int) -> None:
    if us <= 0:
        return
    if hasattr(time, "sleep_us"):
        time.sleep_us(us)  # type: ignore[attr-defined]
    else:
        time.sleep(us / 1_000_000.0)


def run_bridge(
    host: str = DEFAULT_TARGET_HOST,
    port: int = DEFAULT_TARGET_PORT,
    max_frames: int | None = None,
) -> None:
    """Runs the deterministic 250 Hz sensor scan -> `MRHW` v1 UDP streaming loop."""
    scanner = MuxFsrScanner()
    scanner.calibrate_baseline()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    target = (host, port)
    seq = 0
    next_tick_us = _monotonic_us()

    try:
        while max_frames is None or seq < max_frames:
            now_us = _monotonic_us()
            hex_f, pad_f, wheel_d, r_pos, r_force = scanner.scan_frame()
            packet = pack_mrhw_v1(
                seq=seq,
                timestamp_us=now_us,
                hex_forces=hex_f,
                pad_forces=pad_f,
                wheel_delta=wheel_d,
                ribbon_pos=r_pos,
                ribbon_force=r_force,
            )
            sock.sendto(packet, target)
            seq += 1

            next_tick_us += SCAN_PERIOD_US
            remaining_us = next_tick_us - _monotonic_us()
            if remaining_us > 0:
                _sleep_us(remaining_us)
            else:
                next_tick_us = _monotonic_us()
    finally:
        sock.close()


if __name__ == "__main__":
    run_bridge()
