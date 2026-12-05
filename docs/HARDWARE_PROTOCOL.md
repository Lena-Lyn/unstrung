# Unstrung (无弦) Hardware Protocol & Analog Input Bus Specification

Unstrung accepts continuous expressive hardware inputs over four native transports:

1. **250 Hz Binary UDP (`MRHW` v1, 122 bytes LE + CRC-16)** — dedicated low-latency wire format for Raspberry Pi Pico W / Pico 2 W / ESP32-S3 multi-sensor FSR + magnetic encoder hardware controllers.
2. **OSC over UDP (`rosc`)** — human-readable control messages on the same UDP socket (`[server].osc_bind_addr`, default `127.0.0.1:17899`).
3. **Native OS Device Drivers (`HardwareBus`)** — USB-MIDI / MPE (`midir`), 120 Hz dual-stick + L2/R2 analog gamepads (`gilrs`), and Hall-Effect magnetic keyboards such as Wooting 60HE/80HE (`hidapi`, VID `0x31E3` / `0x03EB`, usage page `0xFF54`).
4. **WebSocket `analog_force` (`AnalogForceSample`)** — browser/desktop Force Touch trackpad, pointer pressure, and WebHID continuous telemetry.

---

## 1. `MRHW` v1 Binary Frame Format (122 Bytes, Little-Endian)

Every UDP datagram starting with the 4-byte ASCII magic `MRHW` (`len >= 122`) on `[server].osc_bind_addr` (default `127.0.0.1:17899`) is decoded as an `AnalogHardwareFrame` (`crates/unstrung-protocol/src/hardware.rs`).

| Offset | Size | Field | Type | Range / Scaling | Description |
|---:|---:|---|---|---|---|
| `0` | `4` | `magic` | `[u8; 4]` | `b"MRHW"` (`0x4D 0x52 0x48 0x57`) | Frame header magic |
| `4` | `1` | `version` | `u8` | `1` | Protocol version (`MRHW_VERSION = 1`) |
| `5` | `1` | `flags` | `u8` | bitmask (`0x03` default) | Bit 0: hex array valid, Bit 1: pad array valid, Bit 2: wheel valid, Bit 3: ribbon valid |
| `6` | `4` | `seq` | `u32` LE | `0..2^32-1` | Monotonic frame sequence counter |
| `10` | `4` | `timestamp_us` | `u32` LE | microseconds | Hardware monotonic microsecond clock (used for `dForce/dt`) |
| `14` | `60` | `hex_forces[30]` | `[u16; 30]` LE | `0..65535` → `0.0..1.0` | 30 left-hand Tonnetz FSR force channels |
| `74` | `40` | `pad_forces[20]` | `[u16; 20]` LE | `0..65535` → `0.0..1.0` | 20 right-hand melodic pad FSR force channels |
| `114` | `2` | `wheel_delta` | `i16` LE | `-32767..32767` → `-1.0..1.0` | Phase Wheel angular delta (revolutions per frame) |
| `116` | `2` | `ribbon_pos` | `u16` LE | `0..65535` → `0.0..1.0` | SoftPot touch position (`0.5` = center / zero bend) |
| `118` | `2` | `ribbon_force` | `u16` LE | `0..65535` → `0.0..1.0` | Backing FSR touch force on the ribbon strip |
| `120` | `2` | `crc16` | `u16` LE | `0..65535` | CRC-16/CCITT-FALSE computed over bytes `0..120` |

**Total frame length:** `4 + 1 + 1 + 4 + 4 + 60 + 40 + 2 + 2 + 2 + 2 = 122 bytes`.

### CRC-16/CCITT-FALSE Parameters

- **Polynomial:** `0x1021`
- **Initial Value:** `0xFFFF`
- **Input Reflection:** `false`
- **Output Reflection:** `false`
- **Final XOR:** `0x0000`
- **Coverage:** Bytes `0..120` (120 bytes); result stored little-endian at bytes `120..122`.

```python
def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc
```

---

## 2. Conductor Processing Semantics (`AnalogHardwareProcessor`)

1. **Hysteresis & Anti-Chatter:**
   - **Rising Edge (`NoteOn` / chord strike):** Triggered when sensor is armed (`< 0.08`) and `force >= 0.14`.
   - **Sustain Hold:** Remains held while `force >= 0.08`, suppressing bounce re-triggers inside `[0.08, 0.14)`.
   - **Release (`NoteOff`):** Triggered when `force < 0.08`. When all 50 FSRs + ribbon release, the processor closes damper `CC64 = 0.0` cleanly.
2. **Strike Velocity (`24..127`):**
   - Computed from peak pre-trigger `dForce/dt` (`units/sec` using `timestamp_us` delta) blended with peak force:
     `drive = clamp(0.62 * clamp(df_dt / 85.0, 0, 1) + 0.38 * force, 0, 1)`
     `velocity = round(24 + 103 * drive)` clamped to `[24, 127]`.
3. **Continuous Expression & Pitch Bend:**
   - **CC11 Expression:** `0.18 + 0.82 * active_force` applied across all active blend channels (`[0..15]`).
   - **SoftPot Ribbon:** While `ribbon_force > 0.06`, `ribbon_pos` (`0..1`) maps to bipolar axis `(ribbon_pos - 0.5) * 2.0` (`-1..+1`) with a `0.04` center deadzone, emitting smooth `PitchBend` across active channels and modulating `CC11`. Releasing below `0.06` recenters `PitchBend` to `0.0`.
   - **Phase Wheel:** `|wheel_delta| > 0.0005` advances the active chord's arpeggiator cursor (`trigger_phase_wheel` / `handle_phase_wheel`).

---

## 3. OSC over UDP Routes (`127.0.0.1:17899`)

Any UDP packet on `[server].osc_bind_addr` that does not start with `MRHW` is decoded as OSC (`rosc`) and increments `osc_packet_count`.

### Hardware Analog Routes

| OSC Address | Arguments | Behavior |
|---|---|---|
| `/unstrung/hex` | `index: int (0..29)`, `force: float (0..1)` | Triggers/holds/releases Tonnetz hex chord `index` + `CC11` |
| `/unstrung/pad` | `index: int (0..19)`, `force: float (0..1)` | Triggers/holds/releases right melodic pad `index` + `CC11` |
| `/unstrung/wheel` | `delta: float`, `pressure?: float (0..1)` | Advances Phase Wheel arpeggio cursor |
| `/unstrung/ribbon` | `pos: float (0..1)`, `force: float (0..1)` | Continuous pitch-bend (`pos`) + `CC11` (`force`) when `force > 0.06` |

### Standard Musical Control Routes

| OSC Address | Arguments | Behavior |
|---|---|---|
| `/unstrung/note` | `[channel?: int, midi: int, velocity: int\|float]` | Direct MIDI NoteOn (`vel > 0`) / NoteOff (`vel == 0`) |
| `/unstrung/cc` | `[channel?: int, cc: int, value: float\|int]` | MIDI Control Change (`0..1` or `0..127`) |
| `/unstrung/pitch_bend` | `[channel?: int, value: float (-1..1)]` | Channel pitch bend |
| `/unstrung/expression` | `[rms: float, rel_pitch_semi?: float, vibrato?: float]` | Updates breath/expression telemetry |
| `/unstrung/trigger` | `[action: "down"\|"up"\|float, code?: string, dwell_ms?: float]` | Conductor key impulse trigger |

---

## 4. 30-Hex Tonnetz & 20-Pad Index Mapping

### Left Deck: 30-Hex Symmetric Euler Tonnetz (`[3, 4, 5, 6, 5, 4, 3]`)

Euler pitch-class rule: `relPc = (7 * q + 3 * r) mod 12` (relative to the active piece's `home_tonic_pc`).

| Index | `(q, r)` | `relPc` | Default Quality | Borrowed | Trigger Notes |
|---:|---:|---:|---|---|---|
| `0` | `(1, -3)` | `10` | `min` | `false` | Row `r = -3` |
| `1` | `(2, -3)` | `5` | `maj` | `false` | Row `r = -3` |
| `2` | `(3, -3)` | `0` | `min` | `false` | Row `r = -3` |
| `3` | `(0, -2)` | `6` | `dim7` | `false` | Row `r = -2` |
| `4` | `(1, -2)` | `1` | `dom7` | `false` | Row `r = -2` |
| `5` | `(2, -2)` | `8` | `maj7` | `false` | Row `r = -2` |
| `6` | `(3, -2)` | `3` | `maj` | `false` | Row `r = -2` |
| `7` | `(-1, -1)` | `2` | `min7` | `false` | `ii7` |
| `8` | `(0, -1)` | `9` | `min7` | `false` | `vi7` |
| `9` | `(1, -1)` | `4` | `min7` | `false` | `iii7` |
| `10` | `(2, -1)` | `11` | `dim7` | `false` | `vii°` |
| `11` | `(3, -1)` | `6` | `dom7` | `false` | `V/iii` |
| `12` | `(-2, 0)` | `10` | `maj` | `true` | `bVII` |
| `13` | `(-1, 0)` | `5` | `maj7` | `false` | `IVmaj7` |
| `14` | `(0, 0)` | `0` | `maj` | `false` | `I` (Home Tonic Center) |
| `15` | `(1, 0)` | `7` | `maj` | `false` | `V` |
| `16` | `(2, 0)` | `2` | `dom7` | `false` | `V/V` |
| `17` | `(3, 0)` | `9` | `dom7` | `false` | `V/ii` |
| `18` | `(-2, 1)` | `1` | `maj7` | `true` | `bII` |
| `19` | `(-1, 1)` | `8` | `m6` | `true` | `iv6` (`rootRelPc=5, quality=m6`) |
| `20` | `(0, 1)` | `3` | `min` | `true` | `i` (`rootRelPc=0, quality=min`) |
| `21` | `(1, 1)` | `10` | `maj7` | `true` | `bVII` |
| `22` | `(2, 1)` | `5` | `dom7sus4` | `false` | `V7sus4` (`rootRelPc=7, quality=dom7sus4`) |
| `23` | `(-2, 2)` | `4` | `maj` | `true` | `III` |
| `24` | `(-1, 2)` | `11` | `maj` | `true` | `VII` |
| `25` | `(0, 2)` | `6` | `maj` | `true` | `bV` |
| `26` | `(1, 2)` | `1` | `dom7` | `false` | `V7` |
| `27` | `(-2, 3)` | `7` | `min` | `true` | `bvi` |
| `28` | `(-1, 3)` | `2` | `min` | `true` | `biii` |
| `29` | `(0, 3)` | `9` | `dim7` | `true` | `vii°7` |

### Right Deck: 20 Melodic Pads (`pad20ToMidi`)

Formula: `midi = clamp(72 + home_tonic_pc + octave_shift * 12 + rel_semitone, 21, 108)`

| Index | Row | Col | Degree | `rel_semitone` | C Major MIDI |
|---:|---:|---:|---|---:|---:|
| `0..4` | `0` (High) | `0..4` | `1̇, 2̇, 3̇, 5̇, 6̇` | `12, 14, 16, 19, 21` | `84, 86, 88, 91, 93` |
| `5..9` | `1` (Upper) | `0..4` | `3, 4, 5, 6, 7` | `4, 5, 7, 9, 11` | `76, 77, 79, 81, 83` |
| `10..14` | `2` (Lower) | `0..4` | `5̣, 6̣, 7̣, 1, 2` | `-5, -3, -1, 0, 2` | `67, 69, 71, 72, 74` |
| `15..19` | `3` (Chromatic) | `0..4` | `♯1, ♭3, ♯4, ♭6, ♭7` | `1, 3, 6, 8, 10` | `73, 75, 78, 80, 82` |

---

## 5. Reference Hardware BOM & Circuit Architecture

### Core Controller & Multiplexing (250 Hz Scan)

| Qty | Component | Role | Notes |
|---:|---|---|---|
| `1` | **Raspberry Pi Pico W / Pico 2 W** (or **ESP32-S3-DevKitC**) | MCU + Wi-Fi UDP / USB-CDC host link | Runs 250 Hz ADC + I2C loop |
| `4` | **CD74HC4067** 16-ch analog multiplexer | Expands 4 ADC pins to 64 analog inputs | Mux 0–1: Hex 0..29; Mux 2–3: Pad 0..19 + Ribbon |
| `50` | **Square/Hex FSRs** (Interlink FSR402/406) or **Velostat + copper PCB pads** | 30 left Tonnetz + 20 right melodic sensors | Wired with `10 kΩ` pull-down voltage dividers |
| `52` | **`10 kΩ` 1% resistors** | Pull-down sense dividers (50 pads + 2 ribbon) | Output `V_out = 3.3V * R_pull / (R_fsr + R_pull)` |
| `1` | **AS5600** 12-bit contactless magnetic rotary encoder + diametric magnet | Continuous 3D Phase Wheel | I2C (`0x36`), 4096 counts/rev, zero contact wear |
| `1` | **Spectra Symbol SoftPot (100–200 mm)** + backing FSR | Continuous pitch-bend & force ribbon | SoftPot wiper on Mux 3 ch 2 (`ribbon_pos`), FSR on ch 3 (`ribbon_force`) |
| `1` | **3.3V precision LDO / ferrite bead + 100 nF decoupling caps** | Clean ADC reference | Keeps ADC baseline noise below `< 0.015` |

### Pin & Mux Wiring Summary (Raspberry Pi Pico W)

- **Shared Mux Address Bus (`S0..S3`):** `GPIO 2, 3, 4, 5` (driven simultaneously across all 4 CD74HC4067 chips).
- **ADC Inputs (`ADC0..ADC2`):**
  - `ADC0 (GPIO 26)`: Mux 0 (`hex_forces[0..15]`)
  - `ADC1 (GPIO 27)`: Mux 1 (`hex_forces[16..29]` on ch `0..13`, `pad_forces[0..1]` on ch `14..15`)
  - `ADC2 (GPIO 28)`: Mux 2 (`pad_forces[2..17]` on ch `0..15`)
  - Note: On ESP32-S3 or Pico with an extra mux-enable pin (`EN`), Mux 3 shares `ADC2` (or uses `ADC3` / `ADS1115`) for `pad_forces[18..19]`, `ribbon_pos`, and `ribbon_force`.
- **I2C0 (`AS5600` Magnetic Rotary Encoder):** `SDA = GPIO 0`, `SCL = GPIO 1` at `400 kHz` Fast Mode.
- **Ribbon Wiring:** Add a `100 kΩ` weak pull-mid resistor divider (`3.3V -- 100k -- wiper -- 100k -- GND`) on the SoftPot wiper so floating voltage returns cleanly to `0.5` (`32767`) when untouched, while `ribbon_force` (`> 0.06`) gates pitch-bend activation.

---

## 6. REST & WebSocket Integration Endpoints

- `GET /api/v1/hardware/inputs` → Returns live `HardwareInputStatus` JSON (`devices`, `oscUdpAddr`, `binaryPacketCount`, `oscPacketCount`, `activePressure`, `activeBend`, `activePedal`, `activeSource`, `forceTouchReady`).
- `POST /api/v1/hardware/rescan` → Re-enumerates CoreMIDI/ALSA/WinMM MIDI, `gilrs` Gamepad, and `hidapi` Hall-Effect HID ports and broadcasts updated `HardwareStatus` over WebSocket.
- WebSocket `/ws`:
  - Client → Server: `{"type": "analog_force", "source": "force_touch_trackpad", "pressure": 0.65, "x": 0.12, ...}`
  - Server → Client: `{"type": "hardware_status", ...}` pushed on connect, rescan, and throttled (~18 Hz) during live analog input.
