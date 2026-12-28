"""Zero-PyTorch / Zero-MuJoCo Real-Hardware A3.2 Hand SDK 2.0.0 USB/TCP Transport Bridge.

Implements the exact wire protocol shared by:
  - `AGIMani/a3.2_cpp_sdk_v2` (`SDK 2.0.0`, `v2.0.0-docs-r3`, `include/a3/detail/Protocol.h`, `src/Protocol.cpp`), and
  - `AGIMani/a3.2-tianji-arm-hand-control` (`a3-cpp-sdk/a3_linux/{protocol,client}.py`).

Key capabilities:
  1. **Exact `AA 55` + CRC-16 Modbus Framing** over USB CDC (`/dev/ttyACM*`, 115200 baud, H7 VID:PID `0483:5740`)
     OR Ethernet TCP (`port=5001`, `TCP_NODELAY`), plus injectable byte-stream transport for deterministic tests.
  2. **Strict FUN `0x01` (`kFunHostInfo`) Firmware Handshake**:
       - Enforces `proto_major == 1` and `app_major == 1` (rejects incompatible legacy H723 firmware).
       - Reads H7 Flash `hand_side` (`0=Unset, 1=Right, 2=Left`) and FAILS CLOSED if the connected physical
         hand side disagrees with the loaded policy bundle's `hand_side`!
  3. **Strict SDK 2.0.0 Angle-Deg Command Framing (`kFunHandPosBatch 0x20`)**:
       - Converts 20D `a3::Joint` degrees strictly via `sdk_v2.rad_to_sdk2_deg`, `angles_deg_to_actuator_20`,
         and `actuator_to_hand_slots` (enforcing rotary limits `ThumbRoll [0, 119.75 deg]`, `ThumbFlex [0, 99.69 deg]`,
         4-finger yaw `+/-20.0 deg`) with optional site-specific `a32_hardware.json` calibration map overlay.
  4. **Canonical `kFunTouchData (0x04)` Tactile Decoding**:
       - Parses both Single (`0x20=Adc`, `0x21=Force`, `0x22=Combined`) and Multi (`0x25`) tactile packets,
         mapping wire invalid sentinel `0xFFFF -> NaN`, and returns 6-slot `TouchSlotReading` sequences ready
         for `tactile_proxy.decode_sdk2_touch_slots()`.
       - Supports host-side 3.0 s max-baseline subtraction (`zero_touch()`) matching `A3HandApi::zeroTouch()`.
       - NEVER touches motor touch-key IQ feedforward (`FUN 0x12 / CAN 0x212`).
  5. **Zero Silent Mock Fallback & Broadcast E-Stop**:
       - Live transport refuses missing USB port / TCP host.
       - `estop()` immediately broadcasts `FUN 0x21` driver-off (`bus=0xFF, node=0xFF, cmd=2, drv=3`) and
         latches software E-stop.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import socket
import struct
import time
from typing import Any, Protocol

import numpy as np

from a32_knob_sim2real.sdk_v2 import (
    A3_SDK_VERSION,
    RIGHT_HAND_SDK2_LINKAGE_NOTE,
    VALID_HAND_SIDES,
    actuator_to_angles_deg_20,
    actuator_to_hand_slots,
    angles_deg_to_actuator_20,
    rad_to_sdk2_deg,
)
from a32_knob_sim2real.tactile_proxy import (
    TOUCH_MODE_ADC,
    TOUCH_MODE_COMBINED,
    TOUCH_MODE_FORCE,
    TOUCH_SLOT_COUNT,
    TouchSlotReading,
)


# Wire protocol constants (`AGIMani/a3.2_cpp_sdk_v2` `include/a3/detail/Protocol.h`)
A3_DEV_TELEM = 3
A3_FUN_HOST_INFO = 0x01
A3_FUN_HAND_TELEM = 0x02
A3_FUN_BOARD_TELEM = 0x03
A3_FUN_TOUCH_DATA = 0x04
A3_FUN_TOUCH_ACK = 0x05
A3_FUN_PROTECT = 0x06
A3_FUN_HAND_SIDE = 0x10
A3_FUN_HAND_POS_BATCH = 0x20
A3_FUN_SELF_PWR = 0x21
A3_FUN_SELF_HOMING = 0x22
A3_FUN_SOFT_POWER = 0x2D
A3_SOFT_POWER_OFF = 1

A3_TOUCH_CMD_ADC = 0x20
A3_TOUCH_CMD_FORCE = 0x21
A3_TOUCH_CMD_COMBINED = 0x22
A3_TOUCH_CMD_MULTI = 0x25

A3_MIT_GEAR_RATIO = 50.0
A3_MIT_POS_COUNTS = 2097152.0
A3_INVALID_U16 = 0xFFFF
A3_LINEAR_IQ_AMP_PER_COUNT = 0.001374
A3_ROTARY_IQ_COUNTS_PER_AMP = 819.0
A3_ROTARY_SLOTS = frozenset((6, 7, 14, 15))
A3_DEFAULT_TCP_PORT = 5001

_HAND_SIDE_CODE_MAP: dict[int, str] = {0: "unset", 1: "right", 2: "left"}


class A3TransportError(RuntimeError):
    """Raised on A3.2 hand USB/TCP handshake, framing, chirality, or E-stop errors."""


class ByteStream(Protocol):
    """Minimal byte-stream interface satisfied by USB serial, TCP socket wrapper, or in-memory test double."""

    def write_all(self, data: bytes) -> None: ...
    def read_available(self, max_bytes: int, timeout_s: float) -> bytes: ...
    def close(self) -> None: ...


# ==============================================================================
# Exact CRC-16 Modbus & `AA 55` Frame Codec
# ==============================================================================

def _build_crc_table() -> tuple[int, ...]:
    table = []
    for byte in range(256):
        crc = byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xA001 if crc & 1 else 0)
        table.append(crc)
    return tuple(table)


_CRC_TABLE = _build_crc_table()


def crc16_modbus(data: bytes | bytearray | memoryview) -> int:
    crc = 0xFFFF
    for byte in data:
        crc = (crc >> 8) ^ _CRC_TABLE[(crc ^ byte) & 0xFF]
    return crc


def pack_aa55(fun: int, payload: bytes = b"") -> bytes:
    body = b"\xaa\x55" + struct.pack("<HBB", len(payload), A3_DEV_TELEM, int(fun) & 0xFF) + payload
    return body + struct.pack("<H", crc16_modbus(body))


def pack_host_info() -> bytes:
    """FUN 0x01 host handshake request (`proto_major=1, proto_minor=1, app_major=1`)."""
    return pack_aa55(A3_FUN_HOST_INFO, bytes([1, 1, 0, 1, 0, 0, 0, 0]))


def parse_host_info_reply(payload: bytes) -> dict[str, Any]:
    """Decode 8-byte FUN 0x01 reply and enforce `proto_major == 1` & `app_major == 1`."""
    if len(payload) != 8:
        raise A3TransportError(f"Invalid FUN 0x01 payload length {len(payload)} (expected 8)")
    proto_major, proto_minor, app_major, app_minor, app_patch, app_build, side_code, flags = payload
    if proto_major != 1 or app_major != 1:
        raise A3TransportError(
            f"Incompatible A3 firmware: proto={proto_major}.{proto_minor}, app={app_major}.{app_minor}; "
            "require proto_major=1, app_major=1 (not legacy H723)."
        )
    return {
        "proto_major": int(proto_major),
        "proto_minor": int(proto_minor),
        "app_major": int(app_major),
        "app_minor": int(app_minor),
        "app_patch": int(app_patch),
        "app_build": int(app_build),
        "hand_side_code": int(side_code),
        "hand_side": _HAND_SIDE_CODE_MAP.get(int(side_code), "unknown"),
        "rot_abs": bool(flags & 0x01),
    }


def bus_node_for_slot(slot: int) -> tuple[int, int]:
    if not isinstance(slot, int) or isinstance(slot, bool) or not (0 <= slot < 18):
        raise ValueError(f"Invalid A3 self slot {slot!r}; expected int in 0..17")
    if slot < 8:
        return (0, slot + 1)
    if slot < 16:
        return (1, slot - 7)
    return (2, slot - 15)


def pack_self_power(slot: int | None, on: bool, drv: int = 3) -> bytes:
    """FUN 0x21 motor power enable/disable (`slot=None` -> broadcast `0xFF, 0xFF`)."""
    bus, node = (0xFF, 0xFF) if slot is None else bus_node_for_slot(slot)
    return pack_aa55(A3_FUN_SELF_PWR, bytes([bus, node, 1 if on else 2, int(drv) & 0xFF]))


def pack_hand_pos_batch(
    self_pos_18: np.ndarray,
    mit_pos_out_deg_2: np.ndarray,
    *,
    seq: int = 0,
    mit_vel_out_rpm_2: np.ndarray | None = None,
    mit_iq_a_2: np.ndarray | None = None,
) -> bytes:
    """Pack 108-byte FUN 0x20 position batch (MIT output-axis values scaled x50 internally)."""
    s18 = np.asarray(self_pos_18, dtype=np.float64).reshape(18)
    mp2 = np.asarray(mit_pos_out_deg_2, dtype=np.float64).reshape(2)
    mv2 = np.zeros(2, dtype=np.float64) if mit_vel_out_rpm_2 is None else np.asarray(mit_vel_out_rpm_2, dtype=np.float64).reshape(2)
    mi2 = np.zeros(2, dtype=np.float64) if mit_iq_a_2 is None else np.asarray(mit_iq_a_2, dtype=np.float64).reshape(2)
    if not (np.isfinite(s18).all() and np.isfinite(mp2).all() and np.isfinite(mv2).all() and np.isfinite(mi2).all()):
        raise A3TransportError("Non-finite value in pack_hand_pos_batch")
    vals = [
        *[float(v) for v in s18],
        *[float(v) * A3_MIT_GEAR_RATIO for v in mp2],
        *[float(v) * A3_MIT_GEAR_RATIO for v in mv2],
        *[float(v) for v in mi2],
    ]
    return pack_aa55(A3_FUN_HAND_POS_BATCH, struct.pack("<B24f3x", int(seq) & 0xFF, *vals))


def parse_hand_telemetry(payload: bytes) -> dict[str, Any]:
    """Decode 444B or 484B FUN 0x02 hand telemetry frame into self[18] + mit[2] + currents_a[20]."""
    if len(payload) not in (444, 484):
        raise A3TransportError(f"Unsupported FUN 0x02 telemetry length {len(payload)} (expected 444 or 484)")
    seq, mit_mask, _, tick_ms, online_mask = struct.unpack_from("<HBBII", payload, 0)
    self_motors = []
    for slot in range(18):
        off = 12 + 24 * slot
        h_val, pos_act, iq_meas, iq_ref, pos_ref, grav_ma, temp_centi = struct.unpack_from("<5fhh", payload, off)
        is_rot = slot in A3_ROTARY_SLOTS
        iq_amp = (float(iq_meas) / A3_ROTARY_IQ_COUNTS_PER_AMP) if is_rot else (float(iq_meas) * A3_LINEAR_IQ_AMP_PER_COUNT)
        self_motors.append({
            "slot": slot,
            "online": bool(online_mask & (1 << slot)),
            "pos_act": float(pos_act),
            "pos_ref": float(pos_ref),
            "iq_meas": float(iq_meas),
            "iq_amp": iq_amp,
            "iq_ref": float(iq_ref),
            "grav_iq_ma": int(grav_ma),
            "temp_c": None if temp_centi == 0x7FFF else float(temp_centi) / 100.0,
            "homing_or_theta": float(h_val),
        })

    mit_motors = []
    if len(payload) == 484:
        for idx in range(2):
            raw = payload[444 + 20 * idx : 464 + 20 * idx]
            addr, fun, pos_u32, vel_u16, iq_u16, volt_u16, fault_u32, st, calib, mode, mtype = struct.unpack("<BBIHHHIBBBB", raw)
            online = bool(mit_mask & (1 << idx))
            valid = online or (addr == (5 if idx == 0 else 9) and fun == 5)
            mit_motors.append({
                "index": idx,
                "valid": valid,
                "online": online,
                "pos_out_deg": (float(pos_u32) - float(0x80000000)) / A3_MIT_POS_COUNTS * 360.0 / A3_MIT_GEAR_RATIO,
                "vel_out_rpm": (float(vel_u16) - 32768.0) / 10.0 / A3_MIT_GEAR_RATIO,
                "iq_amp": (float(iq_u16) - 32768.0) * 11.0 / 4096.0,
                "vbus_v": float(volt_u16) / 10.0,
                "fault": int(fault_u32),
                "state": int(st),
                "calib": int(calib),
                "mode": int(mode),
                "mtype": int(mtype),
            })

    return {
        "seq": int(seq),
        "tick_ms": int(tick_ms),
        "online_mask": int(online_mask),
        "mit_mask": int(mit_mask),
        "self": self_motors,
        "mit": mit_motors,
    }


def _decode_taxel_matrix(raw: bytes, n_taxels: int, stride: int) -> np.ndarray:
    """Decode `n_taxels` taxel entries from FUN 0x04 payload.

    - `stride == 2` (`Adc`/`Force`): 1x uint16 LE (`0xFFFF` -> `NaN`).
    - `stride == 6` (`Combined`: normal + 2 tangential axes): 3x 16-bit words (`Fn:u16, Fx:i16, Fy:i16`)
      per taxel; all 6 bytes are unpacked and verified (never dropping bytes 2..5). `Fn == 0xFFFF` -> `NaN`,
      otherwise returns resultant `sqrt(Fn^2 + Fx^2 + Fy^2)` (equals `Fn` when tangential axes are 0).
    """
    vals = np.full(n_taxels, np.nan, dtype=np.float64)
    if stride <= 0 or n_taxels <= 0:
        return vals
    avail = len(raw) // stride
    count = min(n_taxels, avail)
    if stride == 6:
        for i in range(count):
            fn_u16, fx_i16, fy_i16 = struct.unpack_from("<Hhh", raw, i * 6)
            if fn_u16 == A3_INVALID_U16:
                continue
            fn = float(fn_u16)
            fx = 0.0 if fx_i16 == -32768 else float(fx_i16)
            fy = 0.0 if fy_i16 == -32768 else float(fy_i16)
            vals[i] = math.hypot(fn, math.hypot(fx, fy))
    else:
        for i in range(count):
            v = struct.unpack_from("<H", raw, i * stride)[0]
            if v != A3_INVALID_U16:
                vals[i] = float(v)
    return vals


def parse_touch_data_payload(payload: bytes) -> tuple[int, TouchSlotReading] | None:
    """Decode SDK 2.0.0 FUN 0x04 (`kFunTouchData`) payload into `(slot_index, TouchSlotReading)`."""
    if len(payload) < 6:
        return None
    src = int(payload[0])
    cmd = int(payload[2])
    dlen = struct.unpack_from("<H", payload, 4)[0]
    if not (0 <= src < TOUCH_SLOT_COUNT):
        return None
    data = payload[6 : 6 + min(dlen, len(payload) - 6)]

    if cmd in (A3_TOUCH_CMD_ADC, A3_TOUCH_CMD_FORCE, A3_TOUCH_CMD_COMBINED):
        if len(data) < 8:
            return None
        rows, cols = int(data[4]), int(data[5])
        mode = TOUCH_MODE_ADC if cmd == A3_TOUCH_CMD_ADC else (TOUCH_MODE_FORCE if cmd == A3_TOUCH_CMD_FORCE else TOUCH_MODE_COMBINED)
        stride = 6 if cmd == A3_TOUCH_CMD_COMBINED else 2
        if rows <= 0 or cols <= 0:
            return src, TouchSlotReading(rows=0, cols=0, mode=mode, valid=False, vals=np.zeros((0,), dtype=np.float64), slot_index=src)
        vals = _decode_taxel_matrix(data[8:], rows * cols, stride).reshape(rows, cols)
        return src, TouchSlotReading(rows=rows, cols=cols, mode=mode, valid=True, vals=vals, slot_index=src)

    if cmd == A3_TOUCH_CMD_MULTI:
        if len(data) < 8:
            return None
        mode = int(data[4])
        if mode not in (TOUCH_MODE_ADC, TOUCH_MODE_FORCE, TOUCH_MODE_COMBINED):
            return None
        flags = int(data[7])
        stride = 6 if mode == TOUCH_MODE_COMBINED else 2
        off = 8
        best: TouchSlotReading | None = None
        for part_idx in range(3):
            if off + 2 > len(data):
                break
            rows, cols = int(data[off]), int(data[off + 1])
            off += 2
            n_tax = rows * cols
            nbytes = n_tax * stride
            part_bytes = data[off : off + nbytes]
            off += min(nbytes, len(part_bytes))
            is_valid = bool((flags >> part_idx) & 1) and rows > 0 and cols > 0
            if is_valid and best is None:
                vals = _decode_taxel_matrix(part_bytes, n_tax, stride).reshape(rows, cols)
                best = TouchSlotReading(rows=rows, cols=cols, mode=mode, valid=True, vals=vals, slot_index=src)
        if best is None:
            return src, TouchSlotReading(rows=0, cols=0, mode=mode, valid=False, vals=np.zeros((0,), dtype=np.float64), slot_index=src)
        return src, best

    return None


class FrameDecoder:
    """Streaming `AA 55` + CRC-16 Modbus frame decoder."""

    def __init__(self) -> None:
        self.buffer = bytearray()
        self.bad_crc = 0

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        self.buffer.extend(data)
        frames: list[tuple[int, bytes]] = []
        while len(self.buffer) >= 2:
            at = self.buffer.find(b"\xaa\x55")
            if at < 0:
                self.buffer[:] = self.buffer[-1:] if self.buffer[-1] == 0xAA else b""
                break
            if at > 0:
                del self.buffer[:at]
            if len(self.buffer) < 6:
                break
            plen = struct.unpack_from("<H", self.buffer, 2)[0]
            total = plen + 8
            if total > 2048:
                del self.buffer[0]
                continue
            if len(self.buffer) < total:
                break
            raw = bytes(self.buffer[:total])
            crc_expected = struct.unpack_from("<H", raw, total - 2)[0]
            if crc16_modbus(raw[:-2]) != crc_expected:
                self.bad_crc += 1
                del self.buffer[0]
                continue
            del self.buffer[:total]
            if raw[4] == A3_DEV_TELEM:
                frames.append((raw[5], raw[6:-2]))
        return frames


# ==============================================================================
# Concrete USB CDC & TCP 5001 Byte Streams
# ==============================================================================

class _TcpByteStream:
    def __init__(self, host: str, port: int = A3_DEFAULT_TCP_PORT, timeout_s: float = 2.0):
        self._sock = socket.create_connection((host, int(port)), timeout=float(timeout_s))
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock.settimeout(0.05)

    def write_all(self, data: bytes) -> None:
        self._sock.sendall(data)

    def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
        self._sock.settimeout(max(0.0, float(timeout_s)))
        try:
            chunk = self._sock.recv(max_bytes)
        except (socket.timeout, BlockingIOError):
            return b""
        if not chunk:
            raise A3TransportError("A3 TCP peer disconnected")
        return chunk

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass


class _UsbCdcByteStream:
    def __init__(self, port: str, timeout_s: float = 2.0):
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise A3TransportError("pyserial is required for USB CDC transport (`pip install pyserial`)") from exc
        if port == "auto":
            from serial.tools import list_ports  # type: ignore

            cands = [p.device for p in list_ports.comports() if (p.vid, p.pid) == (0x0483, 0x5740)]
            if len(cands) != 1:
                raise A3TransportError(f"Expected exactly 1 H7 CDC USB device (0483:5740), found {cands}")
            port = cands[0]
        self._ser = serial.Serial(port, 115200, timeout=0.05, write_timeout=float(timeout_s), exclusive=True)
        self._ser.reset_input_buffer()

    def write_all(self, data: bytes) -> None:
        n = self._ser.write(data)
        if n != len(data):
            raise A3TransportError(f"Short USB serial write ({n}/{len(data)} bytes)")

    def read_available(self, max_bytes: int, timeout_s: float) -> bytes:
        t = max(0.0, float(timeout_s))
        waiting = int(getattr(self._ser, "in_waiting", 0) or 0)
        if t == 0.0 and waiting <= 0:
            return b""
        self._ser.timeout = t
        n_req = min(waiting, max_bytes) if waiting > 0 else 1
        return bytes(self._ser.read(max(1, n_req)))

    def close(self) -> None:
        try:
            self._ser.close()
        except Exception:
            pass


# ==============================================================================
# Live A3.2 Hand SDK 2.0.0 Transport Client
# ==============================================================================

@dataclass(frozen=True)
class HardwareChannelOverlay:
    """Optional site-specific channel calibration loaded from `a32_hardware.json`."""

    self_limits: tuple[tuple[float, float], ...]
    self_offset: np.ndarray
    self_direction: np.ndarray
    self_fb_direction: np.ndarray
    hand_side: str
    calibration_confirmed: bool


def load_hardware_channel_overlay(
    config_json: Path | str,
    *,
    allow_unconfirmed_overlay: bool = False,
) -> HardwareChannelOverlay:
    """Load `a3-cpp-sdk/config/a32_hardware.json` calibration map (fails closed unless confirmed)."""
    raw = json.loads(Path(config_json).read_text())
    cal_confirmed = raw.get("calibration_confirmed") is True
    if not cal_confirmed and not allow_unconfirmed_overlay:
        raise A3TransportError(
            f"Hardware channel overlay {config_json} has calibration_confirmed={raw.get('calibration_confirmed')!r}; "
            "confirm physical slot calibration or pass allow_unconfirmed_overlay=True explicitly."
        )
    limits: list[tuple[float, float]] = [(0.0, 20.0)] * 18
    offset = np.zeros(18, dtype=np.float64)
    direction = np.ones(18, dtype=np.float64)
    fb_dir = np.ones(18, dtype=np.float64)
    for ch in raw.get("channels", []):
        if ch.get("channel") == "self":
            idx = int(ch["index"])
            if not (0 <= idx < 18):
                raise A3TransportError(f"Invalid self channel index {idx} in {config_json}")
            lo, hi = float(ch["limits"][0]), float(ch["limits"][1])
            d_val = float(ch.get("direction", 1.0))
            fb_val = float(ch.get("feedback_direction", 1.0))
            if not (math.isfinite(d_val) and abs(d_val) > 1e-9):
                raise A3TransportError(f"Invalid zero/non-finite direction={d_val!r} for self slot {idx} in {config_json}")
            if not (math.isfinite(fb_val) and abs(fb_val) > 1e-9):
                raise A3TransportError(f"Invalid zero/non-finite feedback_direction={fb_val!r} for self slot {idx} in {config_json}")
            limits[idx] = (lo, hi)
            offset[idx] = float(ch.get("offset", 0.0))
            direction[idx] = d_val
            fb_dir[idx] = fb_val
    return HardwareChannelOverlay(
        self_limits=tuple(limits),
        self_offset=offset,
        self_direction=direction,
        self_fb_direction=fb_dir,
        hand_side=str(raw.get("hand_side", "left")),
        calibration_confirmed=cal_confirmed,
    )


class A3HandTransportBridge:
    """Real-hardware A3.2 SDK 2.0.0 USB/TCP transport bridge (zero silent mock fallback)."""

    def __init__(
        self,
        *,
        hand_side: str,
        usb_port: str | None = None,
        tcp_host: str | None = None,
        tcp_port: int = A3_DEFAULT_TCP_PORT,
        timeout_s: float = 2.0,
        max_telem_stale_s: float = 0.5,
        required_self_mask: int = (1 << 18) - 1,
        hardware_config_path: Path | str | None = None,
        allow_unconfirmed_overlay: bool = False,
        allow_unset_hand_side: bool = False,
        acknowledge_right_hand_linkage: bool = False,
        stream: ByteStream | None = None,
    ):
        if hand_side not in VALID_HAND_SIDES:
            raise ValueError(f"Invalid hand_side={hand_side!r}; expected {VALID_HAND_SIDES}")
        if hand_side == "right" and not acknowledge_right_hand_linkage:
            raise A3TransportError(
                f"Right-hand live A3.2 transport requires acknowledge_right_hand_linkage=True. {RIGHT_HAND_SDK2_LINKAGE_NOTE}"
            )
        chosen = sum(x is not None for x in (usb_port, tcp_host, stream))
        if chosen != 1:
            raise A3TransportError(
                "Specify exactly one of usb_port, tcp_host, or stream (zero silent mock fallback in live mode)."
            )

        self.hand_side = hand_side
        self.usb_port = usb_port
        self.tcp_host = tcp_host
        self.tcp_port = int(tcp_port)
        if (
            isinstance(timeout_s, (bool, np.bool_))
            or not isinstance(timeout_s, (int, float, np.integer, np.floating))
            or not math.isfinite(float(timeout_s))
            or float(timeout_s) <= 0.0
        ):
            raise A3TransportError(f"timeout_s must be a finite float > 0, got {timeout_s!r}")
        if (
            isinstance(max_telem_stale_s, (bool, np.bool_))
            or not isinstance(max_telem_stale_s, (int, float, np.integer, np.floating))
            or not math.isfinite(float(max_telem_stale_s))
            or float(max_telem_stale_s) <= 0.0
        ):
            raise A3TransportError(f"max_telem_stale_s must be a finite float > 0, got {max_telem_stale_s!r}")
        self.timeout_s = float(timeout_s)
        self.max_telem_stale_s = float(max_telem_stale_s)
        self.required_self_mask = int(required_self_mask)
        self.allow_unset_hand_side = bool(allow_unset_hand_side)
        self._injected_stream = stream
        self._stream: ByteStream | None = None
        self.overlay: HardwareChannelOverlay | None = (
            load_hardware_channel_overlay(
                hardware_config_path,
                allow_unconfirmed_overlay=allow_unconfirmed_overlay,
            )
            if hardware_config_path is not None
            else None
        )
        if self.overlay is not None and self.overlay.hand_side != hand_side:
            raise A3TransportError(
                f"Hardware config {hardware_config_path} declares hand_side={self.overlay.hand_side!r}, expected {hand_side!r}"
            )

        self.decoder = FrameDecoder()
        self.firmware: dict[str, Any] | None = None
        self.latest_telem: dict[str, Any] | None = None
        self.last_telem_monotonic: float | None = None
        self._last_telem_tick_ms: int | None = None
        self._telem_rx_count: int = 0
        self._telem_forward_count: int = 0
        self._seen_telem_faults: deque[str] = deque(maxlen=32)
        self._sticky_telem_faults: deque[str] = deque(maxlen=32)
        self._sticky_offline_faults: deque[str] = deque(maxlen=32)
        self._seen_telem_peak_curr_a: float = 0.0
        self._seen_telem_joint_peak_curr_a_20: np.ndarray = np.zeros(20, dtype=np.float64)
        self._seen_telem_joint_non_finite_20: np.ndarray = np.zeros(20, dtype=bool)
        self._seen_tick_rollback: bool = False
        self._curr_watchdog_global_a: float | None = None
        self._curr_watchdog_per_joint_a: np.ndarray | None = None
        self.last_touch_monotonic: float | None = None
        self._touch_rx_count: int = 0
        self.touch_slot_monotonic: dict[int, float] = {}
        self.touch_slot_rx_count: dict[int, int] = {i: 0 for i in range(TOUCH_SLOT_COUNT)}
        self.touch_zero_fresh_slots: list[int] = []
        self._touch_zero_valid_mask: np.ndarray = np.ones(TOUCH_SLOT_COUNT, dtype=bool)
        self._touch_zero_recording: bool = False
        self._touch_zero_max_gap_s: float | None = None
        self._touch_zero_last_rx_mono: float | None = None
        self._touch_zero_gap_error: str | None = None
        self._touch_zero_win_acc: np.ndarray = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
        self._touch_zero_win_slots: set[int] = set()
        self._touch_zero_win_rx_count: int = 0
        self.touch_slots: list[TouchSlotReading] = [
            TouchSlotReading(rows=0, cols=0, mode=TOUCH_MODE_FORCE, valid=False, vals=np.zeros((0,), dtype=np.float64), slot_index=i)
            for i in range(TOUCH_SLOT_COUNT)
        ]
        self.touch_zero_baseline_6 = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
        self._touch_zero_active = False
        self.sequence = 0
        self.connected = False
        self._motors_enabled = False
        self.estop_latched = False
        self.estop_reason = ""
        self.last_estop_fun21_ok: bool = False
        self.last_estop_mit_hold_ok: bool = False
        self.last_estop_wire_ok: bool = False
        self.last_estop_error: str = ""

    def connect(self) -> dict[str, Any]:
        """Open transport and perform mandatory FUN 0x01 firmware + hand_side handshake."""
        if self._injected_stream is not None:
            self._stream = self._injected_stream
        elif self.tcp_host is not None:
            self._stream = _TcpByteStream(self.tcp_host, self.tcp_port, timeout_s=self.timeout_s)
        else:
            assert self.usb_port is not None
            self._stream = _UsbCdcByteStream(self.usb_port, timeout_s=self.timeout_s)

        try:
            self._stream.write_all(pack_host_info())
            deadline = time.monotonic() + self.timeout_s
            while self.firmware is None and time.monotonic() < deadline:
                self.poll(timeout_s=0.02)
            if self.firmware is None:
                raise A3TransportError(
                    "Timed out waiting for A3 FUN 0x01 firmware handshake (require proto_major=1, app_major=1)."
                )
            fw_side = self.firmware["hand_side"]
            if fw_side == "unknown" or fw_side not in ("unset", "left", "right"):
                raise A3TransportError(
                    f"UNKNOWN HAND SIDE CODE ({self.firmware['hand_side_code']}): refusing to connect."
                )
            if fw_side == "unset":
                if not self.allow_unset_hand_side:
                    raise A3TransportError(
                        "Connected H7 firmware reports hand_side='unset' (code 0). "
                        "Verify physical chirality and pass allow_unset_hand_side=True / --allow-unset-hand-side to opt in."
                    )
            elif fw_side != self.hand_side:
                raise A3TransportError(
                    f"CHIRALITY MISMATCH: Connected H7 hand reports hand_side={fw_side!r}, "
                    f"but policy bundle requires hand_side={self.hand_side!r}!"
                )
            # P0-02: Refuse returning connected if handshake polling already decoded a sticky fault/over-current/rollback!
            self.check_sticky_telem_fault()
            self.connected = True
            return dict(self.firmware)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.close()
            finally:
                self._stream = None
        self.connected = False
        self._motors_enabled = False

    def __enter__(self) -> A3HandTransportBridge:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._stream is not None and not self.estop_latched and (exc_type is not None or self._motors_enabled):
            reason = f"exit_exception:{exc_type.__name__}" if exc_type is not None else "context_exit_disable_motors"
            self.estop(reason)
        self.close()

    @property
    def telem_rx_count(self) -> int:
        return self._telem_rx_count

    @property
    def telem_forward_count(self) -> int:
        return self._telem_forward_count

    @property
    def sticky_telem_fault_latched(self) -> bool:
        return bool(self._sticky_telem_faults or self._sticky_offline_faults)

    def set_current_watchdog_limits(
        self,
        global_max_a: float | None = None,
        per_joint_max_a_20: Sequence[float] | None = None,
    ) -> None:
        """Configure per-frame FUN 0x02 global and per-joint current watchdog limits (with P0-02 retroactive peak audit)."""
        if global_max_a is None:
            self._curr_watchdog_global_a = None
        else:
            if (
                isinstance(global_max_a, (bool, np.bool_))
                or not isinstance(global_max_a, (int, float, np.integer, np.floating))
                or not math.isfinite(float(global_max_a))
                or float(global_max_a) <= 0.0
            ):
                raise A3TransportError(f"Invalid global_max_a={global_max_a!r}; must be finite > 0")
            self._curr_watchdog_global_a = float(global_max_a)
        if per_joint_max_a_20 is None:
            self._curr_watchdog_per_joint_a = None
        else:
            arr = np.asarray(per_joint_max_a_20, dtype=np.float64).reshape(20)
            if not np.isfinite(arr).all() or np.any(arr <= 0.0):
                raise A3TransportError("Invalid per_joint_max_a_20; expected 20 finite positive floats")
            self._curr_watchdog_per_joint_a = arr.copy()

        # P0-02: Retroactively audit every frame already decoded (e.g., during connect() handshake!)
        retro_violations: list[str] = []
        if self._curr_watchdog_global_a is not None:
            if (
                not math.isfinite(self._seen_telem_peak_curr_a)
                or self._seen_telem_peak_curr_a > self._curr_watchdog_global_a + 1e-9
            ):
                retro_violations.append(
                    f"overcurrent_retroactive_global({self._seen_telem_peak_curr_a:.3f}A>{self._curr_watchdog_global_a:.3f}A)"
                )
        if self._curr_watchdog_per_joint_a is not None:
            for j_idx in range(20):
                if bool(self._seen_telem_joint_non_finite_20[j_idx]):
                    retro_violations.append(f"overcurrent_retroactive_joint_{j_idx}(non_finite)")
                elif float(self._seen_telem_joint_peak_curr_a_20[j_idx]) > float(self._curr_watchdog_per_joint_a[j_idx]) + 1e-9:
                    retro_violations.append(
                        f"overcurrent_retroactive_joint_{j_idx}("
                        f"{float(self._seen_telem_joint_peak_curr_a_20[j_idx]):.3f}A>"
                        f"{float(self._curr_watchdog_per_joint_a[j_idx]):.3f}A)"
                    )
        if retro_violations:
            for v in retro_violations:
                self._record_sticky_fault(v)
            summary = "; ".join(retro_violations[:6])
            self.estop(f"sticky_telem_fault:{summary}")
            raise A3TransportError(f"Retroactive A3 overcurrent fault from prior telemetry frame(s): {summary}")

    def check_sticky_telem_fault(self, *, require_online_motors: bool = True) -> None:
        """Fail closed and latch E-stop if ANY consumed FUN 0x02 frame tripped a sticky fault/over-current/rollback."""
        faults = list(self._sticky_telem_faults)
        if require_online_motors:
            faults.extend(self._sticky_offline_faults)
        if faults:
            summary = "; ".join(faults[:6])
            self.estop(f"sticky_telem_fault:{summary}")
            raise A3TransportError(f"Sticky A3 telemetry fault latched: {summary}")

    @staticmethod
    def _is_u32_tick_forward(prev_tick: int, new_tick: int) -> bool:
        """Return True iff `new_tick` strictly advances forward over `prev_tick` (uint32 wrap-safe, rejects rollbacks)."""
        delta = (int(new_tick) - int(prev_tick)) & 0xFFFFFFFF
        return 0 < delta < 0x80000000

    def reset_telem_drain_diagnostics(self) -> None:
        """Reset non-fault peak-current meter before a fresh drain window (NEVER clears latched sticky faults!)."""
        if not self.sticky_telem_fault_latched:
            self._seen_telem_peak_curr_a = 0.0

    def _record_sticky_fault(self, msg: str, *, offline_only: bool = False) -> None:
        self._seen_telem_faults.append(msg)
        if offline_only:
            self._sticky_offline_faults.append(msg)
        else:
            self._sticky_telem_faults.append(msg)

    def _consume_chunk(self, chunk: bytes) -> int:
        from a32_knob_sim2real.sdk_v2 import _SDK2_JOINT_SPECS

        frames = self.decoder.feed(chunk)
        for fun, payload in frames:
            if fun == A3_FUN_HOST_INFO:
                self.firmware = parse_host_info_reply(payload)
            elif fun == A3_FUN_HAND_TELEM:
                parsed_telem = parse_hand_telemetry(payload)
                self._telem_rx_count += 1
                tick_ms = int(parsed_telem["tick_ms"])

                # P1-R6: Detect tick_ms rollback FIRST and NEVER overwrite latest_telem / timestamps on rollback!
                if (
                    self._last_telem_tick_ms is not None
                    and tick_ms != self._last_telem_tick_ms
                    and not self._is_u32_tick_forward(self._last_telem_tick_ms, tick_ms)
                ):
                    self._seen_tick_rollback = True
                    self._record_sticky_fault(f"tick_ms_rollback({self._last_telem_tick_ms}->{tick_ms})")
                    continue

                # P0-R3: Inspect EVERY decoded FUN 0x02 frame (subsequent healthy frames in same batch CANNOT mask faults!)
                if len(parsed_telem["mit"]) != 2:
                    self._record_sticky_fault(f"missing_mit_telemetry(len={len(payload)}B)")
                missing_self = self.required_self_mask & (~int(parsed_telem["online_mask"]))
                if missing_self != 0:
                    self._record_sticky_fault(f"self_motors_offline(mask=0x{missing_self:05x})", offline_only=True)

                for m in parsed_telem["self"]:
                    iq_a = abs(float(m["iq_amp"]))
                    if not math.isfinite(iq_a):
                        self._record_sticky_fault(f"self_{m['slot']}_non_finite_current")
                    else:
                        if iq_a > self._seen_telem_peak_curr_a:
                            self._seen_telem_peak_curr_a = iq_a
                        if self._curr_watchdog_global_a is not None and iq_a > self._curr_watchdog_global_a + 1e-9:
                            self._record_sticky_fault(
                                f"overcurrent_self_{m['slot']}({iq_a:.3f}A>{self._curr_watchdog_global_a:.3f}A)"
                            )
                for mit in parsed_telem["mit"]:
                    if not mit["online"] or not mit["valid"]:
                        self._record_sticky_fault(f"mit_{mit['index']}_offline_or_invalid", offline_only=True)
                    if int(mit["fault"]) != 0:
                        self._record_sticky_fault(f"mit_{mit['index']}_fault(0x{int(mit['fault']):x})")
                    iq_a = abs(float(mit["iq_amp"]))
                    if not math.isfinite(iq_a):
                        self._record_sticky_fault(f"mit_{mit['index']}_non_finite_current")
                    else:
                        if iq_a > self._seen_telem_peak_curr_a:
                            self._seen_telem_peak_curr_a = iq_a
                        if self._curr_watchdog_global_a is not None and iq_a > self._curr_watchdog_global_a + 1e-9:
                            self._record_sticky_fault(
                                f"overcurrent_mit_{mit['index']}({iq_a:.3f}A>{self._curr_watchdog_global_a:.3f}A)"
                            )

                # P0-02: Always track 20D per-joint historical peak currents from frame 0 (even before watchdog limits are configured!)
                has_mit = len(parsed_telem["mit"]) == 2
                for j_idx, (_, _, _, dest, _) in enumerate(_SDK2_JOINT_SPECS):
                    if dest == -2:
                        if not has_mit:
                            continue
                        j_curr = abs(float(parsed_telem["mit"][1]["iq_amp"]))
                    elif dest == -1:
                        if not has_mit:
                            continue
                        j_curr = abs(float(parsed_telem["mit"][0]["iq_amp"]))
                    else:
                        j_curr = abs(float(parsed_telem["self"][dest]["iq_amp"]))
                    if not math.isfinite(j_curr):
                        self._seen_telem_joint_non_finite_20[j_idx] = True
                        if self._curr_watchdog_per_joint_a is not None:
                            self._record_sticky_fault(f"joint_{j_idx}_non_finite_current")
                    else:
                        if j_curr > float(self._seen_telem_joint_peak_curr_a_20[j_idx]):
                            self._seen_telem_joint_peak_curr_a_20[j_idx] = j_curr
                        if self._curr_watchdog_per_joint_a is not None:
                            j_lim = float(self._curr_watchdog_per_joint_a[j_idx])
                            if j_curr > j_lim + 1e-9:
                                self._record_sticky_fault(f"overcurrent_joint_{j_idx}({j_curr:.3f}A>{j_lim:.3f}A)")

                if self._last_telem_tick_ms is None or self._is_u32_tick_forward(self._last_telem_tick_ms, tick_ms):
                    self._last_telem_tick_ms = tick_ms
                    self.last_telem_monotonic = time.monotonic()
                    self._telem_forward_count += 1
                self.latest_telem = parsed_telem
            elif fun == A3_FUN_TOUCH_DATA:
                parsed = parse_touch_data_payload(payload)
                if parsed is not None:
                    slot_i, reading = parsed
                    self.touch_slots[slot_i] = reading
                    if reading.valid:
                        rx_mono = time.monotonic()
                        self._touch_rx_count += 1
                        self.last_touch_monotonic = rx_mono
                        self.touch_slot_monotonic[slot_i] = rx_mono
                        self.touch_slot_rx_count[slot_i] = self.touch_slot_rx_count.get(slot_i, 0) + 1
                        # P1-02: Timestamp & gap-check EVERY valid finite tactile frame at exact decode time!
                        if self._touch_zero_recording and reading.vals is not None:
                            arr_t = np.asarray(reading.vals, dtype=np.float64)
                            finite_t = arr_t[np.isfinite(arr_t)]
                            if finite_t.size > 0:
                                if (
                                    self._touch_zero_max_gap_s is not None
                                    and self._touch_zero_last_rx_mono is not None
                                    and (rx_mono - self._touch_zero_last_rx_mono) > self._touch_zero_max_gap_s + 1e-9
                                ):
                                    if self._touch_zero_gap_error is None:
                                        self._touch_zero_gap_error = (
                                            f"zero_touch() per-frame tactile gap "
                                            f"({rx_mono - self._touch_zero_last_rx_mono:.3f} s "
                                            f"> max_gap_s={self._touch_zero_max_gap_s:.3f} s)"
                                        )
                                self._touch_zero_last_rx_mono = rx_mono
                                peak_t = float(np.max(finite_t))
                                if peak_t > float(self._touch_zero_win_acc[slot_i]):
                                    self._touch_zero_win_acc[slot_i] = peak_t
                                self._touch_zero_win_slots.add(slot_i)
                                self._touch_zero_win_rx_count += 1
        return len(frames)

    def drain_rx_until_empty(
        self,
        *,
        max_rounds: int = 2048,
        max_bytes: int = 8 * 1024 * 1024,
    ) -> dict[str, Any]:
        """Drain ALL queued non-blocking RX bytes until `read_available(..., 0.0)` returns `b""` (P0-R1)."""
        if self._stream is None:
            raise A3TransportError("A3HandTransportBridge is closed")
        rounds_limit = max(1, int(max_rounds))
        bytes_limit = max(1, int(max_bytes))
        bytes_read = 0
        frames_decoded = 0
        rounds = 0
        drained_empty = False
        while rounds < rounds_limit and bytes_read < bytes_limit:
            chunk = self._stream.read_available(min(8192, bytes_limit - bytes_read), 0.0)
            rounds += 1
            if not chunk:
                drained_empty = True
                break
            bytes_read += len(chunk)
            frames_decoded += self._consume_chunk(chunk)
        return {
            "bytes_read": int(bytes_read),
            "frames_decoded": int(frames_decoded),
            "rounds": int(rounds),
            "drained_empty": bool(drained_empty),
            "residual_rx_bytes": int(len(self.decoder.buffer)),
        }

    def poll(self, timeout_s: float = 0.01, *, max_drain_chunks: int = 32) -> int:
        """Read & drain available buffered bytes (up to `max_drain_chunks * 8 KB`) and decode frames."""
        if self._stream is None:
            raise A3TransportError("A3HandTransportBridge is closed")
        chunk = self._stream.read_available(8192, timeout_s)
        if not chunk:
            return 0
        total_frames = self._consume_chunk(chunk)
        for _ in range(max(0, int(max_drain_chunks) - 1)):
            more = self._stream.read_available(8192, 0.0)
            if not more:
                break
            total_frames += self._consume_chunk(more)
        return total_frames

    def get_touch_slots(self) -> list[TouchSlotReading]:
        """Return 6-slot tactile readings with host-side `zero_touch()` baseline subtracted (matching `A3HandApi::touch()`)."""
        if not self._touch_zero_active:
            return list(self.touch_slots)
        adjusted: list[TouchSlotReading] = []
        for i, sl in enumerate(self.touch_slots):
            if not bool(self._touch_zero_valid_mask[i]):
                # P1-R2: Slots that were NEVER refreshed during zero_touch() remain invalid (never promote stale cache!)
                adjusted.append(
                    TouchSlotReading(
                        rows=sl.rows,
                        cols=sl.cols,
                        mode=sl.mode,
                        valid=False,
                        vals=np.zeros((0,), dtype=np.float64),
                        slot_index=sl.slot_index,
                        combined_layout=sl.combined_layout,
                    )
                )
                continue
            if not sl.valid or sl.vals is None:
                adjusted.append(sl)
                continue
            arr = np.asarray(sl.vals, dtype=np.float64)
            base = float(self.touch_zero_baseline_6[i])
            sub = np.where(np.isfinite(arr), np.maximum(0.0, arr - base), np.nan)
            adjusted.append(
                TouchSlotReading(
                    rows=sl.rows,
                    cols=sl.cols,
                    mode=sl.mode,
                    valid=sl.valid,
                    vals=sub,
                    slot_index=sl.slot_index,
                    combined_layout=sl.combined_layout,
                )
            )
        return adjusted

    def read_joint_state_sdk2_deg(
        self,
        *,
        timeout_s: float | None = None,
        max_stale_s: float | None = None,
        require_online_motors: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, list[TouchSlotReading]]:
        """Read fresh 20D joint angles (SDK 2.0.0 deg), 20D motor currents (A), and 6-slot tactile readings."""
        if not self.connected:
            raise A3TransportError("A3HandTransportBridge is not connected")
        raw_wait = self.timeout_s if timeout_s is None else timeout_s
        raw_stale = self.max_telem_stale_s if max_stale_s is None else max_stale_s
        if (
            isinstance(raw_wait, (bool, np.bool_))
            or not isinstance(raw_wait, (int, float, np.integer, np.floating))
            or not math.isfinite(float(raw_wait))
            or float(raw_wait) <= 0.0
        ):
            self.estop(f"invalid_timeout_s({raw_wait!r})")
            raise A3TransportError(f"Invalid timeout_s={raw_wait!r}; must be finite > 0")
        if (
            isinstance(raw_stale, (bool, np.bool_))
            or not isinstance(raw_stale, (int, float, np.integer, np.floating))
            or not math.isfinite(float(raw_stale))
            or float(raw_stale) <= 0.0
        ):
            self.estop(f"invalid_max_stale_s({raw_stale!r})")
            raise A3TransportError(f"Invalid max_stale_s={raw_stale!r}; must be finite > 0")
        wait_s = float(raw_wait)
        stale_cap = float(raw_stale)
        # P0-R3 / P1-R6: Immediately reject any sticky fault/rollback/over-current latched from prior frames!
        self.check_sticky_telem_fault(require_online_motors=require_online_motors)
        now = time.monotonic()
        need_fresh = (
            self.latest_telem is None
            or self.last_telem_monotonic is None
            or (now - self.last_telem_monotonic) > stale_cap
        )
        if need_fresh:
            # Actively poll & drain buffered frames so multi-second arm moves never false-trip staleness,
            # while truly dead or frozen H7 streams still trip `stale_hand_telemetry` within the wait window.
            poll_window = wait_s if self.latest_telem is None else min(wait_s, max(0.05, stale_cap))
            deadline = now + poll_window
            while True:
                self.poll(timeout_s=0.01)
                self.check_sticky_telem_fault(require_online_motors=require_online_motors)
                now = time.monotonic()
                if (
                    self.latest_telem is not None
                    and self.last_telem_monotonic is not None
                    and (now - self.last_telem_monotonic) <= stale_cap
                ):
                    break
                if now >= deadline:
                    break
        self.check_sticky_telem_fault(require_online_motors=require_online_motors)
        if self.latest_telem is None or self.last_telem_monotonic is None:
            self.estop("hand_telemetry_timeout")
            raise A3TransportError("Timed out waiting for A3 FUN 0x02 hand telemetry")

        age_s = time.monotonic() - self.last_telem_monotonic
        if age_s > stale_cap:
            self.estop(f"stale_hand_telemetry({age_s:.3f}s>{stale_cap:.3f}s)")
            raise A3TransportError(f"Stale A3 hand telemetry: last fresh packet was {age_s:.3f} s ago (limit {stale_cap:.3f} s)")

        telem = self.latest_telem
        if len(telem["mit"]) != 2:
            self.estop("missing_mit_telemetry")
            raise A3TransportError("A3 telemetry missing MIT channels (need 484-byte FUN 0x02 frame)")

        if require_online_motors:
            missing_self = self.required_self_mask & (~int(telem["online_mask"]))
            if missing_self != 0:
                self.estop(f"self_motors_offline(mask=0x{missing_self:05x})")
                raise A3TransportError(f"Required A3 self motor(s) offline: missing mask 0x{missing_self:05x}")
            for mit in telem["mit"]:
                if not mit["online"] or not mit["valid"]:
                    self.estop(f"mit_{mit['index']}_offline_or_invalid")
                    raise A3TransportError(f"A3 MIT thumb motor {mit['index']} offline or invalid")
                if int(mit["fault"]) != 0:
                    self.estop(f"mit_{mit['index']}_fault(0x{int(mit['fault']):x})")
                    raise A3TransportError(f"A3 MIT thumb motor {mit['index']} active fault: 0x{int(mit['fault']):x}")

        self_pos = np.array([m["pos_act"] for m in telem["self"]], dtype=np.float64)
        if self.overlay is not None:
            self_pos = (self_pos * self.overlay.self_fb_direction - self.overlay.self_offset) / self.overlay.self_direction
        mit_pos = np.array([m["pos_out_deg"] for m in telem["mit"]], dtype=np.float64)

        # Map (self[18], mit[2]) back to canonical 20D actuator vector -> 20D SDK 2.0.0 degrees
        from a32_knob_sim2real.sdk_v2 import _SDK2_JOINT_SPECS

        act20 = np.zeros(20, dtype=np.float64)
        curr20 = np.zeros(20, dtype=np.float64)
        for i, (_, _, _, dest, _) in enumerate(_SDK2_JOINT_SPECS):
            if dest == -2:
                act20[i] = mit_pos[1]
                curr20[i] = float(telem["mit"][1]["iq_amp"])
            elif dest == -1:
                act20[i] = mit_pos[0]
                curr20[i] = float(telem["mit"][0]["iq_amp"])
            else:
                act20[i] = self_pos[dest]
                curr20[i] = float(telem["self"][dest]["iq_amp"])

        try:
            q20_deg = actuator_to_angles_deg_20(act20, clamp_feedback_jitter=True)
        except Exception as exc:
            self.estop(f"invalid_hand_encoder_feedback:{exc}")
            raise A3TransportError(f"Invalid A3 encoder feedback: {exc}") from exc
        if self._curr_watchdog_global_a is not None:
            abs_c = np.abs(curr20)
            if not np.isfinite(abs_c).all() or float(np.max(abs_c)) > self._curr_watchdog_global_a + 1e-9:
                peak_c = float(np.max(abs_c)) if np.isfinite(abs_c).all() else float("nan")
                self.estop(f"overcurrent_global({peak_c:.3f}A>{self._curr_watchdog_global_a:.3f}A)")
                raise A3TransportError(
                    f"A3 over-current watchdog tripped: peak={peak_c:.3f} A > {self._curr_watchdog_global_a:.3f} A"
                )
        if self._curr_watchdog_per_joint_a is not None:
            abs_c = np.abs(curr20)
            excess = abs_c - self._curr_watchdog_per_joint_a
            worst_j = int(np.argmax(excess))
            if not np.isfinite(abs_c).all() or float(excess[worst_j]) > 1e-9:
                self.estop(
                    f"overcurrent_joint_{worst_j}({abs_c[worst_j]:.3f}A>{self._curr_watchdog_per_joint_a[worst_j]:.3f}A)"
                )
                raise A3TransportError(
                    f"A3 per-joint current watchdog tripped on joint[{worst_j}]: "
                    f"{abs_c[worst_j]:.3f} A > {self._curr_watchdog_per_joint_a[worst_j]:.3f} A"
                )
        return q20_deg.astype(np.float64), curr20, self.get_touch_slots()

    def send_joint_angles_deg(self, q20_deg: np.ndarray) -> bytes:
        """Strictly validate SDK 2.0.0 limits and transmit one 108-byte FUN 0x20 command frame."""
        if self.estop_latched:
            raise A3TransportError(f"A3 HAND E-STOP LATCHED: {self.estop_reason}")
        if not self.connected or self._stream is None:
            raise A3TransportError("A3HandTransportBridge is not connected")

        # Strict round-trip through SDK 2.0.0 rotary limit validation + four-bar linkage stroke conversion
        q_deg32 = rad_to_sdk2_deg(np.deg2rad(np.asarray(q20_deg, dtype=np.float64).reshape(20)), strict=True)
        act20 = angles_deg_to_actuator_20(q_deg32.astype(np.float64))
        self_pos, mit_pos = actuator_to_hand_slots(act20)

        if self.overlay is not None:
            wire_self = self_pos * self.overlay.self_direction + self.overlay.self_offset
            for idx, (lo, hi) in enumerate(self.overlay.self_limits):
                wire_self[idx] = min(hi, max(lo, float(wire_self[idx])))
            self_pos = wire_self

        wire = pack_hand_pos_batch(self_pos, mit_pos, seq=self.sequence)
        self._stream.write_all(wire)
        self.sequence = (self.sequence + 1) % 256
        self._motors_enabled = True
        return wire

    def enable_all_self_motors(self) -> None:
        if self.estop_latched or not self.connected or self._stream is None:
            raise A3TransportError("Cannot enable motors when disconnected or E-stopped")
        # P0-02: Never energize self motors if ANY sticky fault/over-current/rollback was latched!
        self.check_sticky_telem_fault()
        self._stream.write_all(pack_self_power(None, True))
        self._motors_enabled = True

    def soft_power_off(self) -> None:
        """Send SDK 2.0.0 FUN 0x2D soft-power-off to cut 12 V finger/MIT motor bus while keeping USB/ETH alive."""
        if self._stream is not None:
            self._stream.write_all(pack_aa55(A3_FUN_SOFT_POWER, bytes([A3_SOFT_POWER_OFF])))

    def estop(self, reason: str = "manual_estop", *, cut_12v_soft_power: bool = False) -> bool:
        """Immediately halt A3.2 hand and latch E-stop.

        SDK 2.0.0 wire stop sequence:
          1. Broadcast FUN 0x21 driver-off (`bus=0xFF, node=0xFF, cmd=2, drv=3`) to all 18 self motors.
          2. Send a zero-velocity / zero-current-feedforward hold frame (`FUN 0x20`, `mit_vel=0`,
             `mit_iq=0`, holding last measured MIT output angles) because FUN 0x21 disables self motors
             only (there is no separate per-MIT driver-off packet in the A3 protocol).
          3. Optionally issue FUN 0x2D `kSoftPowerOff` when `cut_12v_soft_power=True` to de-energize the
             entire 12 V finger + MIT load rail.

        Returns True iff FUN 0x21 (and MIT hold frame when telemetry was available) actually wrote to the
        underlying byte stream; sets `last_estop_wire_ok` and `last_estop_error` accurately on failure.
        """
        if not self.estop_latched:
            self.estop_reason = str(reason)
        self.estop_latched = True
        self._motors_enabled = False
        fun21_ok = False
        mit_hold_ok = False
        errors: list[str] = []
        if self._stream is None:
            errors.append("stream_closed")
        else:
            try:
                self._stream.write_all(pack_self_power(None, False))
                fun21_ok = True
            except Exception as exc:
                errors.append(f"fun21:{type(exc).__name__}:{exc}")
            # Zero MIT velocity & current feedforward at last measured position (never inject 0 deg jump!)
            # P1-R1: Accurately report mit_hold_ok=False whenever MIT hold is skipped or fails to write.
            if self.latest_telem is None:
                errors.append("mit_hold:skipped_no_telemetry")
            elif len(self.latest_telem.get("mit", [])) != 2:
                errors.append("mit_hold:skipped_missing_mit_channels")
            else:
                try:
                    self_hold = np.array([float(m["pos_act"]) for m in self.latest_telem["self"]], dtype=np.float64)
                    mit_hold = np.array([float(m["pos_out_deg"]) for m in self.latest_telem["mit"]], dtype=np.float64)
                    if not (np.isfinite(self_hold).all() and np.isfinite(mit_hold).all()):
                        errors.append("mit_hold:skipped_non_finite_encoders")
                    else:
                        self._stream.write_all(
                            pack_hand_pos_batch(
                                self_hold,
                                mit_hold,
                                seq=self.sequence,
                                mit_vel_out_rpm_2=np.zeros(2, dtype=np.float64),
                                mit_iq_a_2=np.zeros(2, dtype=np.float64),
                            )
                        )
                        self.sequence = (self.sequence + 1) % 256
                        mit_hold_ok = True
                except Exception as exc:
                    errors.append(f"mit_hold:{type(exc).__name__}:{exc}")
            if cut_12v_soft_power:
                try:
                    self.soft_power_off()
                except Exception as exc:
                    errors.append(f"soft_power_off:{type(exc).__name__}:{exc}")
        self.last_estop_fun21_ok = bool(fun21_ok)
        self.last_estop_mit_hold_ok = bool(mit_hold_ok)
        self.last_estop_wire_ok = bool(fun21_ok and mit_hold_ok)
        self.last_estop_error = "; ".join(errors)
        return self.last_estop_wire_ok

    def zero_touch(
        self,
        *,
        window_s: float = 3.0,
        max_gap_s: float | None = None,
        min_fresh_slots: int = 1,
    ) -> np.ndarray:
        """Host-side max-baseline tactile calibration (`A3HandApi::zeroTouch()` equivalent, hardened per P1-R2).

        Uses ONLY newly arrived FUN 0x04 packets within the calibration window, monitors continuous inter-packet
        gaps when `max_gap_s` is set, and marks slots not refreshed during the window as invalid so stale pre-window
        cached slots are never promoted as calibrated.
        """
        if not self.connected:
            raise A3TransportError("A3HandTransportBridge is not connected")
        if (
            isinstance(window_s, (bool, np.bool_))
            or not isinstance(window_s, (int, float, np.integer, np.floating))
            or not math.isfinite(float(window_s))
            or float(window_s) <= 0.0
        ):
            raise A3TransportError(f"Invalid zero_touch window_s={window_s!r}")
        eff_gap: float | None = None
        if max_gap_s is not None:
            if (
                isinstance(max_gap_s, (bool, np.bool_))
                or not isinstance(max_gap_s, (int, float, np.integer, np.floating))
                or not math.isfinite(float(max_gap_s))
                or float(max_gap_s) <= 0.0
            ):
                raise A3TransportError(f"Invalid zero_touch max_gap_s={max_gap_s!r}")
            eff_gap = float(max_gap_s)
        req_slots = max(1, int(min_fresh_slots))

        # P0-03: Reject any already-latched telemetry fault before starting calibration!
        self.check_sticky_telem_fault()

        # P1-02: Accumulate per-frame peaks & exact per-frame inter-arrival gaps inside _consume_chunk()!
        now_start = time.monotonic()
        self._touch_zero_win_acc = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
        self._touch_zero_win_slots = set()
        self._touch_zero_win_rx_count = 0
        self._touch_zero_max_gap_s = eff_gap
        self._touch_zero_last_rx_mono = now_start
        self._touch_zero_gap_error = None
        self._touch_zero_recording = True
        deadline = now_start + max(0.05, float(window_s))
        try:
            while True:
                rem = deadline - time.monotonic()
                slice_t = min(0.02, max(0.0, rem))
                self.poll(timeout_s=slice_t)
                # P0-03: Abort immediately if any MIT/over-current/444B/rollback fault arrived during zero_touch()!
                self.check_sticky_telem_fault()
                # P1-02: First check exact per-frame decode gap recorded inside _consume_chunk()
                if self._touch_zero_gap_error is not None:
                    raise A3TransportError(self._touch_zero_gap_error)
                now_m = time.monotonic()
                last_rx = self._touch_zero_last_rx_mono if self._touch_zero_last_rx_mono is not None else now_start
                if eff_gap is not None and (now_m - last_rx) > eff_gap + 1e-9:
                    raise A3TransportError(
                        f"zero_touch() tactile stream gap ({now_m - last_rx:.3f} s > max_gap_s={eff_gap:.3f} s)"
                    )
                if now_m >= deadline:
                    break
        finally:
            self._touch_zero_recording = False
            self._touch_zero_max_gap_s = None
        if self._touch_zero_gap_error is not None:
            raise A3TransportError(self._touch_zero_gap_error)
        last_rx_final = self._touch_zero_last_rx_mono if self._touch_zero_last_rx_mono is not None else now_start
        if eff_gap is not None and (time.monotonic() - last_rx_final) > eff_gap + 1e-9:
            raise A3TransportError(
                f"zero_touch() trailing tactile gap ({time.monotonic() - last_rx_final:.3f} s > max_gap_s={eff_gap:.3f} s)"
            )
        fresh_slots = set(self._touch_zero_win_slots)
        acc = self._touch_zero_win_acc.copy()
        if len(fresh_slots) < req_slots:
            raise A3TransportError(
                f"zero_touch() collected only {len(fresh_slots)} window-fresh valid FUN 0x04 slot(s) "
                f"(require >= {req_slots}; stale pre-window cached slots are not counted)"
            )
        self.touch_zero_baseline_6 = acc.copy()
        self.touch_zero_fresh_slots = sorted(fresh_slots)
        self._touch_zero_valid_mask = np.array([i in fresh_slots for i in range(TOUCH_SLOT_COUNT)], dtype=bool)
        self._touch_zero_active = True
        return acc

    def zero_touch_baseline_normalized(self, config: Any) -> np.ndarray:
        """Return `touch_zero_baseline_6` scaled into post-full-scale normalized units for `decode_sdk2_touch_slots`."""
        scales = np.ones(TOUCH_SLOT_COUNT, dtype=np.float64)
        for i, sl in enumerate(self.touch_slots):
            if sl.mode == TOUCH_MODE_ADC:
                scales[i] = float(config.adc_full_scale)
            elif sl.mode == TOUCH_MODE_FORCE:
                scales[i] = float(config.force_full_scale)
            else:
                scales[i] = float(config.combined_full_scale)
        return self.touch_zero_baseline_6 / scales


def open_hand_and_verify(
    hand_transport: Any,
    q_open_deg: np.ndarray,
    *,
    dt: float = 0.02,
    ramp_s: float = 0.40,
    tol_deg: float = 5.0,
    timeout_s: float = 2.0,
    sleep_fn: Any = time.sleep,
    current_check_fn: Any = None,
    arm_health_fn: Any = None,
) -> np.ndarray:
    """Smoothly ramp the A3.2 hand to `q_open_deg` and verify post-command fresh encoders reached within `tol_deg`.

    Raises `A3TransportError` (and latches `hand_transport.estop`) if no fresh post-command FUN 0x02 frame
    verifies open within `timeout_s`, preventing any arm motion with jammed, closed, or disconnected fingers!
    When `current_check_fn` / `arm_health_fn` are provided, verifies motor currents & locked arm health on EVERY tick.
    """
    target_deg = np.asarray(q_open_deg, dtype=np.float64).reshape(20)
    if not np.isfinite(target_deg).all():
        raise A3TransportError("Non-finite q_open_deg passed to open_hand_and_verify")

    has_fwd = hasattr(hand_transport, "_telem_forward_count")
    has_rx = hasattr(hand_transport, "_telem_rx_count")

    def _frame_counter() -> int | None:
        if has_fwd:
            return int(getattr(hand_transport, "_telem_forward_count", 0))
        if has_rx:
            return int(getattr(hand_transport, "_telem_rx_count", 0))
        return None

    def _drain_rx_before_open_cmd() -> None:
        """P0-04: Drain RX to 0 bytes + 0 residual decoder bytes before sending open target so pre-queued frames cannot impersonate post-cmd feedback."""
        if not hasattr(hand_transport, "drain_rx_until_empty"):
            return
        d_info = hand_transport.drain_rx_until_empty(max_rounds=2048, max_bytes=8 * 1024 * 1024)
        if hasattr(hand_transport, "check_sticky_telem_fault"):
            hand_transport.check_sticky_telem_fault()
        if not bool(d_info.get("drained_empty", False)) or int(d_info.get("residual_rx_bytes", 0)) != 0:
            hand_transport.estop("hand_open_rx_not_drained_empty")
            raise A3TransportError(
                f"Hand open verification aborted: RX buffer not cleanly emptied before open command "
                f"(drained_empty={d_info.get('drained_empty')}, residual_rx_bytes={d_info.get('residual_rx_bytes')})."
            )

    def _is_tick_strictly_forward(prev_tick: int | None, cur_tick: int | None) -> bool:
        if prev_tick is None or cur_tick is None:
            return True
        if hasattr(hand_transport, "_is_u32_tick_forward"):
            return bool(hand_transport._is_u32_tick_forward(prev_tick, cur_tick))
        return cur_tick != prev_tick

    def _wait_post_cmd_forward_frame(
        cnt_before: int | None,
        tick_before: int | None,
        window_s: float,
    ) -> bool:
        if cnt_before is None:
            hand_transport.poll(timeout_s=0.005)
            return True
        deadline = time.monotonic() + max(0.02, float(window_s))
        while True:
            rem_f = deadline - time.monotonic()
            hand_transport.poll(timeout_s=min(0.01, max(0.0, rem_f)))
            if hasattr(hand_transport, "check_sticky_telem_fault"):
                hand_transport.check_sticky_telem_fault()
            cur_cnt = _frame_counter()
            cur_tick = getattr(hand_transport, "_last_telem_tick_ms", None)
            if cur_cnt is not None and cur_cnt > cnt_before and _is_tick_strictly_forward(tick_before, cur_tick):
                return True
            if time.monotonic() >= deadline:
                return False

    def _phase2_causal_confirm() -> np.ndarray:
        """P0-04 Phase-2 causal confirmation: re-drain RX, re-send open hold, and require a strictly fresh post-send FUN 0x02 frame."""
        if arm_health_fn is not None:
            arm_health_fn()
        _drain_rx_before_open_cmd()
        cnt2 = _frame_counter()
        tick2 = getattr(hand_transport, "_last_telem_tick_ms", None)
        hand_transport.send_joint_angles_deg(target_deg)
        if not _wait_post_cmd_forward_frame(cnt2, tick2, min(0.20, float(timeout_s))):
            hand_transport.estop("hand_open_phase2_no_post_cmd_telemetry")
            raise A3TransportError(
                "Hand open Phase-2 causal confirmation failed: zero fresh post-command FUN 0x02 frames received "
                "after second open-hold command (pre-send race frame rejected; arm motion aborted)."
            )
        q_p2_deg, curr_p2_a, _ = hand_transport.read_joint_state_sdk2_deg()
        if current_check_fn is not None:
            current_check_fn(curr_p2_a)
        if arm_health_fn is not None:
            arm_health_fn()
        err_p2 = float(np.max(np.abs(q_p2_deg - target_deg)))
        if err_p2 > float(tol_deg):
            hand_transport.estop(f"hand_open_phase2_residual_exceeded(err={err_p2:.2f}deg>{tol_deg:.2f}deg)")
            raise A3TransportError(
                f"Hand open Phase-2 causal confirmation failed: encoder residual {err_p2:.2f} deg > tol {tol_deg:.2f} deg."
            )
        return q_p2_deg

    if arm_health_fn is not None:
        arm_health_fn()
    hand_transport.poll(timeout_s=0.005)
    q_start_deg, curr_start_a, _ = hand_transport.read_joint_state_sdk2_deg()
    if current_check_fn is not None:
        current_check_fn(curr_start_a)
    if arm_health_fn is not None:
        arm_health_fn()

    if float(np.max(np.abs(q_start_deg - target_deg))) <= float(tol_deg):
        # Phase 1: Drain RX -> send open target #1 -> verify forward frame & tol
        _drain_rx_before_open_cmd()
        cnt_before_fast = _frame_counter()
        tick_before_fast = getattr(hand_transport, "_last_telem_tick_ms", None)
        hand_transport.send_joint_angles_deg(target_deg)
        got_fast_post = _wait_post_cmd_forward_frame(cnt_before_fast, tick_before_fast, min(0.20, float(timeout_s)))
        if got_fast_post:
            q_chk_deg, curr_chk_a, _ = hand_transport.read_joint_state_sdk2_deg()
            if current_check_fn is not None:
                current_check_fn(curr_chk_a)
            if arm_health_fn is not None:
                arm_health_fn()
            if float(np.max(np.abs(q_chk_deg - target_deg))) <= float(tol_deg):
                # Phase 2: Second drain + open-hold send + forward frame eliminates any drain->send #1 race!
                return _phase2_causal_confirm()
            q_start_deg = q_chk_deg
        else:
            hand_transport.estop("hand_open_no_post_cmd_telemetry")
            raise A3TransportError(
                "Hand open verification failed: zero fresh post-command FUN 0x02 frames received "
                "after sending open target (refusing cached encoder authorization)."
            )

    ramp_steps = max(1, int(round(max(0.0, float(ramp_s)) / float(dt))))
    max_steps = max(ramp_steps + 5, int(math.ceil(max(float(timeout_s), float(ramp_s) + float(dt)) / float(dt))))
    next_tick = time.monotonic()
    cnt_before_target_cmd: int | None = None
    tick_before_target_cmd: int | None = None
    post_target_frame_seen = _frame_counter() is None
    q_meas_deg = q_start_deg

    for step_i in range(max_steps):
        if arm_health_fn is not None:
            arm_health_fn()
        frac = min(1.0, (step_i + 1) / float(ramp_steps))
        alpha = 0.5 - 0.5 * math.cos(math.pi * frac)
        q_cmd = (1.0 - alpha) * q_start_deg + alpha * target_deg
        if step_i + 1 == ramp_steps:
            _drain_rx_before_open_cmd()
            cnt_before_target_cmd = _frame_counter()
            tick_before_target_cmd = getattr(hand_transport, "_last_telem_tick_ms", None)
        hand_transport.send_joint_angles_deg(q_cmd)

        next_tick += float(dt)
        rem = next_tick - time.monotonic()
        if rem > 0.0:
            sleep_fn(rem)
        else:
            next_tick = time.monotonic()

        hand_transport.poll(timeout_s=0.005)
        cur_cnt = _frame_counter()
        cur_tick = getattr(hand_transport, "_last_telem_tick_ms", None)
        if step_i + 1 >= ramp_steps and cnt_before_target_cmd is not None and cur_cnt is not None:
            if cur_cnt > cnt_before_target_cmd and _is_tick_strictly_forward(tick_before_target_cmd, cur_tick):
                post_target_frame_seen = True
        q_meas_deg, curr_a, _ = hand_transport.read_joint_state_sdk2_deg()
        if current_check_fn is not None:
            current_check_fn(curr_a)
        if arm_health_fn is not None:
            arm_health_fn()
        if (
            step_i + 1 >= ramp_steps
            and post_target_frame_seen
            and float(np.max(np.abs(q_meas_deg - target_deg))) <= float(tol_deg)
        ):
            # Phase 2 causal confirmation before returning open authorization!
            return _phase2_causal_confirm()

    if not post_target_frame_seen:
        hand_transport.estop("hand_open_no_post_cmd_telemetry")
        raise A3TransportError(
            f"Hand open verification failed within {timeout_s:.2f} s: zero fresh post-command FUN 0x02 frames "
            "received after reaching open target; arm motion aborted."
        )
    err_deg = float(np.max(np.abs(q_meas_deg - target_deg)))
    hand_transport.estop(f"hand_open_verification_timeout(err={err_deg:.2f}deg>{tol_deg:.2f}deg)")
    raise A3TransportError(
        f"Hand failed encoder-verified open check within {timeout_s:.2f} s "
        f"(max residual {err_deg:.2f} deg > tol {tol_deg:.2f} deg); arm motion aborted."
    )
