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
    vals = np.full(n_taxels, np.nan, dtype=np.float64)
    avail = len(raw) // stride if stride > 0 else 0
    count = min(n_taxels, avail)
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
        self._sock.settimeout(max(0.001, float(timeout_s)))
        try:
            chunk = self._sock.recv(max_bytes)
        except socket.timeout:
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
        self._ser.timeout = max(0.001, float(timeout_s))
        waiting = getattr(self._ser, "in_waiting", 0)
        return bytes(self._ser.read(max(1, min(max(waiting, 1), max_bytes))))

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


def load_hardware_channel_overlay(config_json: Path | str) -> HardwareChannelOverlay:
    """Load `a3-cpp-sdk/config/a32_hardware.json` calibration map."""
    raw = json.loads(Path(config_json).read_text())
    limits: list[tuple[float, float]] = [(0.0, 20.0)] * 18
    offset = np.zeros(18, dtype=np.float64)
    direction = np.ones(18, dtype=np.float64)
    fb_dir = np.ones(18, dtype=np.float64)
    for ch in raw.get("channels", []):
        if ch.get("channel") == "self":
            idx = int(ch["index"])
            lo, hi = float(ch["limits"][0]), float(ch["limits"][1])
            limits[idx] = (lo, hi)
            offset[idx] = float(ch.get("offset", 0.0))
            direction[idx] = float(ch.get("direction", 1.0))
            fb_dir[idx] = float(ch.get("feedback_direction", 1.0))
    return HardwareChannelOverlay(
        self_limits=tuple(limits),
        self_offset=offset,
        self_direction=direction,
        self_fb_direction=fb_dir,
        hand_side=str(raw.get("hand_side", "left")),
        calibration_confirmed=bool(raw.get("calibration_confirmed", False)),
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
        hardware_config_path: Path | str | None = None,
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
        self.timeout_s = float(timeout_s)
        self._injected_stream = stream
        self._stream: ByteStream | None = None
        self.overlay: HardwareChannelOverlay | None = (
            load_hardware_channel_overlay(hardware_config_path) if hardware_config_path is not None else None
        )
        if self.overlay is not None and self.overlay.hand_side != hand_side:
            raise A3TransportError(
                f"Hardware config {hardware_config_path} declares hand_side={self.overlay.hand_side!r}, expected {hand_side!r}"
            )

        self.decoder = FrameDecoder()
        self.firmware: dict[str, Any] | None = None
        self.latest_telem: dict[str, Any] | None = None
        self.touch_slots: list[TouchSlotReading] = [
            TouchSlotReading(rows=0, cols=0, mode=TOUCH_MODE_FORCE, valid=False, vals=np.zeros((0,), dtype=np.float64), slot_index=i)
            for i in range(TOUCH_SLOT_COUNT)
        ]
        self.touch_zero_baseline_6 = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
        self.sequence = 0
        self.connected = False
        self.estop_latched = False
        self.estop_reason = ""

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
            if fw_side in VALID_HAND_SIDES and fw_side != self.hand_side:
                raise A3TransportError(
                    f"CHIRALITY MISMATCH: Connected H7 hand reports hand_side={fw_side!r}, "
                    f"but policy bundle requires hand_side={self.hand_side!r}!"
                )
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

    def __enter__(self) -> A3HandTransportBridge:
        self.connect()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def poll(self, timeout_s: float = 0.01) -> int:
        """Read available bytes and decode FUN 0x01, 0x02, and 0x04 frames. Returns frame count."""
        if self._stream is None:
            raise A3TransportError("A3HandTransportBridge is closed")
        chunk = self._stream.read_available(8192, timeout_s)
        if not chunk:
            return 0
        frames = self.decoder.feed(chunk)
        for fun, payload in frames:
            if fun == A3_FUN_HOST_INFO:
                self.firmware = parse_host_info_reply(payload)
            elif fun == A3_FUN_HAND_TELEM:
                self.latest_telem = parse_hand_telemetry(payload)
            elif fun == A3_FUN_TOUCH_DATA:
                parsed = parse_touch_data_payload(payload)
                if parsed is not None:
                    slot_i, reading = parsed
                    self.touch_slots[slot_i] = reading
        return len(frames)

    def read_joint_state_sdk2_deg(self, *, timeout_s: float | None = None) -> tuple[np.ndarray, np.ndarray, list[TouchSlotReading]]:
        """Read latest 20D joint angles (SDK 2.0.0 deg), 20D motor currents (A), and 6-slot tactile readings."""
        if not self.connected:
            raise A3TransportError("A3HandTransportBridge is not connected")
        wait_s = self.timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + wait_s
        while self.latest_telem is None and time.monotonic() < deadline:
            self.poll(timeout_s=0.01)
        if self.latest_telem is None:
            raise A3TransportError("Timed out waiting for A3 FUN 0x02 hand telemetry")

        telem = self.latest_telem
        if len(telem["mit"]) != 2:
            raise A3TransportError("A3 telemetry missing MIT channels (need 484-byte FUN 0x02 frame)")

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

        q20_deg = actuator_to_angles_deg_20(act20)
        return q20_deg.astype(np.float64), curr20, list(self.touch_slots)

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
        return wire

    def enable_all_self_motors(self) -> None:
        if self.estop_latched or not self.connected or self._stream is None:
            raise A3TransportError("Cannot enable motors when disconnected or E-stopped")
        self._stream.write_all(pack_self_power(None, True))

    def estop(self, reason: str = "manual_estop") -> None:
        """Immediately broadcast FUN 0x21 driver-off to all self slots and latch software E-stop."""
        if not self.estop_latched:
            self.estop_reason = str(reason)
        self.estop_latched = True
        if self._stream is not None:
            try:
                self._stream.write_all(pack_self_power(None, False))
            except Exception:
                pass

    def zero_touch(self, *, window_s: float = 3.0) -> np.ndarray:
        """Host-side 3.0 s max-baseline tactile calibration (`A3HandApi::zeroTouch()` equivalent)."""
        if not self.connected:
            raise A3TransportError("A3HandTransportBridge is not connected")
        acc = np.zeros(TOUCH_SLOT_COUNT, dtype=np.float64)
        seen_any = False
        deadline = time.monotonic() + max(0.05, float(window_s))
        while time.monotonic() < deadline:
            self.poll(timeout_s=0.02)
            for i, sl in enumerate(self.touch_slots):
                if sl.valid and sl.vals is not None:
                    arr = np.asarray(sl.vals, dtype=np.float64)
                    finite = arr[np.isfinite(arr)]
                    if finite.size > 0:
                        seen_any = True
                        acc[i] = max(acc[i], float(np.max(finite)))
        if not seen_any:
            raise A3TransportError("zero_touch() collected no valid FUN 0x04 tactile frames in calibration window")
        self.touch_zero_baseline_6 = acc.copy()
        return acc
