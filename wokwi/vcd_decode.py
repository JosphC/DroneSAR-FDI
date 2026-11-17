"""Decoder for the Wokwi logic analyzer recording (.vcd file): I2C, SPI and UART (D-72).

The analyzer in diagram.json (`logic1`) has 8 channels:
  D0 SDA, D1 SCL                 – I2C (the barometer 0x76, plus OLED 0x3C and MPU6050 0x68)
  D2 SCK, D3 MOSI, D4 MISO, D5 CS – SPI (the thermal sensor)
  D6 SIM                         – UART: the HIL stimulus to the sensors ($SIM,...)
  D7 GPS                         – UART: the GPS's NMEA sentences ($PSARL,...)

Besides byte-level decoding, it checks the application protocol:
the NMEA checksum, the SPI frame's CRC-8, I2C ACK/NACK and UART stop bits.

Run:  python -m wokwi.vcd_decode sar-bus.vcd [--baud 115200] [--summary]
      (the same analysis can be done visually in PulseView, with the i2c/spi/uart decoders)
"""
from __future__ import annotations

import argparse
import bisect
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

CHANNELS = {"D0": "SDA", "D1": "SCL", "D2": "SCK", "D3": "MOSI", "D4": "MISO", "D5": "CS", "D6": "SIM", "D7": "GPS"}
UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "ps": 1e-12, "fs": 1e-15}
TH_FRAME, TH_STATUS_OK = 11, 0xA5


@dataclass
class Signal:
    times: list[float] = field(default_factory=list)   # seconds
    values: list[int] = field(default_factory=list)

    def add(self, t: float, v: int) -> None:
        if self.values and self.values[-1] == v:
            return
        if self.times and self.times[-1] == t:
            self.values[-1] = v
        else:
            self.times.append(t)
            self.values.append(v)

    def at(self, t: float, default: int = 1) -> int:
        i = bisect.bisect_right(self.times, t) - 1
        return self.values[i] if i >= 0 else default


def parse_vcd(text: str) -> dict[str, Signal]:
    """The scalar signals from a VCD, by variable name."""
    ids: dict[str, str] = {}
    sigs: dict[str, Signal] = {}
    unit, t = 1e-9, 0.0
    m = re.search(r"\$timescale\s+(\d+)\s*(\w+)\s+\$end", text)
    if m:
        unit = int(m.group(1)) * UNITS[m.group(2)]
    for vid, name in re.findall(r"\$var\s+\w+\s+1\s+(\S+)\s+(\S+)(?:\s+\[\d+\])?\s+\$end", text):
        ids[vid] = name
        sigs[name] = Signal()
    body = text.split("$enddefinitions", 1)[-1].split("$end", 1)[-1]
    for tok in body.split():
        if tok.startswith("#"):
            t = int(tok[1:]) * unit
        elif tok[0] in "01xXzZ" and tok[1:] in ids:
            sigs[ids[tok[1:]]].add(t, 1 if tok[0] == "1" else 0)
    return sigs


def roles(sigs: dict[str, Signal], mapping: dict[str, str] | None = None) -> dict[str, Signal]:
    """Channel name (D0..D7) → role (SDA, SCK, ...). Without D0..D7, channels are taken in declaration order."""
    mapping = mapping or CHANNELS
    if not any(name in mapping for name in sigs):
        mapping = dict(zip(sigs, mapping.values()))
    return {mapping[name]: s for name, s in sigs.items() if name in mapping}


# ------------------------------------------------------------------ UART (8N1, LSB first)
@dataclass
class UartByte:
    t: float
    value: int
    framing_ok: bool


def decode_uart(sig: Signal, baud: int) -> list[UartByte]:
    bit = 1.0 / baud
    out: list[UartByte] = []
    ready = -1.0
    for i in range(1, len(sig.times)):
        t = sig.times[i]
        if sig.values[i] != 0 or sig.values[i - 1] != 1 or t < ready:
            continue
        v = sum(sig.at(t + (1.5 + k) * bit) << k for k in range(8))
        out.append(UartByte(t, v, sig.at(t + 9.5 * bit) == 1))
        ready = t + 9.5 * bit
    return out


def uart_lines(data: list[UartByte]) -> list[tuple[float, str, bool]]:
    """Groups bytes into lines terminated by '\\n': (start t, text, all stop bits correct)."""
    lines, buf, t0, ok = [], [], None, True
    for b in data:
        if t0 is None:
            t0 = b.t
        ok &= b.framing_ok
        if b.value == 0x0A:
            lines.append((t0, bytes(buf).decode("ascii", "replace").rstrip("\r"), ok))
            buf, t0, ok = [], None, True
        else:
            buf.append(b.value)
    if buf:
        lines.append((t0, bytes(buf).decode("ascii", "replace"), False))
    return lines


def nmea_ok(sentence: str) -> bool:
    if not sentence.startswith("$") or "*" not in sentence:
        return False
    body, cs = sentence[1:].rsplit("*", 1)
    x = 0
    for c in body:
        x ^= ord(c)
    try:
        return int(cs[:2], 16) == x
    except ValueError:
        return False


# ------------------------------------------------------------------ I2C
@dataclass
class I2cTxn:
    t: float
    addr: int = -1
    read: bool = False
    addr_ack: bool = False
    data: list[int] = field(default_factory=list)
    acks: list[bool] = field(default_factory=list)


def decode_i2c(sda: Signal, scl: Signal) -> list[I2cTxn]:
    # SCL before SDA at the same instant: data changes while SCL is low
    events = sorted([(t, 0, v) for t, v in zip(scl.times, scl.values)] +
                    [(t, 1, v) for t, v in zip(sda.times, sda.values)])
    lv_scl, lv_sda = 1, 1
    out: list[I2cTxn] = []
    cur: I2cTxn | None = None
    bits: list[int] = []
    for t, line, v in events:
        if line == 0:
            if v == 1 and lv_scl == 0 and cur is not None:
                bits.append(lv_sda)
                if len(bits) == 9:
                    byte = int("".join(map(str, bits[:8])), 2)
                    ack = bits[8] == 0
                    if cur.addr < 0:
                        cur.addr, cur.read, cur.addr_ack = byte >> 1, bool(byte & 1), ack
                    else:
                        cur.data.append(byte)
                        cur.acks.append(ack)
                    bits = []
            lv_scl = v
        else:
            if lv_scl == 1 and v != lv_sda:
                if cur is not None and cur.addr >= 0:
                    out.append(cur)
                cur = I2cTxn(t) if v == 0 else None   # START / repeated START or STOP
                bits = []
            lv_sda = v
    if cur is not None and cur.addr >= 0:
        out.append(cur)
    return out


# ------------------------------------------------------------------ SPI (mode 0, MSB first)
@dataclass
class SpiTxn:
    t: float
    mosi: list[int] = field(default_factory=list)
    miso: list[int] = field(default_factory=list)


def decode_spi(sck: Signal, mosi: Signal, miso: Signal, cs: Signal) -> list[SpiTxn]:
    events = sorted([(t, 0, v) for t, v in zip(cs.times, cs.values)] +
                    [(t, 1, v) for t, v in zip(sck.times, sck.values)])
    out: list[SpiTxn] = []
    cur: SpiTxn | None = None
    bo = bi = n = 0
    for t, line, v in events:
        if line == 0:
            if v == 0:
                cur, bo, bi, n = SpiTxn(t), 0, 0, 0
            elif cur is not None:
                out.append(cur)
                cur = None
        elif v == 1 and cur is not None:
            bo, bi, n = bo << 1 | mosi.at(t), bi << 1 | miso.at(t), n + 1
            if n == 8:
                cur.mosi.append(bo)
                cur.miso.append(bi)
                bo = bi = n = 0
    return out


def crc8(data: list[int]) -> int:
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc << 1 ^ 0x07) & 0xFF if crc & 0x80 else crc << 1 & 0xFF
    return crc


def thermal_frame(miso: list[int]) -> tuple[str, str]:
    """(verdict, description) for a frame from the thermal sensor."""
    if len(miso) != TH_FRAME:
        return "ERR", f"length {len(miso)}"
    if crc8(miso[1:10]) != miso[10]:
        return "ERR", "CRC"
    if miso[1] != TH_STATUS_OK:
        return "NODATA", "status 0x%02X" % miso[1]

    def i32(b):
        return int.from_bytes(bytes(b), "big", signed=True) / 1000.0
    return "OK", f"t_max={i32(miso[2:6]):.3f} t_mean={i32(miso[6:10]):.3f}"


# ------------------------------------------------------------------ report
def hexs(b: list[int]) -> str:
    return " ".join(f"{x:02X}" for x in b)


def analyze(sigs: dict[str, Signal], baud: int = 115200) -> tuple[list[tuple[float, str]], dict]:
    r = roles(sigs)
    log: list[tuple[float, str]] = []
    stats: dict = {}
    if "SIM" in r:
        lines = uart_lines(decode_uart(r["SIM"], baud))
        stats["uart_sim"] = {"lines": len(lines), "framing_err": sum(not ok for *_, ok in lines)}
        log += [(t, f"UART SIM>  {s}" + ("" if ok else "  [FRAMING]")) for t, s, ok in lines]
    if "GPS" in r:
        lines = uart_lines(decode_uart(r["GPS"], baud))
        st = stats["uart_gps"] = {"sentences": len(lines), "checksum_err": 0, "no_fix": 0, "framing_err": 0}
        for t, s, ok in lines:
            good = nmea_ok(s)
            st["checksum_err"] += not good
            st["framing_err"] += not ok
            st["no_fix"] += good and s.startswith("$PSARL,0")
            log.append((t, f"UART GPS<  {s}  [{'checksum OK' if good else 'CHECKSUM'}]"))
    if "SDA" in r and "SCL" in r:
        txns = decode_i2c(r["SDA"], r["SCL"])
        st = stats["i2c"] = {"transactions": len(txns), "nack": 0, "by_addr": {}}
        for x in txns:
            nack = not x.addr_ack or not all(x.acks[:-1] if x.read else x.acks)
            st["nack"] += nack
            st["by_addr"][f"0x{x.addr:02X}"] = st["by_addr"].get(f"0x{x.addr:02X}", 0) + 1
            log.append((x.t, f"I2C  0x{x.addr:02X} {'R' if x.read else 'W'} {hexs(x.data):<24}"
                             f"  {'NACK' if nack else 'ACK'}"))
    if all(k in r for k in ("SCK", "MOSI", "MISO", "CS")):
        txns = decode_spi(r["SCK"], r["MOSI"], r["MISO"], r["CS"])
        st = stats["spi"] = {"frames": len(txns), "ok": 0, "nodata": 0, "err": 0}
        for x in txns:
            verdict, info = thermal_frame(x.miso)
            st[verdict.lower()] += 1
            log.append((x.t, f"SPI  MOSI {hexs(x.mosi)} | MISO {hexs(x.miso)}  [{verdict}: {info}]"))
    log.sort(key=lambda e: e[0])
    return log, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("vcd", type=Path)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--summary", action="store_true", help="statistics only, without the transaction log")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    log, stats = analyze(parse_vcd(args.vcd.read_text(encoding="utf-8", errors="replace")), args.baud)
    if not args.summary:
        for t, line in log:
            print(f"{t:12.6f} s  {line}")
    print("--- summary")
    for bus, st in stats.items():
        print(f"{bus:9} " + ", ".join(f"{k}={v}" for k, v in st.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
