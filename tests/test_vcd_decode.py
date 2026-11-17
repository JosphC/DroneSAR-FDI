"""wokwi/vcd_decode.py: synthetic I2C/SPI/UART waveforms, written as VCD and decoded back (D-72)."""
from __future__ import annotations

from wokwi.vcd_decode import analyze, crc8, decode_i2c, decode_spi, decode_uart, parse_vcd, roles, uart_lines

BAUD = 115200
BIT_NS = round(1e9 / BAUD)
HALF_NS = 5000                                   # I2C 100 kHz
SPI_HALF_NS = 500                                # SPI 1 MHz
NAMES = ["D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7"]
ROLE = {"SDA": "D0", "SCL": "D1", "SCK": "D2", "MOSI": "D3", "MISO": "D4", "CS": "D5", "SIM": "D6", "GPS": "D7"}


class Wave:
    def __init__(self, names=NAMES):
        self.names = names
        self.changes = {n: [(0, 0 if n == ROLE["SCK"] else 1)] for n in names}   # idle: SCK 0 (mode 0), the rest 1
        self.t = 1000

    def set(self, role: str, v: int, t: int | None = None) -> None:
        self.changes[ROLE.get(role, role)].append((self.t if t is None else t, v))

    def step(self, ns: int) -> None:
        self.t += ns

    def vcd(self, timescale: str = "1ns", scale: int = 1) -> str:
        ids = {n: chr(33 + i) for i, n in enumerate(self.names)}
        head = [f"$timescale {timescale} $end", "$scope module logic $end"]
        head += [f"$var wire 1 {ids[n]} {n} $end" for n in self.names]
        head += ["$upscope $end", "$enddefinitions $end"]
        events = sorted((t // scale, ids[n], v) for n, ch in self.changes.items() for t, v in ch)
        body, last = [], None
        for t, i, v in events:
            if t != last:
                body.append(f"#{t}")
                last = t
            body.append(f"{v}{i}")
        return "\n".join(head + body) + "\n"

    # --- encoders
    def uart(self, role: str, data: bytes, gap_bits: int = 2) -> None:
        for b in data:
            bits = [0] + [(b >> k) & 1 for k in range(8)] + [1]
            for v in bits:
                self.set(role, v)
                self.step(BIT_NS)
            self.step(gap_bits * BIT_NS)

    def i2c(self, addr: int, read: bool, data: list[int], addr_ack: bool = True, stop: bool = True) -> None:
        self.set("SDA", 1); self.set("SCL", 1); self.step(HALF_NS)
        self.set("SDA", 0); self.step(HALF_NS)                    # START
        self.set("SCL", 0); self.step(HALF_NS)

        def byte(b: int, ack: bool) -> None:
            for k in range(7, -1, -1):
                self.set("SDA", (b >> k) & 1); self.step(HALF_NS)
                self.set("SCL", 1); self.step(HALF_NS)
                self.set("SCL", 0)
            self.set("SDA", 0 if ack else 1); self.step(HALF_NS)
            self.set("SCL", 1); self.step(HALF_NS)
            self.set("SCL", 0)
        byte(addr << 1 | read, addr_ack)
        if addr_ack:
            for i, b in enumerate(data):
                byte(b, not (read and i == len(data) - 1))       # the master NACKs the last byte read
        self.set("SDA", 0); self.step(HALF_NS)
        if stop:
            self.set("SCL", 1); self.step(HALF_NS)
            self.set("SDA", 1); self.step(HALF_NS)               # STOP

    def spi(self, mosi: list[int], miso: list[int]) -> None:
        self.set("CS", 0); self.step(SPI_HALF_NS)
        for o, i in zip(mosi, miso):
            for k in range(7, -1, -1):
                self.set("MOSI", (o >> k) & 1); self.set("MISO", (i >> k) & 1); self.step(SPI_HALF_NS)
                self.set("SCK", 1); self.step(SPI_HALF_NS)
                self.set("SCK", 0)
        self.step(SPI_HALF_NS)
        self.set("CS", 1); self.step(SPI_HALF_NS)


def nmea(payload: str) -> str:
    cs = 0
    for c in payload:
        cs ^= ord(c)
    return f"${payload}*{cs:02X}\r\n"


def thermal_miso(t_max: float, t_mean: float, ok: bool = True) -> list[int]:
    f = [0xFF, 0xA5 if ok else 0x00] + [0] * 9
    if ok:
        f[2:6] = list(round(t_max * 1000).to_bytes(4, "big", signed=True))
        f[6:10] = list(round(t_mean * 1000).to_bytes(4, "big", signed=True))
    f[10] = crc8(f[1:10])
    return f


def test_uart_bytes_and_lines():
    w = Wave()
    w.uart("SIM", b"$SIM,B,101325.000\n")
    sig = parse_vcd(w.vcd())["D6"]
    data = decode_uart(sig, BAUD)
    assert bytes(b.value for b in data) == b"$SIM,B,101325.000\n" and all(b.framing_ok for b in data)
    assert [s for _, s, _ in uart_lines(data)] == ["$SIM,B,101325.000"]


def test_i2c_write_pointer_then_burst_read():
    w = Wave()
    w.i2c(0x76, False, [0xF3], stop=False)                       # repeated START, like Wire.endTransmission(false)
    w.i2c(0x76, True, [0x01, 0x27, 0x00, 0x00, 0x01, 0x8B, 0x5C, 0x20])
    sigs = parse_vcd(w.vcd())
    txns = decode_i2c(sigs["D0"], sigs["D1"])
    assert [(x.addr, x.read, x.addr_ack, x.data) for x in txns] == [
        (0x76, False, True, [0xF3]), (0x76, True, True, [0x01, 0x27, 0x00, 0x00, 0x01, 0x8B, 0x5C, 0x20])]


def test_spi_mode0_frame():
    w = Wave()
    miso = thermal_miso(36.5, 18.25)
    w.spi([0x01] + [0] * 10, miso)
    sigs = parse_vcd(w.vcd())
    (x,) = decode_spi(sigs["D2"], sigs["D3"], sigs["D4"], sigs["D5"])
    assert x.mosi == [0x01] + [0] * 10 and x.miso == miso


def test_full_capture_report_and_protocol_errors():
    w = Wave()
    w.uart("SIM", b"$SIM,G,25.000,0.000,0.000,0.90,11\n")
    w.uart("GPS", nmea("PSARL,1,25.000,0.000,0.000,0.90,11").encode())
    w.uart("GPS", nmea("PSARL,0,,,,,0").encode())
    w.uart("GPS", b"$PSARL,1,1,2,3,0.9,11*00\r\n")              # wrong checksum
    w.i2c(0x76, False, [0xF3])
    w.i2c(0x76, False, [0xF3], addr_ack=False)                  # barometer in dropout: NACK on address
    w.spi([0x01] + [0] * 10, thermal_miso(36.5, 18.25))
    w.spi([0x01] + [0] * 10, thermal_miso(0, 0, ok=False))
    bad = thermal_miso(36.5, 18.25)
    bad[10] ^= 0xFF
    w.spi([0x01] + [0] * 10, bad)
    log, stats = analyze(parse_vcd(w.vcd()), BAUD)
    assert stats["uart_sim"] == {"lines": 1, "framing_err": 0}
    assert stats["uart_gps"] == {"sentences": 3, "checksum_err": 1, "no_fix": 1, "framing_err": 0}
    assert stats["i2c"] == {"transactions": 2, "nack": 1, "by_addr": {"0x76": 2}}
    assert stats["spi"] == {"frames": 3, "ok": 1, "nodata": 1, "err": 1}
    assert any("t_max=36.500 t_mean=18.250" in line for _, line in log)
    assert [t for t, _ in log] == sorted(t for t, _ in log)


def test_bus_monitor_flags_new_errors():
    from wokwi.bus_monitor import format_stats
    a = {"drone_id": "W1", "t": 5.0, "uart": {"ok": 10, "nodata": 0, "err": 0},
         "i2c": {"ok": 10, "nodata": 0, "err": 0}, "spi": {"ok": 10, "nodata": 0, "err": 0}}
    b = {**a, "t": 10.0, "i2c": {"ok": 16, "nodata": 0, "err": 4}}
    out = format_stats(b, a).splitlines()
    assert out[0] == "[W1 t=10.0]"
    assert "ERRORS" in out[2] and "(+4)" in out[2] and "ERRORS" not in out[1] + out[3]
    assert "ERRORS" not in format_stats(b)


def test_timescale_and_channel_fallback():
    w = Wave(names=["a", "b", "c", "d", "e", "f", "g", "h"])
    w.t = 1000
    for v in [0] + [(0x41 >> k) & 1 for k in range(8)] + [1]:
        w.changes["g"].append((w.t, v))
        w.t += BIT_NS * 1000                                     # bits expressed in ps
    sigs = parse_vcd(w.vcd(timescale="1ps"))
    r = roles(sigs)
    assert set(r) == {"SDA", "SCL", "SCK", "MOSI", "MISO", "CS", "SIM", "GPS"}
    assert [b.value for b in decode_uart(r["SIM"], BAUD)] == [0x41]
