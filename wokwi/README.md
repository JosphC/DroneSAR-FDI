# The Wokwi node (ESP32)

The firmware (`sketch.ino`) simulates 1–3 virtual drones (one by default, `W1`) with **the same model** as the Python drones: kinematics, GPS, barometer, thermal sensor and fault injector. It also uses **the same MQTT schema** (§7). The dispatcher cannot tell the Wokwi node apart from the Python drones.

The sensors of drone `W1` are **separate chips** on the board, read over **three protocols**: GPS over UART, barometer over I2C and thermal sensor over SPI. The communication can be followed with a logic analyzer, on the serial monitor and over MQTT (see [Sensor buses](#sensor-buses)).

| File | Role |
|---|---|
| `sketch.ino` | Arduino C++ firmware (WiFi, PubSubClient, ArduinoJson, OLED, UART/I2C/SPI drivers) |
| `params.h` | **generated** from `config.yaml`: thermal field, victims, pressure, σ values, fault defaults, broker |
| `diagram.json` | the circuit: ESP32 + the 3 sensor chips + logic analyzer + OLED SSD1306 + 3 FDI LEDs + MPU6050 + HC-SR04 + potentiometer |
| `chips/sar-gps.chip.*` | GPS chip (UART): receives the stimulus, responds with `$PSARL,...*HH` |
| `chips/sar-baro.chip.*` | barometer chip (I2C 0x76), BMP280-style registers |
| `chips/sar-thermal.chip.*` | thermal sensor chip (SPI mode 0), frame with CRC-8 |
| `chips/wokwi-api.h` | the official Wokwi chip API header (a copy for compilation and tests) |
| `wokwi.toml` | configuration for Wokwi in VS Code (firmware + the 3 `.wasm` chips) |
| `libraries.txt` | libraries required in the wokwi.com web simulator |
| `gen_params.py`, `build.py` | generate `params.h`; build the firmware and the chips |
| `vcd_decode.py` | decodes the logic analyzer recording: I2C, SPI, UART + protocol checks |
| `bus_monitor.py` | live monitor of the bus counters, over MQTT |

## Peripherals

| Component | Connection | Role |
|---|---|---|
| OLED SSD1306 | I2C (SDA 21, SCL 22), 0x3C | mode, position, FDI state per sensor, MQTT connection |
| Green / yellow / red LED | GPIO 25 / 26 / 27 (with 220 Ω) | the most severe FDI state of drone W1: OK / SUSPECT or RECOVERING / FAULTY |
| MPU6050 | I2C, 0x68 | total acceleration, shown on the OLED (simulated vibrations) |
| HC-SR04 | TRIG 32, ECHO 33 | distance to the ground, shown on the OLED |
| Potentiometer | GPIO 34 (ADC) | **manual anomaly injection**: above 5%, adds a bias of up to 10 m to the barometer |

The FDI state comes from the dispatcher, on `<prefix>/fdi/W1/state` (retained, compact format under 512 B).

## Sensor buses

| Sensor (chip) | Protocol | ESP32 pins | What travels |
|---|---|---|---|
| GPS `gps1` | **UART** 115200 8N1 | RX2 = GPIO 16 (from the chip's TX) | `$PSARL,1,x,y,alt,hdop,sats*HH` (fix) or `$PSARL,0,,,,,0*HH` (no fix); HH = NMEA checksum |
| Barometer `baro1` | **I2C**, address 0x76 | SDA 21, SCL 22 (shared with the OLED and MPU6050) | pointer write `F3`, burst read of 8 bytes: STATUS, CTRL, CONFIG, –, pressure in Pa × 256 (big-endian). CHIP_ID (0xD0) = 0x58 |
| Thermal `therm1` | **SPI** mode 0, 1 MHz | SCK 18, MOSI 23, MISO 19, CS 5 | MOSI `01` + 10 × `00`; MISO: padding, status `A5`, t_max and t_mean (int32, m°C), CRC-8 (poly 0x07) |
| all | **UART** (HIL stimulus) | TX2 = GPIO 17 → the `SIM` pin of each chip | `$SIM,G,...`, `$SIM,B,<Pa>`, `$SIM,T,<t_max>,<t_mean>` or `-` on dropout |

**Why the stimulus line exists.** In a simulator, the sensor does not "feel" the world, so something has to give it the physical value. The firmware has two roles, kept separate in the code:
- **the physical model:** the true position, thermal field, pressure, noise and faults, as before;
- **the flight controller:** the drivers that read the sensors.

At every telemetry period, the model sends on the SIM line what each sensor would measure. The controller then reads the sensors over UART, I2C and SPI and builds the telemetry **only** from what it decoded from the buses. This is the layout of a HIL (hardware-in-the-loop) bench, where the sensor emulators receive their values from the simulated model.

**Faults are visible on the bus.** A GPS dropout produces a sentence without a fix, a barometer dropout a NACK on the address, and a thermal dropout status `00`. The other faults (bias, drift, stuck...) change the transmitted values.

## Monitoring the communication

**1. The logic analyzer (electrical level).** `logic1` in `diagram.json` records 8 signals:

| Channel | D0 | D1 | D2 | D3 | D4 | D5 | D6 | D7 |
|---|---|---|---|---|---|---|---|---|
| Signal | SDA | SCL | SCK | MOSI | MISO | CS | SIM (UART TX2) | GPS (UART RX2) |

When the simulation stops, Wokwi saves the recording as `sar-bus.vcd`. Decode it like this:

```bash
python -m wokwi.vcd_decode sar-bus.vcd            # transaction log + summary
python -m wokwi.vcd_decode sar-bus.vcd --summary  # summary only
```

Example output. The transactions are the firmware's real ones (the same bytes as in the serial log below); the times and the summary counters are illustrative:

```
    0.500812 s  UART SIM>  $SIM,G,24.442,1.393,1.492,0.90,11
    0.504313 s  UART GPS<  $PSARL,1,24.442,1.393,1.492,0.90,11*66  [checksum OK]
    0.509920 s  I2C  0x76 W F3                        ACK
    0.510235 s  I2C  0x76 R 01 27 00 00 01 8B E4 3E   ACK
    0.511164 s  SPI  MOSI 01 00 00 00 00 00 00 00 00 00 00 | MISO FF A5 00 00 4A 65 00 00 47 93 49  [OK: t_max=19.045 t_mean=18.323]
--- summary
uart_sim  lines=360, framing_err=0
uart_gps  sentences=120, checksum_err=0, no_fix=4, framing_err=0
i2c       transactions=482, nack=4, by_addr={'0x76': 240, '0x3C': 122, '0x68': 120}
spi       frames=120, ok=116, nodata=4, err=0
```

Alternatively, open the file in [PulseView](https://sigrok.org/wiki/PulseView), with the `i2c` (D0/D1), `spi` (D2–D5, CPOL = CPHA = 0) and `uart` (D6, D7, 115200) decoders.

**2. The serial monitor (firmware level).** Each transaction is printed with its bytes and verdict:

```
baro 0x76: CHIP_ID 0x58 OK
[HIL>] $SIM,G,24.442,1.393,1.492,0.90,11
[HIL>] $SIM,B,101348.242
[HIL>] $SIM,T,19.045,18.323
[UART<] $PSARL,1,24.442,1.393,1.492,0.90,11*66  OK
[I2C] 0x76 W F3 R 01 27 00 00 01 8B E4 3E  OK
[SPI] CS5 MISO FF A5 00 00 4A 65 00 00 47 93 49  OK
```

The log is turned off (and on) over MQTT: `{"cmd":"bus_trace","on":false}` on `<prefix>/drone/W1/cmd`. The number of bus errors is also shown on the OLED (`err U.. I.. S..`).

**3. MQTT (system level).** Every 5 s, the firmware publishes the `ok / nodata / err` counters for `uart`, `i2c` and `spi` on `<prefix>/drone/W1/bus`. Follow them with:

```bash
python -m wokwi.bus_monitor
```

The monitor flags any new error compared with the previous report.

## 1. Generating the parameters

After any change to `config.yaml` (seed, team, broker etc.):

```bash
python -m wokwi.gen_params
```

The test `tests/test_wokwi_firmware.py::test_params_h_is_up_to_date` fails if `params.h` is out of date.

## 2. Choosing the broker

The Wokwi node and the dispatcher must use **the same broker** and **the same prefix** (`mqtt.team` in `config.yaml`).

**a) Public broker (default, §3.1).** In `config.yaml`, set `mqtt.wokwi_host: broker.hivemq.com` and `mqtt.host: broker.hivemq.com`. Also change `mqtt.team` to a unique identifier, so you don't collide with other users of the public broker. Then run `python -m wokwi.gen_params`.

**b) Local Mosquitto broker via the Wokwi Private Gateway.** Wokwi for VS Code includes the private gateway, and the ESP32 sees the host machine as `host.wokwi.internal`. Set `mqtt.wokwi_host: host.wokwi.internal`, keep `mqtt.host: localhost` and run `docker compose up -d`. On wokwi.com, the private gateway requires the Wokwi Club plan; otherwise use option (a).

## 3. Running

**Wokwi for VS Code**
1. Install the `esp32:esp32` core and the libraries from `libraries.txt` (Arduino IDE → Library Manager or `arduino-cli lib install ...`).
2. Build the firmware: `python -m wokwi.build`. The `ARDUINO_CLI` variable can point to the `arduino-cli` executable. The output goes to `wokwi/build/`.
3. Build the chips: `python -m wokwi.build --chips` (with Docker running). This produces `chips/*.chip.wasm`, which `wokwi.toml` points to.
4. Open `wokwi/diagram.json` in VS Code and start the simulation (Wokwi: Start Simulator).

**wokwi.com (browser)**
1. Create a new ESP32 project.
2. Copy `sketch.ino`, `params.h` and `diagram.json`.
3. Add the chips: for each of `sar-gps`, `sar-baro` and `sar-thermal`, create the files `<name>.chip.json` and `<name>.chip.c` (the "+" button → "New file…") with the content from `chips/`. The editor compiles them by itself.
4. Add the libraries from `libraries.txt` (the Library Manager tab).
5. Start the simulation.

The serial monitor shows `WiFi connected` and `MQTT connected`. The dispatcher runs live, with the same broker:

```bash
python -m dispatcher.main                  # real time (time_scale 1, like the Wokwi node)
python -m drone_sim.swarm_sim --n 4        # the rest of the swarm in Python, also in real time
```

W1 appears in the dispatcher as a new drone. If the mission has already started, the coordinator gives it the final half of the longest cell queue.

## 4. Injecting a fault into the Wokwi node (scenario §11.11)

Over MQTT, during the run:

```bash
mosquitto_pub -h <broker> -q 1 -t 'sarswarm/<team>/sim/fault' \
  -m '{"drone_id":"W1","sensor":"baro","type":"drift","params":{"rate_m_per_s":0.2}}'
```

Or manually: turn the potentiometer above 5%, which adds a barometric bias of up to 10 m. After a few seconds, the yellow LED and then the red one light up, and the OLED shows `B:FAUL`. The dispatcher switches W1 to `DEGRADED`.

The faults accepted by the firmware are the same as in Python (`bias, drift, stuck, noise, dropout, spike, scale, jump`), with scalar parameters (`offset`, `rate`/`rate_m_per_s`, `factor`, `sigma`, `prob`, `magnitude`) and optionally `channels`.

## Verification without Wokwi

`tests/test_wokwi_firmware.py` compiles `sketch.ino` **natively** (g++ + Arduino stubs in `tests/host/`) together with **the three chips** (gcc + the host implementation of the Wokwi API, `tests/host/wokwi_host.cpp`). The chip pins are wired according to `diagram.json`, so telemetry goes through UART, I2C and SPI as in the simulator. The tests check:
- that the firmware reproduces the thermal field, pressure and kinematics from Python;
- the telemetry schema;
- faults injected via `sim/fault` and the potentiometer;
- that its telemetry, processed by the FDI engine, leads to correct detection of a barometric fault;
- the connections in `diagram.json` (chips and logic analyzer) against the firmware's pins;
- reading over all three buses, the counters published on `bus` and the serial log;
- that a dropout shows up correctly on the bus: no fix on UART, NACK on I2C, status 0 on SPI.

`tests/test_vcd_decode.py` checks the decoder on synthetic I2C/SPI/UART waveforms, including NACK, wrong CRC and wrong checksum.

The PubSubClient stub rejects messages larger than the buffer, so the test also checks the `setBufferSize(512)` call (§16.1). The tests need ArduinoJson: from the Library Manager or via `ARDUINOJSON_INCLUDE=<path>/ArduinoJson/src`.

## Limitations

- An MQTT connection has a single Last Will, so with several drones on the same ESP32, only the first one goes `offline` automatically on a crash. The others are caught by the FDI timeout (`link`).
- The firmware's noise uses a different random generator (xorshift) than numpy. The simulated world is identical, but the noise realizations differ.
- The firmware clock follows `millis()`, so it only runs in real time. If the Wokwi simulator runs slower than real time, messages arrive less often, but the 2 s timeout tolerates a slowdown of up to ~4×.
