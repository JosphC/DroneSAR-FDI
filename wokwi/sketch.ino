// Wokwi node (ESP32) for the SAR-FDI swarm (§3.1).
//
// Simulates 1..N virtual drones with the same model as drone_sim/ (kinematics, GPS, barometer,
// thermal, fault injector) and the same MQTT schema (§7). The simulated world (thermal field,
// victims, pressure) and all parameters come from params.h, generated from config.yaml with
// `python -m wokwi.gen_params`.
//
// The first drone's sensors are separate chips, read over real buses (D-71):
//   GPS     – UART2 RX 16, NMEA $PSARL sentences with checksum
//   Baro    – I2C 0x76 (SDA 21, SCL 22), BMP280-style registers
//   Thermal – SPI mode 0 (SCK 18, MISO 19, MOSI 23, CS 5), frame with CRC-8
// The physical model (truth + noise + faults) sends them the measurement on the HIL stimulus line
// (UART2 TX 17); telemetry is built only from the values decoded from the buses.
// Each transaction is counted (bus_*), printed on serial (bus_trace) and published
// periodically on <prefix>/drone/<id>/bus. An 8-channel logic analyzer records the signals.
//
// Peripherals (diagram.json, §16.2):
//   OLED SSD1306 (I2C 0x3C)  – drone and FDI state
//   Green / yellow / red LED – the most severe FDI state of the first drone: OK / SUSPECT|RECOVERING / FAULTY
//   MPU6050 (I2C 0x68)       – acceleration shown on the OLED (simulated vibrations)
//   HC-SR04                  – distance to the ground shown on the OLED (sonar)
//   Potentiometer (ADC)      – manual anomaly injection: proportional baro bias (> threshold)

#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <Wire.h>
#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <math.h>
#include "params.h"

// --- pins ---
const int PIN_LED_OK = 25;
const int PIN_LED_SUSPECT = 26;
const int PIN_LED_FAULTY = 27;
const int PIN_POT = 34;
const int PIN_TRIG = 32;
const int PIN_ECHO = 33;
const int PIN_GPS_RX = 16;                 // UART2 RX ← GPS
const int PIN_SIM_TX = 17;                 // UART2 TX → HIL stimulus to all sensors
const int PIN_SPI_SCK = 18;
const int PIN_SPI_MISO = 19;
const int PIN_SPI_MOSI = 23;
const int PIN_TH_CS = 5;
const uint8_t MPU_ADDR = 0x68;
const uint8_t BARO_ADDR = 0x76;
const uint8_t OLED_ADDR = 0x3C;
const int ADC_MAX = 4095;
const unsigned long SONAR_TIMEOUT_US = 30000;

// --- sensor buses ---
const uint32_t SENSOR_BAUD = 115200;
const uint32_t SPI_HZ = 1000000;
const unsigned long GPS_TIMEOUT_MS = 50;
const uint8_t BARO_REG_ID = 0xD0, BARO_ID = 0x58, BARO_REG_STATUS = 0xF3, BARO_REG_CTRL = 0xF4;
const uint8_t BARO_BURST = 8;              // 0xF3..0xFA: status, ctrl, config, -, pressure (4 B)
const uint8_t TH_CMD_READ = 0x01, TH_STATUS_OK = 0xA5;
const int TH_FRAME = 11;
const float BUS_REPORT_S = 5.0f;

// --- sizes ---
const int MAX_WP = 16;
const int MAX_FAULTS = 4;
const int MQTT_BUFFER = 512;               // §16.1: telemetry exceeds 256 B
const unsigned long RECONNECT_MS = 2000;

enum SensorId { GPS = 0, BARO = 1, THERMAL = 2, ALL = 3, N_SENSORS = 3 };
const char* SENSOR_NAMES[] = {"gps", "baro", "thermal", "all"};
const char* FDI_SENSORS[] = {"gps", "baro", "thermal", "link"};
const char* MODES[] = {"IDLE", "SEARCH", "DEGRADED", "RTB", "CONFIRM"};

// channels per sensor (as in drone_sim/sensors.py): gps x,y,alt_m | baro alt_m | thermal t_max,t_mean
const int N_CH[] = {3, 1, 2};
const uint8_t DEFAULT_MASK[] = {0x1, 0x1, 0x3};   // faults.default_channels: gps x, baro alt_m, thermal both

// --- random generator (xorshift32 + Box-Muller) ---
struct Rng {
  uint32_t s;
  float uniform() {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return (s >> 8) * (1.0f / 16777216.0f);
  }
  float normal() {
    float u1 = uniform(), u2 = uniform();
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * PI * u2);
  }
};

struct Fault {
  bool used;
  int sensor;
  char type[8];
  float t_start, duration;                 // duration < 0 ⇒ permanent
  float offset, rate, factor, sigma, prob, magnitude;
  bool has_offset, has_rate, has_factor, has_sigma, has_prob, has_mag;
  uint8_t mask;
  bool frozen_set;
  float frozen[3];
  bool active(float t) const { return used && t >= t_start && (duration < 0 || t < t_start + duration); }
  bool ended(float t) const { return used && duration >= 0 && t >= t_start + duration; }
};

struct Drone {
  const char* id;
  float x, y, z, base_x, base_y;
  float cvx, cvy, cvz;
  float wp[MAX_WP][3];
  int nwp, iwp;
  char mode[10];
  float battery;
  uint32_t seq;
  Fault faults[MAX_FAULTS];
  float last_out[N_SENSORS][3];
  bool last_valid[N_SENSORS];
  Rng rng_sensor, rng_fault, rng_proc;
  char fdi[4][12];                         // the FDI state received from the dispatcher
};

Drone drones[N_DRONES];
WiFiClient net;
PubSubClient mqtt(net);
Adafruit_SSD1306 oled(128, 64, &Wire, -1);

unsigned long sim_step = 0;
unsigned long t0_ms = 0, last_reconnect_ms = 0, last_display_ms = 0;
const unsigned long DT_MS = (unsigned long)(DT_S * 1000.0f + 0.5f);
const unsigned long STEPS_PER_TX = (unsigned long)(1.0f / (TELEMETRY_RATE_HZ * DT_S) + 0.5f);
const unsigned long STEPS_PER_BUS_REPORT = (unsigned long)(BUS_REPORT_S / DT_S + 0.5f);
float pot_anomaly_m = 0.0f, sonar_m = 0.0f, accel_g = 0.0f;
long sync_step = -1;                       // the step requested by sync_time, applied after the step loop

// ok = measurement received; nodata = correct protocol, but the sensor has no data (no fix, status 0);
// err = bus error (NACK, CRC, checksum, timeout)
struct BusStats { uint32_t ok, nodata, err; };
BusStats bus_uart, bus_i2c, bus_spi;
bool bus_trace = true;

float sim_t() { return sim_step * DT_S; }

// ------------------------------------------------------------------ physics (§4.3)
float alt_from_pressure(float p, float p0) { return 44330.0f * (1.0f - powf(p / p0, 1.0f / 5.255f)); }
float pressure_from_alt(float h, float p0) { return p0 * powf(1.0f - h / 44330.0f, 5.255f); }
float base_pressure(float t) { return P0_HPA + P_AMP_HPA * sinf(P_OMEGA * t + P_PHASE); }

float background_temp(float x, float y) {
  float s = 0;
  for (int k = 0; k < N_MODES; k++) s += sinf(TH_KX[k] * x + TH_KY[k] * y + TH_PHASE[k]);
  return BG_MID + BG_AMP * s / N_MODES;
}

// Victims: the scenario's (params.h) plus those placed from the operator panel on <prefix>/sim/victim,
// numbered like drone_sim/scenario.py (scenario victims 0..N-1, then one id per "add", never reused).
// A board restart forgets the added victims, as the Python world would.
#define MAX_VICTIMS 32
struct Victim { float x, y, t; int id; };
struct VictimTable {
  Victim v[MAX_VICTIMS];
  int n = 0, next_id = 0;
  VictimTable() { for (int k = 0; k < N_VICTIMS; k++) add(VICTIM_X[k], VICTIM_Y[k], VICTIM_T[k]); }
  int add(float x, float y, float t) {
    int id = next_id++;                    // consumed even when full, so ids stay in step with Python
    if (n >= MAX_VICTIMS) return -1;
    v[n++] = {fminf(fmaxf(x, 0.0f), AREA_W_M), fminf(fmaxf(y, 0.0f), AREA_H_M), t, id};
    return id;
  }
  bool remove(int id) {
    for (int k = 0; k < n; k++)
      if (v[k].id == id) { for (int j = k + 1; j < n; j++) v[j - 1] = v[j]; n--; return true; }
    return false;
  }
} world;

float temperature_at(float x, float y) {
  float bg = background_temp(x, y), bump = 0;
  for (int k = 0; k < world.n; k++) {
    const Victim& w = world.v[k];
    float d2 = (x - w.x) * (x - w.x) + (y - w.y) * (y - w.y);
    float b = (w.t - bg) * expf(-d2 / (2.0f * VICTIM_RADIUS_M * VICTIM_RADIUS_M));
    if (b > bump) bump = b;
  }
  return bg + bump;
}

void handle_victim_cmd(JsonVariantConst c) {
  const char* name = c["cmd"] | "";
  if (!strcmp(name, "add") && !c["x"].isNull() && !c["y"].isNull()) {
    float t = c["temp_c"].isNull() ? VICTIM_TEMP_DEFAULT : c["temp_c"].as<float>();
    int id = world.add(c["x"].as<float>(), c["y"].as<float>(), t);
    Serial.printf("victim #%d added at (%.0f, %.0f), %.1f C\n", id, c["x"].as<float>(), c["y"].as<float>(), t);
  } else if (!strcmp(name, "remove") && !c["id"].isNull()) {
    if (world.remove(c["id"].as<int>())) Serial.printf("victim #%d removed\n", c["id"].as<int>());
  } else if (!strcmp(name, "clear")) {
    world.n = 0;
    Serial.println("all victims removed");
  }
}

void thermal_view(float x, float y, float& t_max, float& t_mean) {
  t_max = -1e9f; float sum = 0; int n = 0;
  for (float dx = -FOV_RADIUS_M; dx <= FOV_RADIUS_M + 1e-4f; dx += PIXEL_M)
    for (float dy = -FOV_RADIUS_M; dy <= FOV_RADIUS_M + 1e-4f; dy += PIXEL_M) {
      if (dx * dx + dy * dy > FOV_RADIUS_M * FOV_RADIUS_M) continue;
      float v = temperature_at(x + dx, y + dy);
      if (v > t_max) t_max = v;
      sum += v; n++;
    }
  t_mean = sum / n;
}

// ------------------------------------------------------------------ drone (§4.1)
void drone_init(Drone& d, int i) {
  memset(&d, 0, sizeof(d));
  d.id = DRONE_IDS[i];
  d.base_x = d.x = BASE_X[i];
  d.base_y = d.y = BASE_Y;
  d.battery = 100.0f;
  strcpy(d.mode, "IDLE");
  d.rng_sensor.s = SEED * 2654435761u + 3u * i + 1u;
  d.rng_fault.s = SEED * 2654435761u + 3u * i + 2u;
  d.rng_proc.s = SEED * 2654435761u + 3u * i + 3u;
  for (int k = 0; k < 4; k++) strcpy(d.fdi[k], "OK");
}

void drone_step(Drone& d, float dt) {
  if (d.iwp < d.nwp) {
    float tx = d.wp[d.iwp][0], ty = d.wp[d.iwp][1], tz = d.wp[d.iwp][2];
    float dx = tx - d.x, dy = ty - d.y, dz = tz - d.z;
    float dist = sqrtf(dx * dx + dy * dy);
    float speed = fminf(MAX_SPEED_MPS, dist / dt);
    d.cvx = dist > 0 ? dx / dist * speed : 0;
    d.cvy = dist > 0 ? dy / dist * speed : 0;
    d.cvz = fmaxf(-MAX_CLIMB_MPS, fminf(MAX_CLIMB_MPS, dz / dt));
    bool landed = tz > 0 || d.z == 0;
    if (dist <= ARRIVAL_TOL_M && fabsf(dz) <= ARRIVAL_TOL_Z_M && landed) {
      d.iwp++;
      if (d.iwp >= d.nwp && strcmp(d.mode, "RTB") == 0) strcpy(d.mode, "IDLE");
    }
  } else {
    d.cvx = d.cvy = d.cvz = 0;
  }
  bool airborne = d.z > 0 || d.cvx != 0 || d.cvy != 0 || d.cvz != 0;
  float nx = airborne ? VELOCITY_NOISE_MPS * d.rng_proc.normal() : 0;
  float ny = airborne ? VELOCITY_NOISE_MPS * d.rng_proc.normal() : 0;
  d.x += (d.cvx + nx) * dt;
  d.y += (d.cvy + ny) * dt;
  d.z = fmaxf(0.0f, d.z + d.cvz * dt);
  if (airborne) d.battery = fmaxf(0.0f, d.battery - BATTERY_DRAIN_PCT_S * dt);
}

// ------------------------------------------------------------------ faults (§4.4)
// Returns false if the sensor is in dropout (null fields).
bool apply_faults(Drone& d, int s, float* ch, float t) {
  bool valid = true;
  const float nominal[3][3] = {{GPS_SIGMA_M, GPS_SIGMA_M, GPS_SIGMA_ALT_M}, {BARO_SIGMA_M, 0, 0},
                               {THERMAL_SIGMA_C, THERMAL_SIGMA_C, 0}};
  for (int i = 0; i < MAX_FAULTS && valid; i++) {
    Fault& f = d.faults[i];
    if (!f.used || f.sensor != s) continue;
    if (!f.active(t)) {
      if (f.ended(t)) f.frozen_set = false;
      continue;
    }
    if (!strcmp(f.type, "dropout")) { valid = false; break; }
    if (!strcmp(f.type, "stuck")) {
      if (!f.frozen_set) {
        for (int c = 0; c < N_CH[s]; c++) f.frozen[c] = d.last_valid[s] ? d.last_out[s][c] : ch[c];
        f.frozen_set = true;
      }
      for (int c = 0; c < N_CH[s]; c++) ch[c] = f.frozen[c];
      continue;
    }
    bool spike_now = !strcmp(f.type, "spike") && d.rng_fault.uniform() < (f.has_prob ? f.prob : SPIKE_PROB_DEFAULT);
    float sign = spike_now && d.rng_fault.uniform() < 0.5f ? 1.0f : -1.0f;
    for (int c = 0; c < N_CH[s]; c++) {
      if (!(f.mask & (1 << c))) continue;
      if (!strcmp(f.type, "bias")) ch[c] += f.has_offset ? f.offset : BIAS_DEFAULT[s];
      else if (!strcmp(f.type, "jump")) ch[c] += f.has_offset ? f.offset : JUMP_DEFAULT_M;
      else if (!strcmp(f.type, "drift")) ch[c] += (f.has_rate ? f.rate : DRIFT_DEFAULT[s]) * (t - f.t_start);
      else if (!strcmp(f.type, "scale")) ch[c] *= f.has_factor ? f.factor : SCALE_DEFAULT;
      else if (!strcmp(f.type, "noise")) ch[c] += (f.has_sigma ? f.sigma : NOISE_FACTOR * nominal[s][c]) * d.rng_fault.normal();
      else if (spike_now) ch[c] += sign * (f.has_mag ? f.magnitude : SPIKE_MAG_DEFAULT[s]);
    }
  }
  d.last_valid[s] = valid;
  if (valid) for (int c = 0; c < N_CH[s]; c++) d.last_out[s][c] = ch[c];
  return valid;
}

bool message_dropped(Drone& d, float t) {
  for (int i = 0; i < MAX_FAULTS; i++)
    if (d.faults[i].sensor == ALL && d.faults[i].active(t) && !strcmp(d.faults[i].type, "dropout")) return true;
  return false;
}

int sensor_index(const char* name) {
  for (int s = 0; s <= ALL; s++) if (!strcmp(name, SENSOR_NAMES[s])) return s;
  return -1;
}

void inject_fault(Drone& d, JsonVariantConst j) {
  int s = sensor_index(j["sensor"] | "");
  const char* type = j["type"] | "";
  if (s < 0 || !*type) return;
  int slot = -1;
  for (int i = 0; i < MAX_FAULTS; i++) if (!d.faults[i].used) { slot = i; break; }
  if (slot < 0) return;
  Fault& f = d.faults[slot];
  memset(&f, 0, sizeof(f));
  f.used = true;
  f.sensor = s;
  strncpy(f.type, type, sizeof(f.type) - 1);
  f.t_start = j["t_start"].is<float>() ? j["t_start"].as<float>() : sim_t();
  f.duration = j["duration"].is<float>() && j["duration"].as<float>() > 0 ? j["duration"].as<float>() : -1.0f;
  JsonVariantConst p = j["params"];
  if ((f.has_offset = p["offset"].is<float>())) f.offset = p["offset"];
  if ((f.has_factor = p["factor"].is<float>())) f.factor = p["factor"];
  if ((f.has_sigma = p["sigma"].is<float>())) f.sigma = p["sigma"];
  if ((f.has_prob = p["prob"].is<float>())) f.prob = p["prob"];
  if ((f.has_mag = p["magnitude"].is<float>())) f.magnitude = p["magnitude"];
  const char* rate_keys[] = {"rate", "rate_m_per_s", "rate_c_per_s"};
  for (const char* k : rate_keys) if (p[k].is<float>()) { f.rate = p[k]; f.has_rate = true; }
  f.mask = s == ALL ? 0 : (!strcmp(f.type, "stuck") ? 0x7 : DEFAULT_MASK[s]);
  if (p["channels"].is<JsonArrayConst>() && s != ALL) {
    const char* names[3][3] = {{"x", "y", "alt_m"}, {"alt_m", "", ""}, {"t_max", "t_mean", ""}};
    f.mask = 0;
    for (JsonVariantConst c : p["channels"].as<JsonArrayConst>())
      for (int k = 0; k < N_CH[s]; k++) if (!strcmp(c | "", names[s][k])) f.mask |= 1 << k;
  }
  Serial.printf("%s: fault %s/%s t_start=%.1f\n", d.id, SENSOR_NAMES[s], f.type, f.t_start);
}

void clear_faults(Drone& d, const char* sensor, const char* type) {
  for (int i = 0; i < MAX_FAULTS; i++) {
    Fault& f = d.faults[i];
    if (f.used && (!sensor || f.sensor == sensor_index(sensor)) && (!type || !strcmp(f.type, type))) f.used = false;
  }
}

// ------------------------------------------------------------------ commands (§3.1)
bool valid_mode(const char* m) {
  for (const char* x : MODES) if (!strcmp(x, m)) return true;
  return false;
}

void handle_cmd(Drone& d, JsonVariantConst c) {
  const char* name = c["cmd"] | "";
  if (!strcmp(name, "set_target")) {
    d.nwp = d.iwp = 0;
    if (c["waypoints"].is<JsonArrayConst>()) {
      for (JsonVariantConst p : c["waypoints"].as<JsonArrayConst>()) {
        if (d.nwp >= MAX_WP) break;
        d.wp[d.nwp][0] = p["x"]; d.wp[d.nwp][1] = p["y"]; d.wp[d.nwp][2] = p["z"] | CRUISE_ALT_M;
        d.nwp++;
      }
    } else {
      d.wp[0][0] = c["x"]; d.wp[0][1] = c["y"]; d.wp[0][2] = c["z"] | CRUISE_ALT_M;
      d.nwp = 1;
    }
  } else if (!strcmp(name, "set_mode")) {
    const char* m = c["mode"] | "";
    if (valid_mode(m)) strncpy(d.mode, m, sizeof(d.mode) - 1);
  } else if (!strcmp(name, "return_to_base")) {
    strcpy(d.mode, "RTB");
    d.wp[0][0] = d.base_x; d.wp[0][1] = d.base_y; d.wp[0][2] = 0;
    d.nwp = 1; d.iwp = 0;
  } else if (!strcmp(name, "inject_fault")) {
    inject_fault(d, c);
  } else if (!strcmp(name, "bus_trace")) {
    bus_trace = c["on"] | true;
  } else if (!strcmp(name, "sync_time")) {
    // rounded to a telemetry period boundary, so t stays a multiple of 0.5 s
    float t = c["t"] | -1.0f;
    if (t >= 0) sync_step = lroundf(t / (DT_S * STEPS_PER_TX)) * (long)STEPS_PER_TX;
  } else if (!strcmp(name, "clear_fault")) {
    clear_faults(d, c["sensor"].is<const char*>() ? c["sensor"].as<const char*>() : nullptr,
                 c["type"].is<const char*>() ? c["type"].as<const char*>() : nullptr);
  }
}

// ------------------------------------------------------------------ sensor buses (D-71)
void trace(const char* bus, const char* fmt, ...) {
  if (!bus_trace) return;
  char buf[160];
  va_list a;
  va_start(a, fmt);
  vsnprintf(buf, sizeof buf, fmt, a);
  va_end(a);
  Serial.printf("[%s] %s\n", bus, buf);
}

void hexdump(char* out, size_t cap, const uint8_t* b, int n) {
  size_t k = 0;
  out[0] = 0;
  for (int i = 0; i < n && k + 4 <= cap; i++) k += snprintf(out + k, cap - k, i ? " %02X" : "%02X", b[i]);
}

void sim_send(const char* line) {
  Serial2.print(line);
  Serial2.print('\n');
  trace("HIL>", "%s", line);
}

// Physical model → emulated sensors: the measurement each sensor would produce ('-' on dropout).
void hil_stimulus(const float* gps, bool gps_ok, float p_pa, bool baro_ok, const float* th, bool th_ok) {
  while (Serial2.available()) Serial2.read();   // old, unsolicited sentences
  char line[96];
  if (gps_ok) snprintf(line, sizeof line, "$SIM,G,%.3f,%.3f,%.3f,%.2f,%d", gps[0], gps[1], gps[2], GPS_HDOP, GPS_SATS);
  else strcpy(line, "$SIM,G,-");
  sim_send(line);
  if (baro_ok) snprintf(line, sizeof line, "$SIM,B,%.3f", p_pa);
  else strcpy(line, "$SIM,B,-");
  sim_send(line);
  if (th_ok) snprintf(line, sizeof line, "$SIM,T,%.3f,%.3f", th[0], th[1]);
  else strcpy(line, "$SIM,T,-");
  sim_send(line);
  Serial2.flush();
}

// GPS (UART): "$PSARL,fix,x,y,alt,hdop,sats*HH"
bool gps_read(float* g, float& hdop, int& sats) {
  char line[96];
  size_t n = 0;
  unsigned long t0 = millis();
  bool complete = false;
  while (!complete && millis() - t0 < GPS_TIMEOUT_MS) {
    if (!Serial2.available()) { delay(1); continue; }
    char c = Serial2.read();
    if (c == '\n') complete = true;
    else if (c != '\r' && n < sizeof line - 1) line[n++] = c;
  }
  line[n] = 0;
  sats = 0;
  if (!complete) { bus_uart.err++; trace("UART<", "timeout"); return false; }
  char* star = strrchr(line, '*');
  uint8_t cs = 0;
  for (char* p = line + 1; star && p < star; p++) cs ^= (uint8_t)*p;
  if (strncmp(line, "$PSARL,", 7) || !star || strtoul(star + 1, nullptr, 16) != cs) {
    bus_uart.err++;
    trace("UART<", "%s  CHECKSUM/FORMAT", line);
    return false;
  }
  trace("UART<", "%s  OK", line);
  *star = 0;
  int fix = 0, s = 0;
  float x, y, alt, h;
  if (sscanf(line + 7, "%d,%f,%f,%f,%f,%d", &fix, &x, &y, &alt, &h, &s) == 6 && fix == 1) {
    g[0] = x; g[1] = y; g[2] = alt; hdop = h; sats = s;
    bus_uart.ok++;
    return true;
  }
  bus_uart.nodata++;
  return false;
}

// Barometer (I2C): pointer to STATUS, then burst read STATUS..PRESS
bool baro_read(float& p_pa) {
  Wire.beginTransmission(BARO_ADDR);
  Wire.write(BARO_REG_STATUS);
  uint8_t e = Wire.endTransmission(false);
  if (e != 0) { bus_i2c.err++; trace("I2C", "0x%02X W %02X  NACK(%u)", BARO_ADDR, BARO_REG_STATUS, e); return false; }
  uint8_t b[BARO_BURST];
  if (Wire.requestFrom(BARO_ADDR, BARO_BURST) != BARO_BURST) { bus_i2c.err++; trace("I2C", "0x%02X R  NACK", BARO_ADDR); return false; }
  for (auto& x : b) x = Wire.read();
  char hex[3 * BARO_BURST + 1];
  hexdump(hex, sizeof hex, b, BARO_BURST);
  if (!(b[0] & 0x01)) { bus_i2c.nodata++; trace("I2C", "0x%02X W %02X R %s  NO DATA", BARO_ADDR, BARO_REG_STATUS, hex); return false; }
  uint32_t q = (uint32_t)b[4] << 24 | (uint32_t)b[5] << 16 | (uint32_t)b[6] << 8 | b[7];
  p_pa = q / 256.0f;
  bus_i2c.ok++;
  trace("I2C", "0x%02X W %02X R %s  OK", BARO_ADDR, BARO_REG_STATUS, hex);
  return true;
}

uint8_t crc8(const uint8_t* d, int n) {
  uint8_t crc = 0;
  for (int i = 0; i < n; i++) {
    crc ^= d[i];
    for (int b = 0; b < 8; b++) crc = crc & 0x80 ? (uint8_t)(crc << 1 ^ 0x07) : (uint8_t)(crc << 1);
  }
  return crc;
}

int32_t be32(const uint8_t* p) { return (int32_t)((uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]); }

// Thermal sensor (SPI): READ + 10 padding bytes; response status, t_max, t_mean (m°C), CRC-8
bool thermal_read(float* th) {
  uint8_t f[TH_FRAME] = {TH_CMD_READ};
  SPI.beginTransaction(SPISettings(SPI_HZ, MSBFIRST, SPI_MODE0));
  digitalWrite(PIN_TH_CS, LOW);
  for (auto& b : f) b = SPI.transfer(b);
  digitalWrite(PIN_TH_CS, HIGH);
  SPI.endTransaction();
  char hex[3 * TH_FRAME + 1];
  hexdump(hex, sizeof hex, f, TH_FRAME);
  if (crc8(f + 1, 9) != f[10]) { bus_spi.err++; trace("SPI", "CS%d MISO %s  CRC", PIN_TH_CS, hex); return false; }
  if (f[1] != TH_STATUS_OK) { bus_spi.nodata++; trace("SPI", "CS%d MISO %s  NO DATA", PIN_TH_CS, hex); return false; }
  th[0] = be32(f + 2) / 1000.0f;
  th[1] = be32(f + 6) / 1000.0f;
  bus_spi.ok++;
  trace("SPI", "CS%d MISO %s  OK", PIN_TH_CS, hex);
  return true;
}

void sensors_begin() {
  Serial2.begin(SENSOR_BAUD, SERIAL_8N1, PIN_GPS_RX, PIN_SIM_TX);
  pinMode(PIN_TH_CS, OUTPUT);
  digitalWrite(PIN_TH_CS, HIGH);
  SPI.begin(PIN_SPI_SCK, PIN_SPI_MISO, PIN_SPI_MOSI, PIN_TH_CS);
  Wire.beginTransmission(BARO_ADDR);
  Wire.write(BARO_REG_CTRL); Wire.write(0x27);   // CTRL_MEAS: normal mode
  Wire.endTransmission();
  Wire.beginTransmission(BARO_ADDR);
  Wire.write(BARO_REG_ID);
  uint8_t id = Wire.endTransmission(false) == 0 && Wire.requestFrom(BARO_ADDR, (uint8_t)1) == 1 ? Wire.read() : 0;
  Serial.printf("baro 0x%02X: CHIP_ID 0x%02X %s\n", BARO_ADDR, id, id == BARO_ID ? "OK" : "MISSING");
}

// ------------------------------------------------------------------ MQTT (§7)
String topic(const char* drone, const char* leaf) { return String(MQTT_PREFIX) + "/drone/" + drone + "/" + leaf; }

Drone* find_drone(const char* id) {
  for (auto& d : drones) if (!strcmp(d.id, id)) return &d;
  return nullptr;
}

// Commands are applied only at a telemetry period boundary, so that `cmd_vel` in the next
// message was valid over the whole interval: the dispatcher integrates z_DR under this
// assumption, and a command applied in the middle of the interval leaves it an error of up to
// Δvz·Δt (D-75). As in drone_sim/swarm_sim.py.
const size_t MAX_PENDING_CMDS = 8;
const size_t MAX_CMD_LEN = 512;            // = the MQTT buffer (§16.1)
struct PendingCmd { size_t drone; unsigned int len; char json[MAX_CMD_LEN]; };
PendingCmd pending_cmds[MAX_PENDING_CMDS];
size_t n_pending = 0;

void defer_cmd(size_t drone, const byte* payload, unsigned int len) {
  if (len > MAX_CMD_LEN) return;
  if (n_pending == MAX_PENDING_CMDS) {     // queue full: the oldest command is dropped
    for (size_t k = 1; k < n_pending; k++) pending_cmds[k - 1] = pending_cmds[k];
    n_pending--;
  }
  PendingCmd& p = pending_cmds[n_pending++];
  p.drone = drone;
  p.len = len;
  memcpy(p.json, payload, len);
}

void apply_pending_cmds() {
  for (size_t k = 0; k < n_pending; k++) {
    JsonDocument doc;
    if (!deserializeJson(doc, pending_cmds[k].json, pending_cmds[k].len))
      handle_cmd(drones[pending_cmds[k].drone], doc.as<JsonVariantConst>());
  }
  n_pending = 0;
}

void on_message(char* t, byte* payload, unsigned int len) {
  JsonDocument doc;
  if (deserializeJson(doc, payload, len)) return;
  String tp(t), prefix(MQTT_PREFIX);
  if (tp == prefix + "/sim/victim") {
    handle_victim_cmd(doc.as<JsonVariantConst>());
    return;
  }
  if (tp == prefix + "/sim/fault") {
    Drone* d = find_drone(doc["drone_id"] | "");
    if (!d) return;
    if (!strcmp(doc["cmd"] | "", "clear_fault")) handle_cmd(*d, doc.as<JsonVariantConst>());
    else inject_fault(*d, doc.as<JsonVariantConst>());
    return;
  }
  for (size_t i = 0; i < N_DRONES; i++) {
    Drone& d = drones[i];
    if (tp == topic(d.id, "cmd")) { defer_cmd(i, payload, len); return; }
    if (tp == prefix + "/fdi/" + d.id + "/state") {
      for (int k = 0; k < 4; k++) strncpy(d.fdi[k], doc[FDI_SENSORS[k]]["status"] | "OK", sizeof(d.fdi[k]) - 1);
      return;
    }
  }
}

void mqtt_connect() {
  String client_id = String("sar-") + DRONE_IDS[0] + "-" + String((uint32_t)ESP.getEfuseMac(), HEX);
  // Last Will only for the first drone (a connection has a single will), DECISIONS D-55.
  if (!mqtt.connect(client_id.c_str(), nullptr, nullptr, topic(drones[0].id, "status").c_str(), 1, true, "offline"))
    return;
  for (auto& d : drones) {
    mqtt.publish(topic(d.id, "status").c_str(), "online", true);
    mqtt.subscribe(topic(d.id, "cmd").c_str(), 1);
    mqtt.subscribe((String(MQTT_PREFIX) + "/fdi/" + d.id + "/state").c_str(), 0);
  }
  mqtt.subscribe((String(MQTT_PREFIX) + "/sim/fault").c_str(), 1);
  mqtt.subscribe((String(MQTT_PREFIX) + "/sim/victim").c_str(), 1);
  Serial.println("MQTT connected");
}

float r3(float v) { return roundf(v * 1000.0f) / 1000.0f; }

void publish_telemetry(Drone& d, float t) {
  float gps[3] = {d.x + GPS_SIGMA_M * d.rng_sensor.normal(), d.y + GPS_SIGMA_M * d.rng_sensor.normal(),
                  d.z + GPS_SIGMA_ALT_M * d.rng_sensor.normal()};
  float p_true = pressure_from_alt(d.z, base_pressure(t));
  float baro[1] = {alt_from_pressure(p_true, P0_HPA) + BARO_SIGMA_M * d.rng_sensor.normal()};
  float th[2];
  thermal_view(d.x, d.y, th[0], th[1]);
  th[0] += THERMAL_SIGMA_C * d.rng_sensor.normal();
  th[1] += THERMAL_SIGMA_C * d.rng_sensor.normal();
  bool gps_ok = apply_faults(d, GPS, gps, t);
  bool baro_ok = apply_faults(d, BARO, baro, t);
  bool th_ok = apply_faults(d, THERMAL, th, t);
  float hdop = GPS_HDOP;
  int sats = GPS_SATS;
  float p_hpa = pressure_from_alt(baro[0], P0_HPA);
  if (&d == &drones[0]) {
    if (baro_ok) p_hpa = pressure_from_alt(baro[0] + pot_anomaly_m, P0_HPA);   // manual anomaly (potentiometer)
    // the first drone has physical sensors: the model stimulates them, the firmware reads them over the buses
    hil_stimulus(gps, gps_ok, p_hpa * 100.0f, baro_ok, th, th_ok);
    gps_ok = gps_read(gps, hdop, sats);
    float p_pa;
    if ((baro_ok = baro_read(p_pa))) {
      p_hpa = p_pa / 100.0f;
      baro[0] = alt_from_pressure(p_hpa, P0_HPA);
    }
    th_ok = thermal_read(th);
  }
  d.seq++;                                  // increments even without a connection ⇒ the dispatcher sees the gap
  if (message_dropped(d, t) || !mqtt.connected()) return;

  JsonDocument doc;
  doc["drone_id"] = d.id;
  doc["t"] = r3(t);
  doc["seq"] = d.seq;
  JsonObject g = doc["gps"].to<JsonObject>();
  if (gps_ok) { g["x"] = r3(gps[0]); g["y"] = r3(gps[1]); g["alt_m"] = r3(gps[2]); g["hdop"] = hdop; g["sats"] = sats; }
  else { g["x"] = nullptr; g["y"] = nullptr; g["alt_m"] = nullptr; g["hdop"] = nullptr; g["sats"] = 0; }
  JsonObject b = doc["baro"].to<JsonObject>();
  if (baro_ok) { b["pressure_hpa"] = r3(p_hpa); b["alt_m"] = r3(baro[0]); }
  else { b["pressure_hpa"] = nullptr; b["alt_m"] = nullptr; }
  JsonObject h = doc["thermal"].to<JsonObject>();
  if (th_ok) { h["t_max"] = r3(th[0]); h["t_mean"] = r3(th[1]); }
  else { h["t_max"] = nullptr; h["t_mean"] = nullptr; }
  JsonObject v = doc["cmd_vel"].to<JsonObject>();
  v["vx"] = r3(d.cvx); v["vy"] = r3(d.cvy); v["vz"] = r3(d.cvz);
  doc["mode"] = d.mode;
  doc["battery_pct"] = roundf(d.battery * 10.0f) / 10.0f;

  char buf[MQTT_BUFFER];
  size_t n = serializeJson(doc, buf, sizeof(buf));
  mqtt.publish(topic(d.id, "telemetry").c_str(), (const uint8_t*)buf, n, false);
}

void publish_bus_stats(Drone& d, float t) {
  JsonDocument doc;
  doc["drone_id"] = d.id;
  doc["t"] = r3(t);
  const char* names[] = {"uart", "i2c", "spi"};
  BusStats* stats[] = {&bus_uart, &bus_i2c, &bus_spi};
  for (int i = 0; i < 3; i++) {
    JsonObject o = doc[names[i]].to<JsonObject>();
    o["ok"] = stats[i]->ok; o["nodata"] = stats[i]->nodata; o["err"] = stats[i]->err;
  }
  doc["trace"] = bus_trace;
  char buf[MQTT_BUFFER];
  size_t n = serializeJson(doc, buf, sizeof(buf));
  mqtt.publish(topic(d.id, "bus").c_str(), (const uint8_t*)buf, n, false);
}

// ------------------------------------------------------------------ peripherals
void read_peripherals() {
  float pot = analogRead(PIN_POT) / (float)ADC_MAX;
  pot_anomaly_m = pot > POT_ANOMALY_THRESHOLD ? pot * POT_ANOMALY_MAX_M : 0.0f;

  digitalWrite(PIN_TRIG, LOW); delayMicroseconds(2);
  digitalWrite(PIN_TRIG, HIGH); delayMicroseconds(10);
  digitalWrite(PIN_TRIG, LOW);
  unsigned long us = pulseIn(PIN_ECHO, HIGH, SONAR_TIMEOUT_US);
  sonar_m = us ? us / 5820.0f : -1.0f;      // 58.2 µs/cm round trip

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);                          // ACCEL_XOUT_H
  if (Wire.endTransmission(false) == 0 && Wire.requestFrom(MPU_ADDR, (uint8_t)6) == 6) {
    int16_t ax = Wire.read() << 8 | Wire.read();
    int16_t ay = Wire.read() << 8 | Wire.read();
    int16_t az = Wire.read() << 8 | Wire.read();
    accel_g = sqrtf((float)ax * ax + (float)ay * ay + (float)az * az) / 16384.0f;
  }
}

int fdi_level(const char* s) {
  if (!strcmp(s, "FAULTY")) return 2;
  if (!strcmp(s, "SUSPECT") || !strcmp(s, "RECOVERING")) return 1;
  return 0;
}

void update_display() {
  Drone& d = drones[0];
  int worst = 0;
  for (int k = 0; k < 4; k++) worst = max(worst, fdi_level(d.fdi[k]));
  digitalWrite(PIN_LED_OK, worst == 0);
  digitalWrite(PIN_LED_SUSPECT, worst == 1);
  digitalWrite(PIN_LED_FAULTY, worst == 2);

  oled.clearDisplay();
  oled.setCursor(0, 0);
  oled.printf("%s %s t=%.0f\n", d.id, d.mode, sim_t());
  oled.printf("x%.0f y%.0f z%.1f\n", d.x, d.y, d.z);
  oled.printf("G:%.4s B:%.4s\n", d.fdi[0], d.fdi[1]);
  oled.printf("T:%.4s L:%.4s\n", d.fdi[2], d.fdi[3]);
  oled.printf("bat %.0f%% %s\n", d.battery, mqtt.connected() ? "MQTT" : "----");
  oled.printf("sonar %.2fm a=%.2fg\n", sonar_m, accel_g);
  oled.printf("err U%lu I%lu S%lu\n", (unsigned long)bus_uart.err, (unsigned long)bus_i2c.err, (unsigned long)bus_spi.err);
  if (pot_anomaly_m > 0) oled.printf("POT baro +%.1fm\n", pot_anomaly_m);
  oled.display();
}

// ------------------------------------------------------------------ Arduino
void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED_OK, OUTPUT);
  pinMode(PIN_LED_SUSPECT, OUTPUT);
  pinMode(PIN_LED_FAULTY, OUTPUT);
  pinMode(PIN_TRIG, OUTPUT);
  pinMode(PIN_ECHO, INPUT);
  Wire.begin();
  Wire.setClock(400000);                    // fast-mode: an OLED frame (1 KB) blocks ~25 ms, not ~95 ms
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B); Wire.write(0);          // PWR_MGMT_1: wake up
  Wire.endTransmission();
  if (oled.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR)) {
    oled.setTextSize(1);
    oled.setTextColor(SSD1306_WHITE);
  }
  sensors_begin();
  for (int i = 0; i < N_DRONES; i++) drone_init(drones[i], i);

  WiFi.begin(WIFI_SSID, "", 6);
  while (WiFi.status() != WL_CONNECTED) delay(100);
  Serial.println("WiFi connected");
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setBufferSize(512);                  // §16.1: mandatory, JSON payload > 256 B
  mqtt.setKeepAlive(MQTT_KEEPALIVE_S);
  mqtt.setCallback(on_message);
  t0_ms = millis();
}

void loop() {
  unsigned long now = millis();
  if (!mqtt.connected() && (last_reconnect_ms == 0 || now - last_reconnect_ms >= RECONNECT_MS)) {
    last_reconnect_ms = now ? now : 1;
    mqtt_connect();
  }
  mqtt.loop();
  // the simulation clock follows millis() in whole DT steps (real time, §16.5)
  while ((now - t0_ms) >= (sim_step + 1) * DT_MS) {
    if (sim_step % STEPS_PER_TX == 0) apply_pending_cmds();   // telemetry period boundary
    sim_step++;
    for (auto& d : drones) drone_step(d, DT_S);
    if (sim_step % STEPS_PER_TX == 0)
      for (auto& d : drones) publish_telemetry(d, sim_t());
    if (sim_step % STEPS_PER_BUS_REPORT == 0 && mqtt.connected()) publish_bus_stats(drones[0], sim_t());
  }
  if (sync_step >= 0) {                      // sync_time: the mission clock jumps to the swarm's (D-85)
    Serial.printf("clock: t=%.1f -> %.1f\n", sim_t(), sync_step * DT_S);
    sim_step = (unsigned long)sync_step;
    t0_ms = millis() - sim_step * DT_MS;     // modulo 2^32 arithmetic: correct even if t > millis()
    sync_step = -1;
  }
  if (now - last_display_ms >= (unsigned long)(DISPLAY_PERIOD_S * 1000)) {
    last_display_ms = now;
    read_peripherals();
    update_display();
  }
  // The processor sleeps until the next step. Without this, the loop spins idle and Wokwi
  // simulates each of its instructions: the board ran at ~0.27× real time. With delay(),
  // FreeRTOS goes idle, and the simulator skips the dead time (D-84). The pause is at most
  // 10 ms, so that mqtt.loop() picks up commands in time.
  long wait = (long)(t0_ms + (sim_step + 1) * DT_MS - millis());
  if (wait > 0) delay(wait < 10 ? wait : 10);
}
