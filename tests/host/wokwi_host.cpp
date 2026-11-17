// Native implementation (for tests) of the subset of the Wokwi chip API used by wokwi/chips/.
// A chip's pins are the ESP32 GPIOs that diagram.json wires it to; the buses work at the
// byte level: I2C (connect/write/read/disconnect), UART (rx_data/uart_write), SPI (spi_start + CS).
#include <deque>
#include <map>
#include <string>
#include <vector>
#include "wokwi_bus.h"
#define timer_t wokwi_timer_t
#define __wokwi_api_version_1 host_wokwi_api_version_1
#include "wokwi-api.h"

namespace {
const int N_GPIO = 64;
struct Watch { pin_t pin; pin_watch_config_t cfg; };
struct Spi { spi_config_t cfg; uint8_t* buf; uint32_t count, idx; };

std::map<std::string, int> g_pinmap;
std::vector<Watch> g_watches;
std::vector<i2c_config_t> g_i2c;
std::vector<uart_config_t> g_uart;
std::vector<Spi> g_spi;
std::deque<uint8_t> g_rx[N_GPIO];
int g_level[N_GPIO];

bool valid(int gpio) { return gpio >= 0 && gpio < N_GPIO; }
}  // namespace

extern "C" {
pin_t pin_init(const char* name, uint32_t) {
  auto it = g_pinmap.find(name);
  return it == g_pinmap.end() ? NO_PIN : it->second;
}
uint32_t pin_read(pin_t pin) { return valid(pin) ? g_level[pin] : 0; }
void pin_write(pin_t, uint32_t) {}
void pin_mode(pin_t, uint32_t) {}
bool pin_watch(pin_t pin, const pin_watch_config_t* cfg) {
  if (!valid(pin)) return false;
  g_watches.push_back({pin, *cfg});
  return true;
}
void pin_watch_stop(pin_t pin) {
  for (size_t i = 0; i < g_watches.size(); i++)
    if (g_watches[i].pin == pin) g_watches.erase(g_watches.begin() + i--);
}
i2c_dev_t i2c_init(const i2c_config_t* cfg) {
  g_i2c.push_back(*cfg);
  return g_i2c.size() - 1;
}
uart_dev_t uart_init(const uart_config_t* cfg) {
  g_uart.push_back(*cfg);
  return g_uart.size() - 1;
}
bool uart_write(uart_dev_t dev, uint8_t* buffer, uint32_t count) {
  const uart_config_t& c = g_uart[dev];
  if (!valid(c.tx)) return false;
  g_rx[c.tx].insert(g_rx[c.tx].end(), buffer, buffer + count);
  if (c.write_done) c.write_done(c.user_data);
  return true;
}
spi_dev_t spi_init(const spi_config_t* cfg) {
  g_spi.push_back({*cfg, nullptr, 0, 0});
  return g_spi.size() - 1;
}
void spi_start(const spi_dev_t dev, uint8_t* buffer, uint32_t count) {
  g_spi[dev].buf = buffer;
  g_spi[dev].count = count;
  g_spi[dev].idx = 0;
}
void spi_stop(const spi_dev_t dev) { g_spi[dev].buf = nullptr; }
}

void host_attach_chip(const std::map<std::string, int>& pins, void (*init)(void)) {
  g_pinmap = pins;
  init();
  g_pinmap.clear();
}

void host_gpio_write(int gpio, int value) {
  if (!valid(gpio) || g_level[gpio] == value) return;
  g_level[gpio] = value;
  uint32_t edge = value ? RISING : FALLING;
  for (const Watch& w : g_watches)
    if (w.pin == gpio && (w.cfg.edge & edge)) w.cfg.pin_change(w.cfg.user_data, gpio, value);
}

static const i2c_config_t* i2c_find(uint8_t addr) {
  for (const auto& c : g_i2c)
    if (c.address == addr) return &c;
  return nullptr;
}

int host_i2c_write(uint8_t addr, const uint8_t* data, size_t n, bool stop) {
  const i2c_config_t* c = i2c_find(addr);
  if (!c) return -1;
  if (!c->connect(c->user_data, addr, false)) return 2;
  for (size_t i = 0; i < n; i++)
    if (!c->write(c->user_data, data[i])) {
      c->disconnect(c->user_data);
      return 3;
    }
  if (stop) c->disconnect(c->user_data);
  return 0;
}

int host_i2c_read(uint8_t addr, uint8_t* data, size_t n) {
  const i2c_config_t* c = i2c_find(addr);
  if (!c) return -1;
  if (!c->connect(c->user_data, addr, true)) return 0;
  for (size_t i = 0; i < n; i++) data[i] = c->read(c->user_data);
  c->disconnect(c->user_data);
  return (int)n;
}

void host_uart_send(int tx_gpio, uint8_t b) {
  for (const auto& c : g_uart)
    if (c.rx == tx_gpio && c.rx_data) c.rx_data(c.user_data, b);
}

int host_uart_available(int rx_gpio) { return valid(rx_gpio) ? (int)g_rx[rx_gpio].size() : 0; }

int host_uart_read(int rx_gpio) {
  if (!host_uart_available(rx_gpio)) return -1;
  int b = g_rx[rx_gpio].front();
  g_rx[rx_gpio].pop_front();
  return b;
}

uint8_t host_spi_transfer(int sck_gpio, uint8_t mosi) {
  uint8_t miso = 0xFF;                     // undriven MISO (pull-up)
  for (Spi& s : g_spi) {
    if (s.cfg.sck != sck_gpio || !s.buf) continue;
    miso = s.buf[s.idx];
    s.buf[s.idx++] = mosi;
    if (s.idx == s.count) {
      uint8_t* b = s.buf;
      s.buf = nullptr;
      if (s.cfg.done) s.cfg.done(s.cfg.user_data, b, s.count);
    }
  }
  return miso;
}
