#pragma once
#include "Arduino.h"
#include "wokwi_bus.h"
// Addresses with a chip (the barometer) go through wokwi_host.cpp; the rest (MPU6050, OLED) respond as before.
struct TwoWire {
  uint8_t addr = 0, tx[32], rx[32];
  size_t ntx = 0, nrx = 0, idx = 0;
  void begin() {}
  void setClock(uint32_t) {}
  void beginTransmission(uint8_t a) { addr = a; ntx = 0; }
  size_t write(uint8_t b) { if (ntx < sizeof tx) tx[ntx++] = b; return 1; }
  uint8_t endTransmission(bool stop = true) {
    int r = host_i2c_write(addr, tx, ntx, stop);
    return r < 0 ? 0 : (uint8_t)r;
  }
  uint8_t requestFrom(uint8_t a, uint8_t n) {
    static const uint8_t mpu[6] = {0, 0, 0, 0, 0x40, 0};   // 1 g on z
    idx = 0;
    int r = host_i2c_read(a, rx, n);
    if (r < 0) for (r = 0; r < n; r++) rx[r] = mpu[r % 6];
    return nrx = r;
  }
  int read() { return idx < nrx ? rx[idx++] : -1; }
};
extern TwoWire Wire;
