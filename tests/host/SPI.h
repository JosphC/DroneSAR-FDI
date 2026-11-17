#pragma once
#include "Arduino.h"
#include "wokwi_bus.h"
#define MSBFIRST 1
#define SPI_MODE0 0
struct SPISettings {
  SPISettings(uint32_t, uint8_t, uint8_t) {}
};
struct SPIClass {
  int sck = -1;
  void begin(int s, int, int, int) { sck = s; }
  void beginTransaction(const SPISettings&) {}
  uint8_t transfer(uint8_t b) { return host_spi_transfer(sck, b); }
  void endTransaction() {}
};
extern SPIClass SPI;
