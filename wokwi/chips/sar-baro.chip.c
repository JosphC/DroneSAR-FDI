// Wokwi chip: emulated barometer, I2C interface at address 0x76 (BMP280-style register map).
//
//   0xD0        CHIP_ID   = 0x58
//   0xF3        STATUS    bit0 = a measurement is available
//   0xF4        CTRL_MEAS written by the firmware (only stored)
//   0xF7..0xFA  PRESS     pressure in Pa × 256, big-endian uint32
// The first write after addressing sets the register pointer; reads increment it.
//
// The SIM pin receives the HIL stimulus from the physical model:
//   "$SIM,B,<pressure Pa>\n"   the measured pressure (noise and faults applied by the model)
//   "$SIM,B,-\n"               dropout: the sensor no longer responds on the bus (NACK on address)
#include "wokwi-api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ADDRESS 0x76
#define REG_ID 0xD0
#define REG_STATUS 0xF3
#define REG_PRESS 0xF7
#define LINE_LEN 96

typedef struct {
  uint8_t regs[256];
  uint8_t ptr;
  bool expect_ptr;
  bool silent;
  char line[LINE_LEN];
  uint32_t len;
} chip_state_t;

static void on_stimulus(chip_state_t *chip, const char *body) {
  if (body[0] == '-') {
    chip->silent = true;
    chip->regs[REG_STATUS] = 0;
    return;
  }
  uint32_t q = (uint32_t)(strtod(body, NULL) * 256.0 + 0.5);
  for (int i = 0; i < 4; i++) chip->regs[REG_PRESS + i] = (uint8_t)(q >> (24 - 8 * i));
  chip->regs[REG_STATUS] = 0x01;
  chip->silent = false;
}

static void on_rx(void *user_data, uint8_t byte) {
  chip_state_t *chip = (chip_state_t *)user_data;
  if (byte == '\r') return;
  if (byte != '\n') {
    if (chip->len < LINE_LEN - 1) chip->line[chip->len++] = (char)byte;
    return;
  }
  chip->line[chip->len] = 0;
  chip->len = 0;
  if (strncmp(chip->line, "$SIM,B,", 7) == 0) on_stimulus(chip, chip->line + 7);
}

static bool on_connect(void *user_data, uint32_t address, bool read) {
  chip_state_t *chip = (chip_state_t *)user_data;
  (void)address;
  if (chip->silent) return false;          // NACK
  chip->expect_ptr = !read;
  return true;
}

static uint8_t on_read(void *user_data) {
  chip_state_t *chip = (chip_state_t *)user_data;
  return chip->regs[chip->ptr++];
}

static bool on_write(void *user_data, uint8_t data) {
  chip_state_t *chip = (chip_state_t *)user_data;
  if (chip->expect_ptr) {
    chip->ptr = data;
    chip->expect_ptr = false;
  } else {
    chip->regs[chip->ptr++] = data;
  }
  return true;
}

static void on_disconnect(void *user_data) { (void)user_data; }

void chip_init(void) {
  chip_state_t *chip = (chip_state_t *)calloc(1, sizeof(chip_state_t));
  chip->regs[REG_ID] = 0x58;

  i2c_config_t i2c;
  memset(&i2c, 0, sizeof i2c);
  i2c.user_data = chip;
  i2c.address = ADDRESS;
  i2c.scl = pin_init("SCL", INPUT);
  i2c.sda = pin_init("SDA", INPUT);
  i2c.connect = on_connect;
  i2c.read = on_read;
  i2c.write = on_write;
  i2c.disconnect = on_disconnect;
  i2c_init(&i2c);

  uart_config_t uart;
  memset(&uart, 0, sizeof uart);
  uart.user_data = chip;
  uart.rx = pin_init("SIM", INPUT);
  uart.tx = NO_PIN;
  uart.baud_rate = 115200;
  uart.rx_data = on_rx;
  uart_init(&uart);
}
