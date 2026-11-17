// Wokwi chip: emulated thermal sensor, SPI interface (mode 0, MSB first, CS active low).
//
// 11-byte frame, full-duplex:
//   MOSI: 0x01 (READ), then 10 padding bytes
//   MISO: [0] padding, [1] status (0xA5 = valid measurement, 0x00 = no data),
//         [2..5] t_max, [6..9] t_mean (big-endian int32, m°C), [10] CRC-8 (poly 0x07) over [1..9]
//
// The SIM pin receives the HIL stimulus from the physical model:
//   "$SIM,T,<t_max>,<t_mean>\n"   the measured temperatures in °C (noise and faults applied by the model)
//   "$SIM,T,-\n"                  dropout: status 0x00
#include "wokwi-api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FRAME_LEN 11
#define STATUS_OK 0xA5
#define LINE_LEN 96

typedef struct {
  spi_dev_t spi;
  pin_t cs;
  uint8_t frame[FRAME_LEN];
  bool valid;
  int32_t t_max_mc, t_mean_mc;
  char line[LINE_LEN];
  uint32_t len;
} chip_state_t;

static uint8_t crc8(const uint8_t *data, int n) {
  uint8_t crc = 0;
  for (int i = 0; i < n; i++) {
    crc ^= data[i];
    for (int b = 0; b < 8; b++) crc = (crc & 0x80) ? (uint8_t)((crc << 1) ^ 0x07) : (uint8_t)(crc << 1);
  }
  return crc;
}

static int32_t to_mc(double c) { return (int32_t)(c * 1000.0 + (c >= 0 ? 0.5 : -0.5)); }

static void put32(uint8_t *p, int32_t v) {
  for (int i = 0; i < 4; i++) p[i] = (uint8_t)((uint32_t)v >> (24 - 8 * i));
}

static void on_stimulus(chip_state_t *chip, const char *body) {
  if (body[0] == '-') {
    chip->valid = false;
    return;
  }
  char *end;
  chip->t_max_mc = to_mc(strtod(body, &end));
  chip->t_mean_mc = to_mc(*end == ',' ? strtod(end + 1, NULL) : 0.0);
  chip->valid = true;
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
  if (strncmp(chip->line, "$SIM,T,", 7) == 0) on_stimulus(chip, chip->line + 7);
}

static void on_cs_change(void *user_data, pin_t pin, uint32_t value) {
  chip_state_t *chip = (chip_state_t *)user_data;
  (void)pin;
  if (value == LOW) {
    memset(chip->frame, 0, FRAME_LEN);
    chip->frame[0] = 0xFF;
    if (chip->valid) {
      chip->frame[1] = STATUS_OK;
      put32(chip->frame + 2, chip->t_max_mc);
      put32(chip->frame + 6, chip->t_mean_mc);
    }
    chip->frame[10] = crc8(chip->frame + 1, 9);
    spi_start(chip->spi, chip->frame, FRAME_LEN);
  } else {
    spi_stop(chip->spi);
  }
}

static void on_spi_done(void *user_data, uint8_t *buffer, uint32_t count) {
  (void)user_data; (void)buffer; (void)count;   // the command (MOSI) does not change the response
}

void chip_init(void) {
  chip_state_t *chip = (chip_state_t *)calloc(1, sizeof(chip_state_t));

  spi_config_t spi;
  memset(&spi, 0, sizeof spi);
  spi.user_data = chip;
  spi.sck = pin_init("SCK", INPUT);
  spi.mosi = pin_init("MOSI", INPUT);
  spi.miso = pin_init("MISO", INPUT);
  spi.mode = 0;
  spi.done = on_spi_done;
  chip->spi = spi_init(&spi);

  chip->cs = pin_init("CS", INPUT_PULLUP);
  pin_watch_config_t watch;
  memset(&watch, 0, sizeof watch);
  watch.user_data = chip;
  watch.edge = BOTH;
  watch.pin_change = on_cs_change;
  pin_watch(chip->cs, &watch);

  uart_config_t uart;
  memset(&uart, 0, sizeof uart);
  uart.user_data = chip;
  uart.rx = pin_init("SIM", INPUT);
  uart.tx = NO_PIN;
  uart.baud_rate = 115200;
  uart.rx_data = on_rx;
  uart_init(&uart);
}
