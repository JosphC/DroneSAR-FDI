// Wokwi chip: emulated GPS receiver, UART interface (115200 8N1).
//
// The SIM pin receives the HIL stimulus from the physical model (the line shared by all sensors):
//   "$SIM,G,x,y,alt,hdop,sats\n"   the measured position (noise and faults applied by the model)
//   "$SIM,G,-\n"                   dropout: the receiver loses its fix
// On TX it responds with a proprietary NMEA sentence (the P prefix is reserved by NMEA 0183):
//   "$PSARL,1,x,y,alt,hdop,sats*HH\r\n"   valid fix, local coordinates in meters
//   "$PSARL,0,,,,,0*HH\r\n"               no fix
// HH = XOR of the characters between '$' and '*', in hex, as in any NMEA sentence.
#include "wokwi-api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LINE_LEN 96

typedef struct {
  uart_dev_t uart;
  char line[LINE_LEN];
  uint32_t len;
  char out[LINE_LEN + 16];
  bool busy;
} chip_state_t;

static void on_sentence(chip_state_t *chip, const char *body) {
  char payload[LINE_LEN];
  if (body[0] == '-') snprintf(payload, sizeof payload, "PSARL,0,,,,,0");
  else snprintf(payload, sizeof payload, "PSARL,1,%s", body);
  uint8_t cs = 0;
  for (const char *p = payload; *p; p++) cs ^= (uint8_t)*p;
  int n = snprintf(chip->out, sizeof chip->out, "$%s*%02X\r\n", payload, cs);
  chip->busy = true;                       // write_done releases it
  if (!uart_write(chip->uart, (uint8_t *)chip->out, (uint32_t)n)) chip->busy = false;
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
  if (strncmp(chip->line, "$SIM,G,", 7) == 0 && !chip->busy) on_sentence(chip, chip->line + 7);
}

static void on_write_done(void *user_data) { ((chip_state_t *)user_data)->busy = false; }

void chip_init(void) {
  chip_state_t *chip = (chip_state_t *)calloc(1, sizeof(chip_state_t));
  uart_config_t cfg;
  memset(&cfg, 0, sizeof cfg);
  cfg.user_data = chip;
  cfg.rx = pin_init("SIM", INPUT);
  cfg.tx = pin_init("TX", INPUT_PULLUP);
  cfg.baud_rate = 115200;
  cfg.rx_data = on_rx;
  cfg.write_done = on_write_done;
  chip->uart = uart_init(&cfg);
}
