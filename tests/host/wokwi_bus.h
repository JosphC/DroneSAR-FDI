// Natively simulated buses between the Arduino stubs (Wire, SPI, Serial2, digitalWrite) and the chips
// in wokwi/chips/, run via the host implementation of the Wokwi API (wokwi_host.cpp).
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

// Runs a chip's chip_init(); pins: chip pin name → ESP32 GPIO (from diagram.json).
void host_attach_chip(const std::map<std::string, int>& pins, void (*init)(void));
void host_gpio_write(int gpio, int value);
// 0 = ACK, 2 = NACK on address, 3 = NACK on data, -1 = no chip at address
int host_i2c_write(uint8_t addr, const uint8_t* data, size_t n, bool stop);
// number of bytes read (0 = NACK), -1 = no chip at address
int host_i2c_read(uint8_t addr, uint8_t* data, size_t n);
void host_uart_send(int tx_gpio, uint8_t b);
int host_uart_available(int rx_gpio);
int host_uart_read(int rx_gpio);
uint8_t host_spi_transfer(int sck_gpio, uint8_t mosi);
