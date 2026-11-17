// Minimal Arduino stubs to compile wokwi/sketch.ino natively (tests/test_wokwi_firmware.py).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include "wokwi_bus.h"

typedef uint8_t byte;
#ifndef PI
#define PI 3.14159265358979f
#endif
#define HIGH 1
#define LOW 0
#define OUTPUT 1
#define INPUT 0
#define HEX 16
#define SERIAL_8N1 0x800001c

extern unsigned long g_millis;
extern int g_pins[64];
extern int g_adc;
inline unsigned long millis() { return g_millis; }
inline void delay(unsigned long ms) { g_millis += ms; }
inline void delayMicroseconds(unsigned) {}
inline void pinMode(int, int) {}
inline void digitalWrite(int p, int v) { g_pins[p] = v; host_gpio_write(p, v); }
inline int analogRead(int) { return g_adc; }
inline unsigned long pulseIn(int, int, unsigned long) { return 6984; }   // ≈ 1.2 m
template <class A, class B> A max(A a, B b) { return a > (A)b ? a : (A)b; }

class String {
  std::string s;
 public:
  String() {}
  String(const char* c) : s(c ? c : "") {}
  String(const std::string& x) : s(x) {}
  String(uint32_t v, int base) { char b[16]; snprintf(b, sizeof b, base == 16 ? "%x" : "%u", v); s = b; }
  const char* c_str() const { return s.c_str(); }
  friend String operator+(const String& a, const String& b) { return String(a.s + b.s); }
  friend String operator+(const String& a, const char* b) { return String(a.s + b); }
  bool operator==(const String& o) const { return s == o.s; }
};

struct SerialStub {
  void begin(int) {}
  void println(const char*) {}
  int printf(const char* fmt, ...) { va_list a; va_start(a, fmt); int n = vfprintf(stderr, fmt, a); va_end(a); return n; }
};
extern SerialStub Serial;
// UART to the chips: bytes sent on tx reach the chips wired to that GPIO, received ones arrive on rx.
struct HardwareSerial {
  int rx = -1, tx = -1;
  void begin(unsigned long, uint32_t, int r, int t) { rx = r; tx = t; }
  size_t write(uint8_t b) { host_uart_send(tx, b); return 1; }
  size_t print(const char* s) { size_t n = 0; while (*s) n += write((uint8_t)*s++); return n; }
  size_t print(char c) { return write((uint8_t)c); }
  int available() { return host_uart_available(rx); }
  int read() { return host_uart_read(rx); }
  void flush() {}
};
extern HardwareSerial Serial2;
struct EspStub { uint64_t getEfuseMac() { return 0xC0FFEE; } };
extern EspStub ESP;
