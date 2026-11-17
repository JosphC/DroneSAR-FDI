#pragma once
#include "Wire.h"
#define SSD1306_SWITCHCAPVCC 2
#define SSD1306_WHITE 1
class Adafruit_SSD1306 {
 public:
  Adafruit_SSD1306(int, int, TwoWire*, int) {}
  bool begin(int, uint8_t) { return true; }
  void setTextSize(int) {}
  void setTextColor(int) {}
  void clearDisplay() {}
  void setCursor(int, int) {}
  int printf(const char*, ...) { return 0; }
  void display() {}
};
