// Runs wokwi/sketch.ino natively, with the chips from wokwi/chips/ wired via wokwi_host.cpp.
// Arguments: one per chip, "gps:SIM=17,TX=16" (chip pin = the ESP32 GPIO from diagram.json).
// Commands on stdin (one per line):
//   THERMAL x y          → "t_max t_mean"
//   PRESSURE t           → the base pressure
//   ADC v                → the potentiometer value (0..4095)
//   MSG topic json       → MQTT message delivered to the callback
//   RUN s                → advances s seconds (loop() every 10 ms) and prints "PUB topic payload"
//   STATE                → "x y z mode" for the first drone (the simulated ground truth)
#include <iostream>
#include <sstream>
#include "Arduino.h"
#include "WiFi.h"
#include "PubSubClient.h"
#include "Wire.h"
#include "Adafruit_SSD1306.h"
#include "SPI.h"

unsigned long g_millis = 0;
int g_pins[64];
int g_adc = 0;
std::vector<Published> g_published;
WiFiClass WiFi;
TwoWire Wire;
SPIClass SPI;
HardwareSerial Serial2;
SerialStub Serial;
EspStub ESP;

#include "sketch.ino"

extern "C" void gps_chip_init(void);
extern "C" void baro_chip_init(void);
extern "C" void thermal_chip_init(void);

int main(int argc, char** argv) {
  const std::map<std::string, void (*)(void)> chips = {
      {"gps", gps_chip_init}, {"baro", baro_chip_init}, {"thermal", thermal_chip_init}};
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i], name = a.substr(0, a.find(':')), item;
    std::map<std::string, int> pins;
    std::istringstream in(a.substr(a.find(':') + 1));
    while (std::getline(in, item, ','))
      pins[item.substr(0, item.find('='))] = std::stoi(item.substr(item.find('=') + 1));
    host_attach_chip(pins, chips.at(name));
  }
  setup();
  std::string line;
  size_t printed = 0;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string cmd;
    in >> cmd;
    if (cmd == "THERMAL") {
      float x, y, a, b; in >> x >> y; thermal_view(x, y, a, b);
      printf("%.6f %.6f\n", a, b);
    } else if (cmd == "PRESSURE") {
      float t; in >> t; printf("%.6f\n", base_pressure(t));
    } else if (cmd == "ADC") {
      in >> g_adc;
    } else if (cmd == "MSG") {
      std::string topic, json; in >> topic; std::getline(in, json);
      json.erase(0, json.find_first_not_of(' '));
      on_message((char*)topic.c_str(), (byte*)json.data(), json.size());
    } else if (cmd == "RUN") {
      float s; in >> s;
      unsigned long end = g_millis + (unsigned long)(s * 1000 + 0.5f);   // 2.1f·1000 = 2099.99…
      // loop() advances its own clock when it sleeps (delay until the next step, D-84);
      // if it doesn't sleep, 10 ms pass. The end of the interval is included, so the step at `end` runs.
      while (g_millis <= end) {
        unsigned long before = g_millis;
        loop();
        if (g_millis == before) g_millis += 10;
      }
      for (; printed < g_published.size(); printed++)
        printf("PUB %s %s\n", g_published[printed].topic.c_str(), g_published[printed].payload.c_str());
    } else if (cmd == "CLOCK") {
      printf("%lu %lu %lu\n", g_millis, sim_step, t0_ms);
    } else if (cmd == "STATE") {
      printf("%.4f %.4f %.4f %s\n", drones[0].x, drones[0].y, drones[0].z, drones[0].mode);
    }
    fflush(stdout);
  }
  return 0;
}
