#pragma once
#include <vector>
#include "Arduino.h"
#include "WiFi.h"
struct Published { std::string topic, payload; bool retain; };
extern std::vector<Published> g_published;
class PubSubClient {
 public:
  typedef void (*Callback)(char*, uint8_t*, unsigned int);
  Callback cb = nullptr;
  uint16_t buffer_size = 256;              // the real library's default
  bool conn = false;
  explicit PubSubClient(WiFiClient&) {}
  void setServer(const char*, int) {}
  void setBufferSize(uint16_t n) { buffer_size = n; }
  void setKeepAlive(int) {}
  void setCallback(Callback c) { cb = c; }
  bool connect(const char*, const char*, const char*, const char*, int, bool, const char*) { return conn = true; }
  bool connected() { return conn; }
  bool loop() { return true; }
  bool subscribe(const char*, int = 0) { return true; }
  bool publish(const char* t, const char* p, bool r) { return publish(t, (const uint8_t*)p, strlen(p), r); }
  bool publish(const char* t, const uint8_t* p, size_t n, bool r) {
    if (n + strlen(t) + 7 > buffer_size) return false;   // like PubSubClient: header + topic + payload
    g_published.push_back({t, std::string((const char*)p, n), r});
    return true;
  }
};
