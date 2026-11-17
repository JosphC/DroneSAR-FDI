#pragma once
#include "Arduino.h"
#define WL_CONNECTED 3
struct WiFiClass { void begin(const char*, const char*, int) {} int status() { return WL_CONNECTED; } };
extern WiFiClass WiFi;
class WiFiClient {};
