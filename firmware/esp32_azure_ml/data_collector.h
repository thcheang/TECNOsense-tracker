#ifndef DATA_COLLECTOR_H
#define DATA_COLLECTOR_H

#include <Arduino.h>

class DataCollector {
private:
  bool collecting = false;
  unsigned long lastLogTime = 0;
  unsigned long sampleCount = 0;
  
  // Data collection configuration
  static constexpr unsigned long LOG_INTERVAL_MS = 100; // Log every 100ms
  static constexpr unsigned long HEADER_INTERVAL = 30000; // Print header every 30s
  
public:
  void begin();
  void startCollection();
  void stopCollection();
  void logData(bool entranceBlocked, bool exitBlocked, int peopleCount);
  bool isCollecting() { return collecting; }
  unsigned long getSampleCount() { return sampleCount; }
};

extern DataCollector dataCollector;

#endif