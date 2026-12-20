#include "data_collector.h"

DataCollector dataCollector;

void DataCollector::begin() {
  Serial.println("✅ Data Collector Ready");
  Serial.println("   Commands: 'START' to begin, 'STOP' to end");
  Serial.println("   Format: timestamp,entrance,exit,people_count");
}

void DataCollector::startCollection() {
  if (!collecting) {
    collecting = true;
    sampleCount = 0;
    lastLogTime = 0;
    
    Serial.println("\n📊 ============ DATA COLLECTION STARTED ============");
    Serial.println("HEADER: timestamp,entrance_sensor,exit_sensor,people_count");
    Serial.println("COPY everything below this line to your CSV file:");
    Serial.println("--------------------------------------------------");
  }
}

void DataCollector::stopCollection() {
  if (collecting) {
    collecting = false;
    Serial.println("--------------------------------------------------");
    Serial.println("📊 DATA COLLECTION STOPPED");
    Serial.printf("   Total samples collected: %lu\n", sampleCount);
    Serial.printf("   Duration: %.1f minutes\n", (millis() - lastLogTime) / 60000.0);
    Serial.println("==================================================\n");
  }
}

void DataCollector::logData(bool entranceBlocked, bool exitBlocked, int peopleCount) {
  if (!collecting) return;
  
  unsigned long now = millis();
  if (now - lastLogTime < LOG_INTERVAL_MS) return;
  
  lastLogTime = now;
  sampleCount++;
  
  // Print data in CSV format
  Serial.printf("%lu,%d,%d,%d\n", 
                now,
                entranceBlocked ? 1 : 0,
                exitBlocked ? 1 : 0,
                peopleCount);
  
  // Print header reminder every 30 seconds
  if (sampleCount % 300 == 0) { // 300 samples * 100ms = 30 seconds
    Serial.println("HEADER: timestamp,entrance_sensor,exit_sensor,people_count");
  }
}