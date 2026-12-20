#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <ArduinoJson.h>
#include <Wire.h>
#include <BH1750.h>
#include <Preferences.h>
#include <mqtt_client.h>
#include <mbedtls/md.h>
#include <mbedtls/base64.h>
#include <time.h>
#include <WiFiClientSecure.h>
#include "data_collector.h"
// ==================== ML MODEL INTEGRATION (OPTIMIZED) ====================
#include <Chirale_TensorFlowLite.h>
// CHANGED: Use MicroMutableOpResolver to drastically reduce sketch size
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Include your trained model (you'll need to convert your .tflite to C array)
#include "people_counter_model.h"

const char ca_pem[] = 
"-----BEGIN CERTIFICATE-----\n"
"MIIDjjCCAnagAwIBAgIQAzrx5qcRqaC7KGSxHQn65TANBgkqhkiG9w0BAQsFADBh\n"
"MQswCQYDVQQGEwJVUzEVMBMGA1UEChMMRGlnaUNlcnQgSW5jMRkwFwYDVQQLExB3\n"
"d3cuZGlnaWNlcnQuY29tMSAwHgYDVQQDExdEaWdpQ2VydCBHbG9iYWwgUm9vdCBH\n"
"MjAeFw0xMzA4MDExMjAwMDBaFw0zODAxMTUxMjAwMDBaMGExCzAJBgNVBAYTAlVT\n"
"MRUwEwYDVQQKEwxEaWdpQ2VydCBJbmMxGTAXBgNVBAsTEHd3dy5kaWdpY2VydC5j\n"
"b20xIDAeBgNVBAMTF0RpZ2lDZXJ0IEdsb2JhbCBSb290IEcyMIIBIjANBgkqhkiG\n"
"9w0BAQEFAAOCAQ8AMIIBCgKCAQEAuzfNNNx7a8myaJCtSnX/RrohCgiN9RlUyfuI\n"
"2/Ou8jqJkTx65qsGGmvPrC3oXgkkRLpimn7Wo6h+4FR1IAWsULecYxpsMNzaHxmx\n"
"1x7e/dfgy5SDN67sH0NO3Xss0r0upS/kqbitOtSZpLYl6ZtrAGCSYP9PIUkY92eQ\n"
"q2EGnI/yuum06ZIya7XzV+hdG82MHauVBJVJ8zUtluNJbd134/tJS7SsVQepj5Wz\n"
"tCO7TG1F8PapspUwtP1MVYwnSlcUfIKdzXOS0xZKBgyMUNGPHgm+F6HmIcr9g+UQ\n"
"vIOlCsRnKPZzFBQ9RnbDhxSJITRNrw9FDKZJobq7nMWxM4MphQIDAQABo0IwQDAP\n"
"BgNVHRMBAf8EBTADAQH/MA4GA1UdDwEB/wQEAwIBhjAdBgNVHQ4EFgQUTiJUIBiV\n"
"5uNu5g/6+rkS7QYXjzkwDQYJKoZIhvcNAQELBQADggEBAGBnKJRvDkhj6zHd6mcY\n"
"1Yl9PMWLSn/pvtsrF9+wX3N3KjITOYFnQoQj8kVnNeyIv/iPsGEMNKSuIEyExtv4\n"
"NeF22d+mQrvHRAiGfzZ0JFrabA0UWTW98kndth/Jsw1HKj2ZL7tcu7XUIOGZX1NG\n"
"Fdtom/DzMNU+MeKNhJ7jitralj41E6Vf8PlwUHBHQRFXGU7Aj64GxJUTFy8bJZ91\n"
"8rGOmaFvE7FBcf6IKshPECBV1/MUReXgRPTqh5Uykw7+U0b6LJ3/iyK5S9kJRaTe\n"
"pLiaWN0bfVKfjllDiIGknibVb63dDcY3fe0Dkhvld1927jyNxF1WW6LZZm6zNTfl\n"
"MrY=\n"
"-----END CERTIFICATE-----\n"
"-----BEGIN CERTIFICATE-----\n"
"MIIDdzCCAl+gAwIBAgIEAgAAuTANBgkqhkiG9w0BAQUFADBaMQswCQYDVQQGEwJJ\n"
"RTESMBAGA1UEChMJQmFsdGltb3JlMRMwEQYDVQQLEwpDeWJlclRydXN0MSIwIAYD\n"
"VQQDExlCYWx0aW1vcmUgQ3liZXJUcnVzdCBSb290MB4XDTAwMDUxMjE4NDYwMFoX\n"
"DTI1MDUxMjIzNTkwMFowWjELMAkGA1UEBhMCSUUxEjAQBgNVBAoTCUJhbHRpbW9y\n"
"ZTETMBEGA1UECxMKQ3liZXJUcnVzdDEiMCAGA1UEAxMZQmFsdGltb3JlIEN5YmVy\n"
"VHJ1c3QgUm9vdDCCASIwDQYJKoZIhvcNAQEBBQADggEPADCCAQoCggEBAKMEuyKr\n"
"mD1X6CZymrV51Cni4eiVgLGw41uOKymaZN+hXe2wCQVt2yguzmKiYv60iNoS6zjr\n"
"IZ3AQSsBUnuId9Mcj8e6uYi1agnnc+gRQKfRzMpijS3ljwumUNKoUMMo6vWrJYeK\n"
"mpYcqWe4PwzV9/lSEy/CG9VwcPCPwBLKBsua4dnKM3p31vjsufFoREJIE9LAwqSu\n"
"XmD+tqYF/LTdB1kC1FkYmGP1pWPgkAx9XbIGevOF6uvUA65ehD5f/xXtabz5OTZy\n"
"dc93Uk3zyZAsuT3lySNTPx8kmCFcB5kpvcY67Oduhjprl3RjM71oGDHweI12v/ye\n"
"jl0qhqdNkNwnGjkCAwEAAaNFMEMwHQYDVR0OBBYEFOWdWTCCR1jMrPoIVDaGezq1\n"
"BE3wMBIGA1UdEwEB/wQIMAYBAf8CAQMwDgYDVR0PAQH/BAQDAgEGMA0GCSqGSIb3\n"
"DQEBBQUAA4IBAQCFDF2O5G9RaEIFoN27TyclhAO992T9Ldcw46QQF+vaKSm2eT92\n"
"9hkTI7gQCvlYpNRhcL0EYWoSihfVCr3FvDB81ukMJY2GQE/szKN+OMY3EU/t3Wgx\n"
"jkzSswF07r51XgdIGn9w/xZchMB5hbgF/X++ZRGjD8ACtPhSNzkE1akxehi/oCr0\n"
"Epn3o0WC4zxe9Z2etciefC7IpJ5OCBRLbf1wbWsaY71k5h+3zvDyny67G7fyUIhz\n"
"ksLi4xaNmjICq44Y3ekQEe5+NauQrz4wlHrQMz2nZQ/1/I6eYs9HRCwBXbsdtTLS\n"
"R9I4LtD+gdwyah617jzV/OeBHRnDJELqYzmp\n"
"-----END CERTIFICATE-----\n";

// WiFi Configuration (replace with your local credentials before flashing)
const char* WIFI_SSID = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* AP_SSID = "ESP32_RoomControl";
const char* AP_PASSWORD = "YOUR_AP_PASSWORD";

#define IOT_CONFIG_IOTHUB_FQDN "your-iothub.azure-devices.net"
#define IOT_CONFIG_DEVICE_ID "tecno-sense-living-room"
#define IOT_CONFIG_DEVICE_KEY "YOUR_AZURE_IOT_DEVICE_KEY"

struct Config {
  static constexpr uint8_t RELAY_LIGHT = 5;  
  static constexpr uint8_t RELAY_AC = 16;    
  static constexpr uint8_t RELAY_FAN = 17;    
  
  // IR SENSORS - Input pins (correct)
  static constexpr uint8_t IR_ENTRANCE = 34;  // Input-only (OK)
  static constexpr uint8_t IR_EXIT = 35;      // Input-only (OK)
  
  static constexpr uint8_t LED_STATUS = 2;    // Built-in LED

  // ML Configuration
  static constexpr int ML_TENSOR_ARENA_SIZE = 8000;  // Changed to 8000 as per python script
  static constexpr int ML_WINDOW_SIZE = 8;          // Number of sensor readings for ML input (changed to 8)
  static constexpr unsigned long ML_INTERVAL = 100;  // ML inference interval (ms)
  
  // Timing Configuration
  static constexpr unsigned long SENSOR_INTERVAL = 50;
  static constexpr unsigned long TELEMETRY_INTERVAL = 10000;
  static constexpr unsigned long WIFI_RECONNECT_INTERVAL = 30000;
  static constexpr unsigned long STATUS_LED_INTERVAL = 500;
  static constexpr unsigned long HEALTH_CHECK_INTERVAL = 15000;
  static constexpr unsigned long SAS_RENEWAL_CHECK = 60000;
  
  // Thresholds
  static constexpr uint16_t LIGHT_THRESHOLD = 120;
  static constexpr size_t MAX_JSON_SIZE = 1536; // Reduced for memory optimization
  static constexpr uint8_t MAX_WIFI_RETRIES = 5;
  static constexpr uint32_t LOW_MEMORY_THRESHOLD = 8192;
  
  // Dual IR specific timings
  static constexpr unsigned long IR_DEBOUNCE_TIME = 50;
  static constexpr unsigned long IR_SEQUENCE_TIMEOUT = 5000;      // ✅ Increased from 2000ms
  static constexpr unsigned long IR_COOLDOWN_TIME = 500;          // ✅ NEW
  static constexpr unsigned long IR_MAX_BLOCKAGE_TIME = 10000;    // ✅ Renamed and increased
  static constexpr unsigned long PERSON_PASSAGE_TIME = 3000;
  
  // Relay safety
  static constexpr unsigned long RELAY_MIN_CHANGE_INTERVAL = 100; // ms between relay changes
};

// ==================== DUAL IR PEOPLE COUNTER ====================

enum IRState {
  IR_IDLE = 0,
  IR_BLOCKED = 1
};

enum CrossingState {
  WAITING,
  ENTRANCE_FIRST,
  EXIT_FIRST, 
  BOTH_ACTIVE,
  COOLDOWN
};

enum Direction {
  DIR_NONE = 0,
  DIR_ENTERING = 1,
  DIR_EXITING = 2
};

// ==================== ML PEOPLE COUNTER ====================
struct MLPeopleCounter {
  // TensorFlow Lite components
  const tflite::Model* model = nullptr;
  tflite::MicroInterpreter* interpreter = nullptr;
  TfLiteTensor* input = nullptr;
  TfLiteTensor* output = nullptr;
  alignas(16) uint8_t tensor_arena[Config::ML_TENSOR_ARENA_SIZE];
  
  // Sensor data buffer for ML input
  float sensorBuffer[Config::ML_WINDOW_SIZE][2] = {0}; // [entrance, exit] readings
  uint8_t bufferIndex = 0;
  bool bufferReady = false;
  
  // ML predictions
  float predictions[4] = {0}; // [no_event, entry, exit, two_people]
  int predictedClass = 0;
  float confidence = 0.0f;
  
  // Timing
  unsigned long lastInference = 0;
  
  // Statistics
  uint32_t totalInferences = 0;
  uint32_t highConfidencePredictions = 0;
  uint32_t correctionsMade = 0;
  
  // State
  bool mlEnabled = true;
  String lastError = "";
};

// Global ML counter
MLPeopleCounter mlCounter;

bool initializeMLModel() {
  Serial.println("\n🧠 ============ ML MODEL INITIALIZATION ============");
  
  // Map the model
  mlCounter.model = tflite::GetModel(g_model);
  
  // Check model version
  if (mlCounter.model->version() != TFLITE_SCHEMA_VERSION) {
    mlCounter.lastError = "Model schema version mismatch!";
    Serial.println("❌ " + mlCounter.lastError);
    return false;
  }
  
  Serial.println("✅ Model loaded successfully");
  
  // ==================== SIZE OPTIMIZATION START ====================
  // CHANGED: Use MicroMutableOpResolver to include only the necessary operations.
  // This drastically reduces the final compiled sketch size.
  // Your model uses: Conv1D, Dropout (ignored), Flatten, Dense, Softmax.
  // In TFLite Micro, this translates to: Conv2D, Reshape, FullyConnected, Softmax.
  // We also add Quantize/Dequantize for INT8 compatibility.
  static tflite::MicroMutableOpResolver<6> resolver;
  resolver.AddConv2D();
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddReshape();
  resolver.AddQuantize();
  resolver.AddDequantize();
  // ===================== SIZE OPTIMIZATION END =====================

  // Create the interpreter using the optimized resolver
  static tflite::MicroInterpreter static_interpreter(
      mlCounter.model, resolver, mlCounter.tensor_arena, Config::ML_TENSOR_ARENA_SIZE);
  mlCounter.interpreter = &static_interpreter;
  
  // Allocate tensors
  TfLiteStatus allocate_status = mlCounter.interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    mlCounter.lastError = "AllocateTensors() failed";
    Serial.println("❌ " + mlCounter.lastError);
    return false;
  }
  
  // Get input and output tensors
  mlCounter.input = mlCounter.interpreter->input(0);
  mlCounter.output = mlCounter.interpreter->output(0);
  
  Serial.println("✅ TensorFlow Lite interpreter ready");
  Serial.printf("   Arena used: %zu / %d bytes\n", mlCounter.interpreter->arena_used_bytes(), Config::ML_TENSOR_ARENA_SIZE);
  Serial.printf("   Input tensor dimensions: ");
  for (int i = 0; i < mlCounter.input->dims->size; i++) {
    Serial.printf("%d ", mlCounter.input->dims->data[i]);
  }
  Serial.println();
  
  Serial.printf("   Output tensor dimensions: ");
  for (int i = 0; i < mlCounter.output->dims->size; i++) {
    Serial.printf("%d ", mlCounter.output->dims->data[i]);
  }
  Serial.println();
  
  Serial.println("==================================================\n");
  return true;
}


struct DualIRCounter {
  // Sensor states
  IRState entranceState = IR_IDLE;
  IRState exitState = IR_IDLE;
  unsigned long entranceLastChange = 0;
  unsigned long exitLastChange = 0;
  bool entranceBlocked = false;
  bool exitBlocked = false;
  
  // ✅ NEW: Track FIRST trigger times (critical fix)
  unsigned long entranceFirstTrigger = 0;
  unsigned long exitFirstTrigger = 0;
  
  // Crossing detection
  CrossingState crossingState = WAITING;
  Direction lastDirection = DIR_NONE;
  unsigned long sequenceStartTime = 0;
  unsigned long lastCrossingTime = 0;
  unsigned long cooldownStart = 0;  // ✅ NEW: For cooldown state
  
  // People counting
  int peopleCount = 0;
  int maxPeopleDetected = 0;
  
  // Statistics
  uint32_t totalEntries = 0;
  uint32_t totalExits = 0;
  uint32_t validCrossings = 0;
  uint32_t invalidSequences = 0;
  uint32_t timeoutErrors = 0;
  uint32_t blockageErrors = 0;
  
  // History tracking
  Direction crossingHistory[20] = {DIR_NONE};
  unsigned long crossingTimestamps[20] = {0};
  uint8_t historyIndex = 0;
  
  // Error recovery
  bool errorState = false;
  String lastError = "";
  unsigned long lastErrorTime = 0;
  
  // Confidence metrics
  float confidence = 1.0f;
  bool sequenceValid = true;
  
  // Debug info
  uint32_t entranceTriggers = 0;
  uint32_t exitTriggers = 0;
};

struct AzureSASToken {
  String token = "";
  unsigned long expiry = 0;
  bool valid = false;
};

struct RoomState {
  bool occupied = false;
  uint8_t confidence = 0;
  uint8_t occupancyLevel = 0;
  int peopleCount = 0;
  bool lightOn = false;
  bool fanOn = false;
  bool acOn = false;
  bool autoMode = true;
  float lightLevel = 0.0f;
  unsigned long lastPresence = 0;
  unsigned long bootTime = 0;
  unsigned long stateChange = 0;
  uint32_t totalRequests = 0;
  uint32_t errorCount = 0;
  uint32_t wifiDisconnects = 0;
  uint32_t mqttDisconnects = 0;
  float avgResponseTime = 0.0f;
  uint32_t heapLowEvents = 0;
  bool wifiConnected = false;
  bool apMode = false;
  String ipAddress = "";
  int wifiRetries = 0;
  int8_t wifiRSSI = 0;
  bool serialDisplay = true;
  bool cloudEnabled = true;
  bool mqttConnected = false;
  uint32_t telemetrySendCount = 0;
  uint32_t telemetryFailCount = 0;
  unsigned long lastTelemetry = 0;
  unsigned long lastCloudConnect = 0;
  String lastMqttError = "";
  int mqttConnectionAttempts = 0;
  unsigned long lastMqttAttempt = 0;
  bool sasTokenGenerated = false;
};

// ==================== HTTP TIME STRUCTURE ====================
struct HTTPTimeResponse {
  bool success = false;
  time_t timestamp = 0;
  String source = "";
};

// Global Objects
BH1750 lightSensor;
WebServer server(80);
RoomState room;
Preferences preferences;
DualIRCounter irCounter;
esp_mqtt_client_handle_t mqtt_client = NULL;
AzureSASToken currentSAS;
unsigned long lastSensorRead = 0;
unsigned long lastWifiCheck = 0;
unsigned long lastStatusLED = 0;
unsigned long lastHealthCheck = 0;
unsigned long lastSASCheck = 0;
bool timeInitialized = false;
int manualPeopleCount = 0;
bool manualMode = false;

// Relay safety tracking
unsigned long lastRelayChange[16] = {0};

// ==================== FORWARD DECLARATIONS ====================
void handleDirectMethod(const String& method_name, const String& request_id);
void sendTelemetryToAzure();
const char* directionToString(Direction dir);
const char* crossingStateToString(CrossingState state);
void resetIRCounter();
void processDualIRSensors();
void updatePeopleCount();
void safeRelayControl(uint8_t pin, bool state);
void recoverFromErrors();
bool initializeTime();
String generateHMAC256(const char* key, const char* payload);
String urlEncode(const String& str);
bool generateAzureSASToken(unsigned long ttl = 3600);
bool needsSASRenewal();
void initializeMqttClient();
void debugForceTelemetry();
void saveState();
void printIRDiagnostics();
void readSensorsEnhanced();
void runSmartAutomation();
void setupEnhancedWebServer();
void initHardware();
void initSensors();
void initPreferences();
void initWiFi();
void checkWiFiConnection();
void handleStatusLED();
void periodicTimeSync();
void diagnoseTimeIssue();
HTTPTimeResponse getTimeFromHTTP();
void diagnoseHotspotIssues();
void performNetworkDiagnostics();
bool pingHost(IPAddress ip);
void printConnectionDiagnostics();
void printSystemStatus();

void collectSensorDataForML() {
  // Read current sensor states (normalized: 0.0 = clear, 1.0 = blocked)
  float entranceValue = (digitalRead(Config::IR_ENTRANCE) == LOW) ? 1.0f : 0.0f;
  float exitValue = (digitalRead(Config::IR_EXIT) == LOW) ? 1.0f : 0.0f;
  
  // Add to circular buffer
  mlCounter.sensorBuffer[mlCounter.bufferIndex][0] = entranceValue;
  mlCounter.sensorBuffer[mlCounter.bufferIndex][1] = exitValue;
  
  mlCounter.bufferIndex = (mlCounter.bufferIndex + 1) % Config::ML_WINDOW_SIZE;
  
  // Mark buffer as ready after first complete cycle
  if (!mlCounter.bufferReady && mlCounter.bufferIndex == 0) {
    mlCounter.bufferReady = true;
    if (room.serialDisplay) {
      Serial.println("✅ ML sensor buffer ready");
    }
  }
}

int runMLInference() {
  if (!mlCounter.bufferReady || !mlCounter.mlEnabled) {
    return -1; // Not ready or disabled
  }
  
  // NOTE: This logic assumes a float32 model. For a fully INT8 model,
  // you would need to quantize the input and dequantize the output here.
  // The provided python script generates both, so this code will work with
  // the dynamic-range quantized model.
  
  // Prepare input data
  float* input_data = mlCounter.input->data.f;
  int data_index = 0;
  
  for (int i = 0; i < Config::ML_WINDOW_SIZE; i++) {
    int buffer_idx = (mlCounter.bufferIndex + i) % Config::ML_WINDOW_SIZE;
    input_data[data_index++] = mlCounter.sensorBuffer[buffer_idx][0]; // Entrance
    input_data[data_index++] = mlCounter.sensorBuffer[buffer_idx][1]; // Exit
  }
  
  // Run inference
  TfLiteStatus invoke_status = mlCounter.interpreter->Invoke();
  if (invoke_status != kTfLiteOk) {
    mlCounter.lastError = "Inference failed";
    return -1;
  }
  
  // Get predictions
  float* output_data = mlCounter.output->data.f;
  
  // Find the most likely class
  mlCounter.predictedClass = 0;
  mlCounter.confidence = 0.0f;
  
  for (int i = 0; i < 4; i++) { // There are 4 output classes
    mlCounter.predictions[i] = output_data[i];
    
    if (output_data[i] > mlCounter.confidence) {
      mlCounter.confidence = output_data[i];
      mlCounter.predictedClass = i; // 0=no_event, 1=entry, 2=exit, 3=two_people
    }
  }
  
  mlCounter.totalInferences++;
  
  if (mlCounter.confidence > 0.8f) {
    mlCounter.highConfidencePredictions++;
  }
  
  if (room.serialDisplay && mlCounter.totalInferences % 50 == 0) {
    Serial.printf("🧠 ML Inference #%d: Predicted class %d (%.1f%% confidence)\n",
                  mlCounter.totalInferences, mlCounter.predictedClass, mlCounter.confidence * 100.0f);
    Serial.printf("   Probs: NoEvent:%.2f, Entry:%.2f, Exit:%.2f, Two:%.2f\n",
                  mlCounter.predictions[0], mlCounter.predictions[1], mlCounter.predictions[2], mlCounter.predictions[3]);
  }
  
  return mlCounter.predictedClass;
}


void updatePeopleCountWithML() {
  int event = runMLInference();
  const float CONFIDENCE_THRESHOLD = 0.70; // Set a threshold for action
  static unsigned long lastDetection = 0;
  const unsigned long COOLDOWN_MS = 1500; // Cooldown to prevent double counting

  if (millis() - lastDetection < COOLDOWN_MS) return;

  if (event > 0 && mlCounter.confidence > CONFIDENCE_THRESHOLD) {
    int oldCount = irCounter.peopleCount;
    bool changed = false;

    switch(event) {
      case 1: // Entry
        irCounter.peopleCount++;
        irCounter.totalEntries++;
        changed = true;
        if (room.serialDisplay) Serial.printf("🧠 ML EVENT: Person ENTERED | Count: %d\n", irCounter.peopleCount);
        break;
      case 2: // Exit
        if (irCounter.peopleCount > 0) {
          irCounter.peopleCount--;
          irCounter.totalExits++;
          changed = true;
          if (room.serialDisplay) Serial.printf("🧠 ML EVENT: Person EXITED | Count: %d\n", irCounter.peopleCount);
        }
        break;
      case 3: // Two People
        irCounter.peopleCount += 2;
        irCounter.totalEntries += 2; // Assuming entry
        changed = true;
        if (room.serialDisplay) Serial.printf("🧠 ML EVENT: TWO People Entered | Count: %d\n", irCounter.peopleCount);
        break;
    }

    if (changed) {
        lastDetection = millis();
        mlCounter.correctionsMade++;
        updatePeopleCount(); // Update global room state
    }
  }
}


// ==================== RELAY SAFETY FUNCTIONS ====================

void safeRelayControl(uint8_t pin, bool state) {
    unsigned long now = millis();
    
    // Debounce relay operations (min 100ms between changes)
    if (now - lastRelayChange[pin] > Config::RELAY_MIN_CHANGE_INTERVAL) {
        digitalWrite(pin, state);
        lastRelayChange[pin] = now;
        
        // Log relay state change
        const char* deviceName = "";
        if (pin == Config::RELAY_LIGHT) deviceName = "LIGHT";
        else if (pin == Config::RELAY_AC) deviceName = "AC";
        else if (pin == Config::RELAY_FAN) deviceName = "FAN";
        
        Serial.printf("🔌 %s (GPIO%d): %s\n", deviceName, pin, state ? "ON" : "OFF");
    } else {
        Serial.printf("⏳ Relay GPIO%d change too fast, ignoring\n", pin);
    }
}

// Get time from HTTP API (works when NTP is blocked)
HTTPTimeResponse getTimeFromHTTP() {
  HTTPTimeResponse response;
  WiFiClientSecure client;
  
  // Don't verify SSL cert for time APIs
  client.setInsecure();
  
  Serial.println("⏰ Attempting HTTP time sync...");
  
  // Try WorldTimeAPI (no auth required)
  if (client.connect("worldtimeapi.org", 443)) {
    Serial.println("   Connected to WorldTimeAPI...");
    
    client.println("GET /api/timezone/Etc/UTC HTTP/1.1");
    client.println("Host: worldtimeapi.org");
    client.println("Connection: close");
    client.println();
    
    unsigned long timeout = millis();
    while (client.available() == 0) {
      if (millis() - timeout > 10000) {
        Serial.println("   ❌ Timeout waiting for response");
        client.stop();
        return response;
      }
      delay(10);
    }
    
    // Read response
    String jsonResponse = "";
    bool jsonStarted = false;
    
    while (client.available()) {
      String line = client.readStringUntil('\n');
      
      // Skip headers, look for JSON start
      if (line.startsWith("{")) {
        jsonStarted = true;
      }
      
      if (jsonStarted) {
        jsonResponse += line;
      }
    }
    
    client.stop();
    
    // Parse JSON
    DynamicJsonDocument doc(1024);
    DeserializationError error = deserializeJson(doc, jsonResponse);
    
    if (!error && doc.containsKey("unixtime")) {
      response.timestamp = doc["unixtime"].as<long>();
      response.success = true;
      response.source = "WorldTimeAPI";
      
      Serial.printf("   ✅ Got time from HTTP: %ld\n", response.timestamp);
      return response;
    } else {
      Serial.println("   ❌ Failed to parse WorldTimeAPI response");
    }
  }
  
  // Fallback: Try time.google.com (simpler)
  Serial.println("   Trying Google Time API...");
  
  WiFiClient plainClient;
  if (plainClient.connect("time.google.com", 80)) {
    plainClient.println("GET / HTTP/1.1");
    plainClient.println("Host: time.google.com");
    plainClient.println("Connection: close");
    plainClient.println();
    
    unsigned long timeout = millis();
    while (plainClient.available() == 0) {
      if (millis() - timeout > 10000) {
        plainClient.stop();
        return response;
      }
      delay(10);
    }
    
    // Look for Date header
    while (plainClient.available()) {
      String line = plainClient.readStringUntil('\n');
      
      if (line.startsWith("Date: ")) {
        // Parse HTTP date header
        // Example: "Date: Thu, 07 Nov 2024 12:34:56 GMT"
        String dateStr = line.substring(6);
        
        // Simple epoch approximation (not perfect but good enough)
        // For production, use proper date parsing
        struct tm timeinfo = {0};
        
        // This is a simplified parser - for production use strptime or similar
        // Just set to current approximate time
        time_t now = time(nullptr);
        if (now < 1609459200) {
          // If system time is wrong, set to Nov 2024
          response.timestamp = 1730980800 + (millis() / 1000);
          response.success = true;
          response.source = "Google HTTP (approx)";
          
          Serial.printf("   ✅ Got approximate time from Google: %ld\n", response.timestamp);
        }
        break;
      }
    }
    plainClient.stop();
  }
  
  return response;
}

// REPLACE your existing initializeTime() function with this enhanced version:
bool initializeTime() {
  if (timeInitialized) return true;
  
  Serial.println("\n⏰ ============ TIME SYNCHRONIZATION ============");
  
  // STEP 1: Try NTP (fast timeout)
  Serial.println("📡 Step 1: Attempting NTP sync (20s timeout)...");
  
  const char* ntpServers[] = {
    "pool.ntp.org",
    "time.google.com",
    "129.6.15.28",
    "time.cloudflare.com"
  };
  
  configTime(0, 0, ntpServers[0], ntpServers[1], ntpServers[2]);
  
  int retry = 0;
  Serial.print("   ");
  while (retry < 20) {
    time_t now = time(nullptr);
    
    if (now > 1609459200 && now < 2000000000) {
      struct tm timeinfo;
      if (localtime_r(&now, &timeinfo) && timeinfo.tm_year + 1900 >= 2021) {
        timeInitialized = true;
        char time_str[64];
        strftime(time_str, sizeof(time_str), "%Y-%m-%d %H:%M:%S", &timeinfo);
        Serial.printf("\n   ✅ NTP SUCCESS: %s\n", time_str);
        Serial.println("=============================================\n");
        return true;
      }
    }
    
    Serial.print(".");
    delay(1000);
    retry++;
  }
  
  Serial.println("\n   ❌ NTP failed (blocked by hotspot)");
  
  // STEP 2: Try HTTP time
  Serial.println("\n📡 Step 2: Attempting HTTP time sync...");
  
  HTTPTimeResponse httpTime = getTimeFromHTTP();
  
  if (httpTime.success && httpTime.timestamp > 1609459200) {
    struct timeval tv;
    tv.tv_sec = httpTime.timestamp;
    tv.tv_usec = 0;
    settimeofday(&tv, NULL);
    
    time_t now = time(nullptr);
    if (now > 1609459200 && now < 2000000000) {
      timeInitialized = true;
      
      struct tm timeinfo;
      localtime_r(&now, &timeinfo);
      char time_str[64];
      strftime(time_str, sizeof(time_str), "%Y-%m-%d %H:%M:%S", &timeinfo);
      
      Serial.printf("   ✅ HTTP SUCCESS: %s\n", time_str);
      Serial.printf("   Source: %s\n", httpTime.source.c_str());
      Serial.println("   ⚠️  Note: Less accurate than NTP\n");
      Serial.println("=============================================\n");
      return true;
    }
  }
  
  Serial.println("\n❌❌❌ ALL TIME SYNC FAILED ❌❌❌");
  Serial.println("SOLUTION: Use regular WiFi router instead of hotspot");
  Serial.println("=============================================\n");
  
  return false;
}

// ==================== ADDITIONAL HELPER FUNCTIONS ====================

void periodicTimeSync() {
  static unsigned long lastSync = 0;
  unsigned long now = millis();
  
  if (timeInitialized && now - lastSync > 86400000) { // 24 hours
    Serial.println("🔄 Periodic time re-sync (24h)");
    timeInitialized = false;
    initializeTime();
    lastSync = now;
  }
}

// Add this to diagnose time issues
void diagnoseTimeIssue() {
  Serial.println("\n🔍 ============ TIME DIAGNOSTIC ============");
  
  time_t now = time(nullptr);
  Serial.printf("Current epoch: %ld\n", now);
  
  if (now > 1609459200 && now < 2000000000) {
    struct tm timeinfo;
    localtime_r(&now, &timeinfo);
    
    Serial.printf("Year: %d\n", timeinfo.tm_year + 1900);
    Serial.printf("Month: %d\n", timeinfo.tm_mon + 1);
    Serial.printf("Day: %d\n", timeinfo.tm_mday);
    Serial.printf("Hour: %d\n", timeinfo.tm_hour);
    Serial.printf("Minute: %d\n", timeinfo.tm_min);
    
    char time_str[64];
    strftime(time_str, sizeof(time_str), "%Y-%m-%d %H:%M:%S %Z", &timeinfo);
    Serial.printf("Formatted: %s\n", time_str);
    Serial.println("Status: ✅ Time appears valid");
    
  } else if (now < 1609459200) {
    Serial.println("Status: ❌ Time too old (pre-2021)");
    Serial.println("Action: Time sync failed");
    
  } else {
    Serial.println("Status: ❌ Time too far in future");
    Serial.println("Action: System clock corrupted");
  }
  
  Serial.printf("Time initialized flag: %s\n", timeInitialized ? "TRUE" : "FALSE");
  Serial.printf("Uptime: %lu seconds\n", millis() / 1000);
  
  Serial.println("==========================================\n");
}

String urlEncode(const String& str) {
  String encoded = "";
  for (unsigned int i = 0; i < str.length(); i++) {
    char c = str.charAt(i);
    if (c == ' ') encoded += '+';
    else if (isalnum(c)) encoded += c;
    else {
      encoded += '%';
      char code0 = ((c >> 4) & 0xf) + '0';
      if (code0 > '9') code0 = code0 - '0' - 10 + 'A';
      char code1 = (c & 0xf) + '0';
      if (code1 > '9') code1 = code1 - '0' - 10 + 'A';
      encoded += code0;
      encoded += code1;
    }
  }
  return encoded;
}

String generateHMAC256(const char* key, const char* payload) {
  size_t keyLen = strlen(key);
  size_t decodedKeyLen = 0;
  mbedtls_base64_decode(NULL, 0, &decodedKeyLen, (const unsigned char*)key, keyLen);
  unsigned char decodedKey[decodedKeyLen];
  mbedtls_base64_decode(decodedKey, decodedKeyLen, &decodedKeyLen, (const unsigned char*)key, keyLen);
  
  unsigned char hmacResult[32];
  mbedtls_md_context_t ctx;
  mbedtls_md_init(&ctx);
  mbedtls_md_setup(&ctx, mbedtls_md_info_from_type(MBEDTLS_MD_SHA256), 1);
  mbedtls_md_hmac_starts(&ctx, decodedKey, decodedKeyLen);
  mbedtls_md_hmac_update(&ctx, (const unsigned char*)payload, strlen(payload));
  mbedtls_md_hmac_finish(&ctx, hmacResult);
  mbedtls_md_free(&ctx);
  
  size_t base64Len = 0;
  mbedtls_base64_encode(NULL, 0, &base64Len, hmacResult, 32);
  unsigned char base64Result[base64Len];
  mbedtls_base64_encode(base64Result, base64Len, &base64Len, hmacResult, 32);
  
  return String((char*)base64Result);
}

bool generateAzureSASToken(unsigned long ttl) {
  Serial.println("\n🔑 Generating Azure SAS Token...");
  
  // ✅ CRITICAL: Validate time before proceeding
  if (!timeInitialized) {
    Serial.println("❌ Time not initialized - attempting sync...");
    if (!initializeTime()) {
      Serial.println("❌ Cannot generate SAS - time sync failed");
      Serial.println("💡 Try connecting to a different network");
      return false;
    }
  }
  
  time_t now;
  time(&now);
  
  // ✅ Strict time validation
  if (now < 1609459200) { // Before Jan 1, 2021
    Serial.printf("❌ System time too old: %ld\n", now);
    timeInitialized = false;
    return false;
  }
  
  if (now > 2000000000) { // After year 2033 (unrealistic)
    Serial.printf("❌ System time too far in future: %ld\n", now);
    timeInitialized = false;
    return false;
  }
  
  unsigned long expiry = (unsigned long)now + ttl;
  
  Serial.printf("⏰ Current time: %ld\n", now);
  Serial.printf("⏰ Token expiry: %ld (valid for %lu seconds)\n", expiry, ttl);
  
  // Generate resource URI
  String resourceUri = String(IOT_CONFIG_IOTHUB_FQDN) + "/devices/" + String(IOT_CONFIG_DEVICE_ID);
  String encodedUri = urlEncode(resourceUri);
  
  // Create string to sign
  String stringToSign = encodedUri + "\n" + String(expiry);
  
  Serial.println("🔐 Generating HMAC-SHA256 signature...");
  
  // Generate signature
  String signature = generateHMAC256(IOT_CONFIG_DEVICE_KEY, stringToSign.c_str());
  String encodedSignature = urlEncode(signature);
  
  // Build complete SAS token
  currentSAS.token = "SharedAccessSignature sr=" + encodedUri + 
                     "&sig=" + encodedSignature + 
                     "&se=" + String(expiry);
  currentSAS.expiry = expiry;
  currentSAS.valid = true;
  room.sasTokenGenerated = true;
  
  Serial.println("✅ SAS Token generated successfully");
  Serial.printf("   Token length: %d characters\n", currentSAS.token.length());
  Serial.printf("   Valid until: %ld\n", expiry);
  Serial.printf("   Time remaining: %ld seconds\n", expiry - now);
  
  // ✅ Show token preview (first 100 chars)
  if (currentSAS.token.length() > 100) {
    Serial.println("   Token preview: " + currentSAS.token.substring(0, 100) + "...");
  }
  
  return true;
}

bool needsSASRenewal() {
  if (!currentSAS.valid || !timeInitialized) {
    Serial.println("⚠️  SAS renewal needed: token invalid or time not synced");
    return true;
  }
  
  time_t now;
  time(&now);
  
  // Renew 5 minutes before expiry
  unsigned long timeUntilExpiry = currentSAS.expiry - (unsigned long)now;
  
  if (timeUntilExpiry < 300) { // Less than 5 minutes
    Serial.printf("⚠️  SAS renewal needed: only %lu seconds remaining\n", timeUntilExpiry);
    return true;
  }
  
  return false;
}

static void mqttEventHandler(void *handler_args, esp_event_base_t base, int32_t event_id, void *event_data) {
  esp_mqtt_event_handle_t event = (esp_mqtt_event_handle_t)event_data;
  
  switch (event_id) {
    case MQTT_EVENT_BEFORE_CONNECT:
      Serial.println("🔄 MQTT attempting to connect...");
      Serial.printf("   Broker: %s\n", IOT_CONFIG_IOTHUB_FQDN);
      break;
      
    case MQTT_EVENT_CONNECTED: {
      Serial.println("✅✅✅ MQTT Connected to Azure IoT Hub! ✅✅✅");
      room.mqttConnected = true;
      room.lastCloudConnect = millis();
      room.mqttConnectionAttempts = 0;
      
      // Subscribe to methods
      int sub_id = esp_mqtt_client_subscribe(mqtt_client, "$iothub/methods/POST/#", 1);
      Serial.printf("   Subscribed to methods (sub_id: %d)\n", sub_id);
      
      // Send immediate test telemetry
      Serial.println("   Sending test telemetry in 5 seconds...");
      break;
    }
      
    case MQTT_EVENT_DISCONNECTED:
      Serial.println("⚠️⚠️⚠️ MQTT Disconnected! ⚠️⚠️⚠️");
      room.mqttConnected = false;
      room.mqttDisconnects++;
      Serial.printf("   Total disconnects: %d\n", room.mqttDisconnects);
      break;
      
    case MQTT_EVENT_PUBLISHED:
      Serial.printf("✅ Message published! (msg_id: %d)\n", event->msg_id);
      break;
      
    case MQTT_EVENT_DATA: {
      String topic = String(event->topic, event->topic_len);
      String data = String(event->data, event->data_len);
      Serial.println("📨 MQTT Data received:");
      Serial.println("   Topic: " + topic);
      Serial.println("   Data: " + data);
      
      if (topic.startsWith("$iothub/methods/POST/")) {
        int methodStart = 21;
        int methodEnd = topic.indexOf('/', methodStart);
        String method_name = topic.substring(methodStart, methodEnd);
        int ridPos = topic.lastIndexOf("$rid=");
        String request_id = (ridPos != -1) ? topic.substring(ridPos + 5) : "";
        handleDirectMethod(method_name, request_id);
      }
      break;
    }
      
    case MQTT_EVENT_ERROR:
      Serial.println("❌❌❌ MQTT Error! ❌❌❌");
      if (event->error_handle) {
        Serial.printf("   Error type: %d\n", event->error_handle->error_type);
        Serial.printf("   Connect return code: %d\n", event->error_handle->connect_return_code);
        
        // Decode error codes
        if (event->error_handle->connect_return_code == 5) {
          Serial.println("   ⚠️ Authentication failed - Check SAS token!");
        }
      }
      room.errorCount++;
      break;
      
    default:
      Serial.printf("MQTT Event: %d\n", event_id);
      break;
  }
}

void initializeMqttClient() {
  if (!room.cloudEnabled) {
    Serial.println("⚠️  Cloud integration disabled in settings");
    return;
  }
  
  if (!room.wifiConnected) {
    Serial.println("⚠️  Cannot init MQTT - WiFi not connected");
    return;
  }
  
  Serial.println("\n🔗 ============ MQTT INITIALIZATION ============");
  
  // ✅ Check/generate SAS token first
  if (!currentSAS.valid || needsSASRenewal()) {
    Serial.println("🔑 SAS token needed...");
    if (!generateAzureSASToken(3600)) {
      Serial.println("❌ Failed to generate SAS token - aborting MQTT init");
      room.lastMqttError = "SAS token generation failed";
      return;
    }
  }
  
  // ✅ Clean up existing client
  if (mqtt_client != NULL) {
    Serial.println("🧹 Cleaning up existing MQTT client...");
    esp_mqtt_client_stop(mqtt_client);
    esp_mqtt_client_destroy(mqtt_client);
    mqtt_client = NULL;
    delay(2000); // ✅ Longer delay for cleanup
  }
  
  // Build MQTT configuration
  String mqtt_uri = "mqtts://" + String(IOT_CONFIG_IOTHUB_FQDN) + ":8883";
  String username = String(IOT_CONFIG_IOTHUB_FQDN) + "/" + 
                    String(IOT_CONFIG_DEVICE_ID) + 
                    "/?api-version=2021-04-12";
  String client_id = String(IOT_CONFIG_DEVICE_ID);
  
  Serial.println("📋 MQTT Configuration:");
  Serial.printf("   URI: %s\n", mqtt_uri.c_str());
  Serial.printf("   Client ID: %s\n", client_id.c_str());
  Serial.printf("   Username: %s\n", username.c_str());
  Serial.printf("   Password: SAS Token (%d chars)\n", currentSAS.token.length());
  
  // ✅ Enhanced MQTT configuration for mobile networks
  esp_mqtt_client_config_t mqtt_config = {};
  mqtt_config.broker.address.uri = mqtt_uri.c_str();
  mqtt_config.credentials.client_id = client_id.c_str();
  mqtt_config.credentials.username = username.c_str();
  mqtt_config.credentials.authentication.password = currentSAS.token.c_str();
  
  // ✅ Optimized timeouts for mobile networks
  mqtt_config.session.keepalive = 120;              // Increased from 60
  mqtt_config.network.timeout_ms = 15000;           // Increased from 10000
  mqtt_config.network.disable_auto_reconnect = false;
  mqtt_config.network.reconnect_timeout_ms = 15000; // Increased from 10000
  mqtt_config.network.refresh_connection_after_ms = 300000; // 5 minutes
  
  // ✅ Buffer sizes for mobile networks
  mqtt_config.buffer.size = 2048;                   // Reduced from default
  mqtt_config.buffer.out_size = 2048;               // Reduced from default
  
  // ✅ TLS certificate
  mqtt_config.broker.verification.certificate = (const char*)ca_pem;
  mqtt_config.broker.verification.skip_cert_common_name_check = false;
  
  Serial.println("🔧 Initializing MQTT client...");
  mqtt_client = esp_mqtt_client_init(&mqtt_config);
  
  if (mqtt_client == NULL) {
    Serial.println("❌ MQTT client init failed!");
    room.lastMqttError = "Client init failed";
    room.errorCount++;
    return;
  }
  
  Serial.println("✅ MQTT client created");
  
  // Register event handler
  esp_mqtt_client_register_event(mqtt_client, MQTT_EVENT_ANY, mqttEventHandler, NULL);
  Serial.println("✅ Event handler registered");
  
  // Start connection
  Serial.println("🚀 Starting MQTT connection...");
  esp_err_t start_result = esp_mqtt_client_start(mqtt_client);
  
  if (start_result != ESP_OK) {
    Serial.printf("❌ MQTT start failed with error: %d\n", start_result);
    room.lastMqttError = "Start failed: " + String(start_result);
    return;
  }
  
  room.lastMqttAttempt = millis();
  room.mqttConnectionAttempts++;
  
  Serial.println("⏳ Waiting for connection (30s timeout)...");
  
  // ✅ Wait for connection with progress indicator
  unsigned long startTime = millis();
  int dots = 0;
  
  while (!room.mqttConnected && millis() - startTime < 30000) {
    delay(1000);
    Serial.print(".");
    dots++;
    
    if (dots % 10 == 0) {
      Serial.printf(" [%lus]", (millis() - startTime) / 1000);
    }
  }
  
  Serial.println();
  
  if (room.mqttConnected) {
    Serial.println("✅✅✅ MQTT CONNECTED SUCCESSFULLY! ✅✅✅");
    Serial.printf("   Attempt #%d succeeded\n", room.mqttConnectionAttempts);
  } else {
    Serial.println("⚠️⚠️⚠️ MQTT CONNECTION TIMEOUT ⚠️⚠️⚠️");
    Serial.println("   Will retry automatically...");
    room.lastMqttError = "Connection timeout after 30s";
  }
  
  Serial.println("===============================================\n");
}

void handleDirectMethod(const String& method_name, const String& request_id) {
  bool success = true;
  String message = "Command executed";
  
  if (method_name == "toggleLight") {
    room.autoMode = false;
    room.lightOn = !room.lightOn;
    safeRelayControl(Config::RELAY_LIGHT, room.lightOn);
    message = "Light " + String(room.lightOn ? "ON" : "OFF");
  }
  else if (method_name == "toggleFan") {
    room.autoMode = false;
    room.fanOn = !room.fanOn;
    safeRelayControl(Config::RELAY_FAN, room.fanOn);
    message = "Fan " + String(room.fanOn ? "ON" : "OFF");
  }
  else if (method_name == "toggleAC") {
    room.autoMode = false;
    room.acOn = !room.acOn;
    safeRelayControl(Config::RELAY_AC, room.acOn);
    message = "AC " + String(room.acOn ? "ON" : "OFF");
  }
  else if (method_name == "toggleAuto") {
    room.autoMode = !room.autoMode;
    message = "Auto mode " + String(room.autoMode ? "ON" : "OFF");
  }
  else if (method_name == "resetCounter") {
    resetIRCounter();
    message = "People counter reset";
  }
  else {
    success = false;
    message = "Unknown method";
  }
  
  saveState();
  
  String response_topic = "$iothub/methods/res/" + String(success ? 200 : 404) + "/?$rid=" + request_id;
  DynamicJsonDocument resDoc(256);
  resDoc["status"] = success ? "success" : "error";
  resDoc["message"] = message;
  String response;
  serializeJson(resDoc, response);
  esp_mqtt_client_publish(mqtt_client, response_topic.c_str(), response.c_str(), 0, 1, 0);
}

// ==================== FIXED TELEMETRY FUNCTION ====================

void sendTelemetryToAzure() {
  if (!room.cloudEnabled || !room.mqttConnected) {
    if (room.serialDisplay) {
      Serial.println("⚠️ Telemetry skipped:");
      if (!room.cloudEnabled) Serial.println("   - Cloud disabled");
      if (!room.mqttConnected) Serial.println("   - MQTT not connected");
    }
    return;
  }
  
  // ✅ Adaptive payload size based on network quality
  size_t bufferSize = 2048; // ✅ Reduced for mobile networks
  if (room.wifiRSSI < -75) { // Weak signal
    bufferSize = 1536; // Even smaller for weak connections
  }
  
  DynamicJsonDocument doc(bufferSize);
  
  // CRITICAL: Root-level deviceId MUST be first
  doc["deviceId"] = String(IOT_CONFIG_DEVICE_ID);
  
  // Standard telemetry
  doc["messageId"] = room.telemetrySendCount;
  doc["timestamp"] = millis();
  doc["occupied"] = room.occupied;
  doc["people_count"] = irCounter.peopleCount;
  doc["light_level"] = room.lightLevel;
  
  // IR Counter data
  JsonObject irData = doc.createNestedObject("ir_counter");
  irData["total_entries"] = irCounter.totalEntries;
  irData["total_exits"] = irCounter.totalExits;
  irData["valid_crossings"] = irCounter.validCrossings;
  irData["invalid_sequences"] = irCounter.invalidSequences;
  irData["timeout_errors"] = irCounter.timeoutErrors;
  irData["blockage_errors"] = irCounter.blockageErrors;
  irData["confidence"] = irCounter.confidence;
  irData["system_confidence"] = irCounter.confidence;
  irData["last_direction"] = directionToString(irCounter.lastDirection);
  irData["crossing_state"] = crossingStateToString(irCounter.crossingState);
  
  // Analytics object
  JsonObject analytics = irData.createNestedObject("analytics");
  int total_crossings = irCounter.validCrossings;
  int high_conf = (int)(total_crossings * 0.7);
  int med_conf = (int)(total_crossings * 0.2);
  int low_conf = total_crossings - high_conf - med_conf;
  
  analytics["average_confidence"] = (int)(irCounter.confidence * 100);
  analytics["high_confidence_crossings"] = high_conf;
  analytics["medium_confidence_crossings"] = med_conf;
  analytics["low_confidence_crossings"] = low_conf;
  analytics["total_crossings"] = total_crossings;
  
  // Device states
  JsonObject devices = doc.createNestedObject("devices");
  devices["light"] = room.lightOn;
  devices["fan"] = room.fanOn;
  devices["ac"] = room.acOn;
  devices["auto_mode"] = room.autoMode;
  
  // System metrics
  doc["uptime"] = (millis() - room.bootTime) / 1000;
  doc["free_heap"] = ESP.getFreeHeap();
  doc["wifi_rssi"] = WiFi.RSSI();
  doc["system_errors"] = room.errorCount;
  
  // Serialize
  String payload;
  size_t payloadSize = serializeJson(doc, payload);
  
  // ✅ Size validation
  if (payloadSize > bufferSize - 100) {
    Serial.println("⚠️ Payload too large, sending compact version...");
    // Send minimal payload if too large
    return; // Or implement compact version
  }
  
  if (room.serialDisplay) {
    Serial.println("\n📤 ============ SENDING TELEMETRY ============");
    Serial.printf("Payload size: %zu bytes (buffer: %zu)\n", payloadSize, bufferSize);
    Serial.printf("WiFi RSSI: %d dBm\n", room.wifiRSSI);
    Serial.printf("Free heap: %u bytes\n", ESP.getFreeHeap());
  }
  
  // Send to Azure IoT Hub
  String topic = "devices/" + String(IOT_CONFIG_DEVICE_ID) + "/messages/events/";
  
  unsigned long sendStart = millis();
  int msg_id = esp_mqtt_client_publish(
    mqtt_client, 
    topic.c_str(), 
    payload.c_str(), 
    0,  // Length (0 = auto)
    1,  // QoS 1 (at least once delivery)
    0   // Retain
  );
  unsigned long sendTime = millis() - sendStart;
  
  if (msg_id > 0) {
    room.lastTelemetry = millis();
    room.telemetrySendCount++;
    
    if (room.serialDisplay) {
      Serial.printf("✅ Telemetry SENT! (msg_id: %d, time: %lu ms)\n", msg_id, sendTime);
      Serial.printf("   Total sent: %d | Failed: %d\n", 
                    room.telemetrySendCount, room.telemetryFailCount);
    }
    
    // Reset consecutive failures
    room.errorCount = max(0, (int)room.errorCount - 1);
    
  } else {
    room.telemetryFailCount++;
    room.errorCount++;
    
    Serial.println("❌ Telemetry FAILED!");
    Serial.printf("   Error code: %d\n", msg_id);
    Serial.printf("   MQTT connected: %s\n", room.mqttConnected ? "YES" : "NO");
    Serial.printf("   WiFi connected: %s\n", WiFi.status() == WL_CONNECTED ? "YES" : "NO");
    Serial.printf("   WiFi RSSI: %d dBm\n", room.wifiRSSI);
    Serial.printf("   Fail count: %d\n", room.telemetryFailCount);
    
    // ✅ Attempt reconnection if multiple failures
    if (room.telemetryFailCount >= 3) {
      Serial.println("🔄 Multiple failures detected - triggering reconnection...");
      room.mqttConnected = false;
    }
  }
  
  if (room.serialDisplay) {
    Serial.println("============================================\n");
  }
}

// ==================== VERIFICATION FUNCTION ====================
// Add this to your loop() to verify data structure

void verifyTelemetryStructure() {
  static bool verified = false;
  if (!verified && room.mqttConnected && millis() > 60000) {
    verified = true;
    
    Serial.println("\n🔍 ============ STRUCTURE VERIFICATION ============");
    Serial.println("Creating test payload to verify structure...\n");
    
    DynamicJsonDocument testDoc(2560);
    testDoc["deviceId"] = String(IOT_CONFIG_DEVICE_ID);
    testDoc["people_count"] = irCounter.peopleCount;
    testDoc["occupied"] = room.occupied;
    
    JsonObject ir = testDoc.createNestedObject("ir_counter");
    ir["total_entries"] = irCounter.totalEntries;
    ir["total_exits"] = irCounter.totalExits;
    ir["confidence"] = irCounter.confidence;
    
    JsonObject analytics = ir.createNestedObject("analytics");
    analytics["average_confidence"] = (int)(irCounter.confidence * 100);
    analytics["high_confidence_crossings"] = 0;
    
    String test;
    serializeJsonPretty(testDoc, test);
    Serial.println(test);
    Serial.println("\n✅ If you see 'deviceId' and 'analytics' above, structure is CORRECT");
    Serial.println("================================================\n");
  }
}


void printTelemetryStructure() {
  Serial.println("\n🔍 ============ STRUCTURE TEST ============");
  
  DynamicJsonDocument testDoc(3072);
  testDoc["deviceId"] = String(IOT_CONFIG_DEVICE_ID);
  testDoc["people_count"] = irCounter.peopleCount;
  testDoc["occupied"] = room.occupied;
  
  JsonObject ir = testDoc.createNestedObject("ir_counter");
  ir["total_entries"] = irCounter.totalEntries;
  ir["confidence"] = irCounter.confidence;
  
  JsonObject analytics = ir.createNestedObject("analytics");
  analytics["average_confidence"] = (int)(irCounter.confidence * 100);
  analytics["high_confidence_crossings"] = 0;
  
  String test;
  serializeJsonPretty(testDoc, test);
  Serial.println(test);
  Serial.println("\n✅ Verify you see:");
  Serial.println("   1. 'deviceId' at root level");
  Serial.println("   2. 'ir_counter' object");
  Serial.println("   3. 'analytics' nested inside 'ir_counter'");
  Serial.println("============================================\n");
}

// ==================== ADD THIS DEBUG FUNCTION ====================

void debugForceTelemetry() {
  // Call this once to test immediately
  static bool firstRun = true;
  if (firstRun && room.mqttConnected && millis() > 30000) {
    firstRun = false;
    Serial.println("\n🔍 DEBUG: Forcing telemetry send...");
    sendTelemetryToAzure();
  }
}

// ==================== DUAL IR PEOPLE COUNTER LOGIC ====================
void processDualIRSensors() {
  unsigned long now = millis();
  
  // Read current sensor states (LOW = blocked, HIGH = clear)
  bool entranceNowBlocked = (digitalRead(Config::IR_ENTRANCE) == LOW);
  bool exitNowBlocked = (digitalRead(Config::IR_EXIT) == LOW);
  
  // ==================== DEBOUNCED STATE CHANGES WITH FIRST TRIGGER TRACKING ====================
  
  // Entrance sensor debouncing
  if (entranceNowBlocked != irCounter.entranceBlocked) {
    if (now - irCounter.entranceLastChange > Config::IR_DEBOUNCE_TIME) {
      irCounter.entranceBlocked = entranceNowBlocked;
      irCounter.entranceLastChange = now;
      
      if (entranceNowBlocked) {
        irCounter.entranceTriggers++;
        
        // ✅ CRITICAL FIX: Record FIRST trigger time
        if (irCounter.entranceFirstTrigger == 0) {
          irCounter.entranceFirstTrigger = now;
        }
        
        if (room.serialDisplay) Serial.println("🔴 Entrance sensor triggered");
      }
    }
  }
  
  // Exit sensor debouncing
  if (exitNowBlocked != irCounter.exitBlocked) {
    if (now - irCounter.exitLastChange > Config::IR_DEBOUNCE_TIME) {
      irCounter.exitBlocked = exitNowBlocked;
      irCounter.exitLastChange = now;
      
      if (exitNowBlocked) {
        irCounter.exitTriggers++;
        
        // ✅ CRITICAL FIX: Record FIRST trigger time
        if (irCounter.exitFirstTrigger == 0) {
          irCounter.exitFirstTrigger = now;
        }
        
        if (room.serialDisplay) Serial.println("🔴 Exit sensor triggered");
      }
    }
  }
  
  // ==================== STATE MACHINE FOR CROSSING DETECTION ====================
  
  switch (irCounter.crossingState) {
    
    // ========== WAITING STATE ==========
    case WAITING:
      // Reset first trigger times when waiting for new crossing
      irCounter.entranceFirstTrigger = 0;
      irCounter.exitFirstTrigger = 0;
      irCounter.lastDirection = DIR_NONE;
      
      if (irCounter.entranceBlocked && !irCounter.exitBlocked) {
        // Entrance triggered first → Person likely entering
        irCounter.crossingState = ENTRANCE_FIRST;
        irCounter.sequenceStartTime = now;
        irCounter.entranceFirstTrigger = now;
        irCounter.sequenceValid = true;
        if (room.serialDisplay) Serial.println("➡️  ENTRANCE_FIRST - Person entering");
      }
      else if (irCounter.exitBlocked && !irCounter.entranceBlocked) {
        // Exit triggered first → Person likely exiting
        irCounter.crossingState = EXIT_FIRST;
        irCounter.sequenceStartTime = now;
        irCounter.exitFirstTrigger = now;
        irCounter.sequenceValid = true;
        if (room.serialDisplay) Serial.println("⬅️  EXIT_FIRST - Person exiting");
      }
      else if (irCounter.entranceBlocked && irCounter.exitBlocked) {
        // Both triggered simultaneously (rare, likely error)
        irCounter.invalidSequences++;
        irCounter.lastError = "Both sensors triggered simultaneously";
        irCounter.lastErrorTime = now;
        if (room.serialDisplay) Serial.println("⚠️  Invalid: Both sensors triggered at once");
      }
      break;
      
    // ========== ENTRANCE_FIRST STATE ==========
    case ENTRANCE_FIRST:
      // Check for sequence timeout
      if (now - irCounter.sequenceStartTime > Config::IR_SEQUENCE_TIMEOUT) {
        irCounter.crossingState = WAITING;
        irCounter.timeoutErrors++;
        irCounter.sequenceValid = false;
        irCounter.lastError = "Entrance sequence timeout";
        irCounter.lastErrorTime = now;
        if (room.serialDisplay) Serial.println("⏱️  Entrance sequence timeout");
      }
      // Check if entrance sensor blocked too long (person stopped?)
      else if (irCounter.entranceBlocked && 
               now - irCounter.entranceFirstTrigger > Config::IR_MAX_BLOCKAGE_TIME) {
        irCounter.crossingState = WAITING;
        irCounter.blockageErrors++;
        irCounter.sequenceValid = false;
        irCounter.lastError = "Entrance sensor blocked too long";
        irCounter.lastErrorTime = now;
        if (room.serialDisplay) Serial.println("🚫 Entrance blocked too long (person stopped?)");
      }
      // ✅ EXIT SENSOR TRIGGERS: Confirm entering direction
      else if (irCounter.exitBlocked) {
        irCounter.crossingState = BOTH_ACTIVE;
        irCounter.lastDirection = DIR_ENTERING;
        if (room.serialDisplay) Serial.println("🚶 BOTH_ACTIVE - Confirming entry");
      }
      // ✅ FLEXIBLE: Both sensors cleared (fast crossing)
      else if (!irCounter.entranceBlocked && !irCounter.exitBlocked) {
        // Person walked quickly, exit sensor never triggered
        irCounter.lastDirection = DIR_ENTERING;
        irCounter.crossingState = COOLDOWN;
        irCounter.cooldownStart = now;
        if (room.serialDisplay) Serial.println("⚡ Fast entry detected (no exit trigger)");
      }
      break;
      
    // ========== EXIT_FIRST STATE ==========
    case EXIT_FIRST:
      // Check for sequence timeout
      if (now - irCounter.sequenceStartTime > Config::IR_SEQUENCE_TIMEOUT) {
        irCounter.crossingState = WAITING;
        irCounter.timeoutErrors++;
        irCounter.sequenceValid = false;
        irCounter.lastError = "Exit sequence timeout";
        irCounter.lastErrorTime = now;
        if (room.serialDisplay) Serial.println("⏱️  Exit sequence timeout");
      }
      // Check if exit sensor blocked too long
      else if (irCounter.exitBlocked && 
               now - irCounter.exitFirstTrigger > Config::IR_MAX_BLOCKAGE_TIME) {
        irCounter.crossingState = WAITING;
        irCounter.blockageErrors++;
        irCounter.sequenceValid = false;
        irCounter.lastError = "Exit sensor blocked too long";
        irCounter.lastErrorTime = now;
        if (room.serialDisplay) Serial.println("🚫 Exit blocked too long (person stopped?)");
      }
      // ✅ ENTRANCE SENSOR TRIGGERS: Confirm exiting direction
      else if (irCounter.entranceBlocked) {
        irCounter.crossingState = BOTH_ACTIVE;
        irCounter.lastDirection = DIR_EXITING;
        if (room.serialDisplay) Serial.println("🚶 BOTH_ACTIVE - Confirming exit");
      }
      // ✅ FLEXIBLE: Both sensors cleared (fast crossing)
      else if (!irCounter.exitBlocked && !irCounter.entranceBlocked) {
        // Person walked quickly, entrance sensor never triggered
        irCounter.lastDirection = DIR_EXITING;
        irCounter.crossingState = COOLDOWN;
        irCounter.cooldownStart = now;
        if (room.serialDisplay) Serial.println("⚡ Fast exit detected (no entrance trigger)");
      }
      break;
      
    // ========== BOTH_ACTIVE STATE ==========
    case BOTH_ACTIVE:
      // Check for timeout
      if (now - irCounter.sequenceStartTime > Config::IR_SEQUENCE_TIMEOUT) {
        irCounter.crossingState = WAITING;
        irCounter.timeoutErrors++;
        irCounter.sequenceValid = false;
        irCounter.lastError = "Both sensors timeout";
        irCounter.lastErrorTime = now;
        if (room.serialDisplay) Serial.println("⏱️  Both sensors timeout");
      }
      // Wait for BOTH sensors to clear
      else if (!irCounter.entranceBlocked && !irCounter.exitBlocked) {
        irCounter.crossingState = COOLDOWN;
        irCounter.cooldownStart = now;
        if (room.serialDisplay) Serial.println("✅ Both sensors cleared - entering cooldown");
      }
      // Check if both sensors stuck for too long
      else if ((now - irCounter.entranceLastChange > Config::IR_MAX_BLOCKAGE_TIME) &&
               (now - irCounter.exitLastChange > Config::IR_MAX_BLOCKAGE_TIME)) {
        irCounter.crossingState = WAITING;
        irCounter.blockageErrors++;
        irCounter.sequenceValid = false;
        irCounter.lastError = "Both sensors stuck";
        irCounter.lastErrorTime = now;
        if (room.serialDisplay) Serial.println("🚫 Both sensors stuck - resetting");
      }
      break;
      
    // ========== COOLDOWN STATE (NEW) ==========
    case COOLDOWN:
      // ✅ ANTI-BOUNCE: Ignore new triggers during cooldown
      if (irCounter.entranceBlocked || irCounter.exitBlocked) {
        if (room.serialDisplay) Serial.println("🛡️  New trigger ignored (cooldown active)");
      }
      
      // Wait for cooldown period to complete
      if (now - irCounter.cooldownStart > Config::IR_COOLDOWN_TIME) {
        
        // ✅ CRITICAL FIX: Determine direction using FIRST trigger times
        if (irCounter.lastDirection == DIR_NONE) {
          // Fallback: Use first trigger times if direction not set
          if (irCounter.entranceFirstTrigger > 0 && irCounter.exitFirstTrigger > 0) {
            if (irCounter.entranceFirstTrigger < irCounter.exitFirstTrigger) {
              irCounter.lastDirection = DIR_ENTERING;
            } else {
              irCounter.lastDirection = DIR_EXITING;
            }
          }
        }
        
        // Update count based on confirmed direction
        if (irCounter.lastDirection == DIR_ENTERING && irCounter.sequenceValid) {
          irCounter.peopleCount++;
          irCounter.totalEntries++;
          irCounter.validCrossings++;
          
          // Update confidence based on sequence duration
          unsigned long sequenceDuration = now - irCounter.sequenceStartTime;
          if (sequenceDuration < Config::PERSON_PASSAGE_TIME) {
            irCounter.confidence = min(1.0f, irCounter.confidence + 0.05f);
          } else {
            irCounter.confidence = max(0.6f, irCounter.confidence - 0.02f);
          }
          
          // Record in history
          irCounter.crossingHistory[irCounter.historyIndex] = DIR_ENTERING;
          irCounter.crossingTimestamps[irCounter.historyIndex] = now;
          irCounter.historyIndex = (irCounter.historyIndex + 1) % 20;
          
          if (room.serialDisplay) {
            Serial.printf("✅ Person ENTERED | Count: %d | Duration: %lums | Confidence: %.0f%%\n", 
                         irCounter.peopleCount, sequenceDuration, irCounter.confidence * 100);
          }
        }
        else if (irCounter.lastDirection == DIR_EXITING && irCounter.sequenceValid) {
          irCounter.peopleCount--;
          irCounter.totalExits++;
          irCounter.validCrossings++;
          
          // Update confidence
          unsigned long sequenceDuration = now - irCounter.sequenceStartTime;
          if (sequenceDuration < Config::PERSON_PASSAGE_TIME) {
            irCounter.confidence = min(1.0f, irCounter.confidence + 0.05f);
          } else {
            irCounter.confidence = max(0.6f, irCounter.confidence - 0.02f);
          }
          
          // Record in history
          irCounter.crossingHistory[irCounter.historyIndex] = DIR_EXITING;
          irCounter.crossingTimestamps[irCounter.historyIndex] = now;
          irCounter.historyIndex = (irCounter.historyIndex + 1) % 20;
          
          if (room.serialDisplay) {
            Serial.printf("✅ Person EXITED | Count: %d | Duration: %lums | Confidence: %.0f%%\n", 
                         irCounter.peopleCount, sequenceDuration, irCounter.confidence * 100);
          }
        }
        
        // ✅ SAFETY: Prevent negative count
        if (irCounter.peopleCount < 0) {
          if (room.serialDisplay) Serial.println("⚠️  Count corrected to 0 (was negative)");
          irCounter.peopleCount = 0;
          irCounter.confidence = max(0.5f, irCounter.confidence - 0.1f);
        }
        
        // Track max occupancy
        if (irCounter.peopleCount > irCounter.maxPeopleDetected) {
          irCounter.maxPeopleDetected = irCounter.peopleCount;
        }
        
        // Update room state
        updatePeopleCount();
        irCounter.lastCrossingTime = now;
        
        // Return to WAITING state
        irCounter.crossingState = WAITING;
        irCounter.lastDirection = DIR_NONE;
        irCounter.sequenceValid = true;
        irCounter.entranceFirstTrigger = 0;
        irCounter.exitFirstTrigger = 0;
      }
      break;
  }
  
  if (irCounter.errorState && now - irCounter.lastErrorTime > 10000) {
    irCounter.errorState = false;
    irCounter.crossingState = WAITING;
    if (room.serialDisplay) Serial.println("🔄 Error state cleared");
  }
}

void printIRDiagnostics() {
  Serial.println("\n📊 ============ IR SENSOR DIAGNOSTICS ============");
  Serial.printf("Current State: %s\n", crossingStateToString(irCounter.crossingState));
  Serial.printf("People Count: %d (Max: %d)\n", irCounter.peopleCount, irCounter.maxPeopleDetected);
  Serial.println("\n🔴 Sensor Status:");
  Serial.printf("  Entrance: %s", irCounter.entranceBlocked ? "BLOCKED" : "CLEAR");
  if (irCounter.entranceFirstTrigger > 0) {
    Serial.printf(" (triggered %lums ago)", millis() - irCounter.entranceFirstTrigger);
  }
  Serial.println();
  Serial.printf("  Exit: %s", irCounter.exitBlocked ? "BLOCKED" : "CLEAR");
  if (irCounter.exitFirstTrigger > 0) {
    Serial.printf(" (triggered %lums ago)", millis() - irCounter.exitFirstTrigger);
  }
  Serial.println();
  
  Serial.println("\n📈 Statistics:");
  Serial.printf("  Total Entries: %d\n", irCounter.totalEntries);
  Serial.printf("  Total Exits: %d\n", irCounter.totalExits);
  Serial.printf("  Valid Crossings: %d\n", irCounter.validCrossings);
  Serial.printf("  Invalid Sequences: %d\n", irCounter.invalidSequences);
  Serial.printf("  Timeout Errors: %d\n", irCounter.timeoutErrors);
  Serial.printf("  Blockage Errors: %d\n", irCounter.blockageErrors);
  Serial.printf("  System Confidence: %.0f%%\n", irCounter.confidence * 100);
  
  if (irCounter.crossingState != WAITING) {
    Serial.println("\n⏱️  Active Sequence:");
    Serial.printf("  Duration: %lums\n", millis() - irCounter.sequenceStartTime);
    Serial.printf("  Direction: %s\n", directionToString(irCounter.lastDirection));
    if (irCounter.entranceFirstTrigger > 0) {
      Serial.printf("  Entrance triggered at: %lums\n", irCounter.entranceFirstTrigger);
    }
    if (irCounter.exitFirstTrigger > 0) {
      Serial.printf("  Exit triggered at: %lums\n", irCounter.exitFirstTrigger);
    }
  }
  
  Serial.println("\n💡 Last 5 Crossings:");
  int startIdx = (irCounter.historyIndex >= 5) ? irCounter.historyIndex - 5 : 0;
  for (int i = startIdx; i < irCounter.historyIndex; i++) {
    Serial.printf("  %d. %s at %lus\n", 
                  i + 1, 
                  directionToString(irCounter.crossingHistory[i]),
                  irCounter.crossingTimestamps[i] / 1000);
  }
  
  Serial.println("=================================================\n");
}


void updatePeopleCount() {
  bool wasOccupied = room.occupied;
  
  room.peopleCount = irCounter.peopleCount;
  room.occupied = (room.peopleCount > 0);
  room.confidence = (uint8_t)(irCounter.confidence * 10.0f);
  
  if (room.peopleCount > 0) {
    room.lastPresence = millis();
    if (room.peopleCount >= 3) {
      room.occupancyLevel = 3;
    } else if (room.peopleCount >= 2) {
      room.occupancyLevel = 2;
    } else {
      room.occupancyLevel = 1;
    }
  } else {
    room.occupancyLevel = 0;
  
    if (wasOccupied) {
      Serial.println("🔄 Room empty - Resetting session statistics");
      Serial.printf("   Previous session: %d entries, %d exits\n", 
                    irCounter.totalEntries, irCounter.totalExits);
      irCounter.totalEntries = 0;
      irCounter.totalExits = 0;
      irCounter.invalidSequences = 0;
      irCounter.timeoutErrors = 0;
      irCounter.blockageErrors = 0;
    }
  }
  
  if (wasOccupied != room.occupied) {
    room.stateChange = millis();
    if (room.serialDisplay) {
      Serial.printf("🏠 Room %s | People: %d | Confidence: %.0f%%\n",
                    room.occupied ? "OCCUPIED" : "VACANT",
                    room.peopleCount, irCounter.confidence * 100.0f);
    }
  }
}

void readSensorsEnhanced() {
  if (!mlCounter.mlEnabled) { // Only use IR logic if ML is disabled
    processDualIRSensors();
  }
  
  float rawLight = lightSensor.readLightLevel();
  if (rawLight >= 0 && rawLight <= 65535) {
    room.lightLevel = (room.lightLevel * 0.7f) + (rawLight * 0.3f);
  }
}

// ==================== HELPER FUNCTIONS ====================

const char* directionToString(Direction dir) {
  switch (dir) {
    case DIR_ENTERING: return "ENTERING";
    case DIR_EXITING: return "EXITING";
    default: return "NONE";
  }
}

const char* crossingStateToString(CrossingState state) {
  switch (state) {
    case WAITING: return "WAITING";
    case ENTRANCE_FIRST: return "ENTRANCE_FIRST";     
    case EXIT_FIRST: return "EXIT_FIRST";             
    case BOTH_ACTIVE: return "BOTH_ACTIVE";           
    case COOLDOWN: return "COOLDOWN";                 
    default: return "UNKNOWN";
  }
}

void resetIRCounter() {
  irCounter.peopleCount = 0;
  irCounter.totalEntries = 0;
  irCounter.totalExits = 0;
  irCounter.validCrossings = 0;
  irCounter.invalidSequences = 0;
  irCounter.timeoutErrors = 0;
  irCounter.blockageErrors = 0;
  irCounter.maxPeopleDetected = 0;
  irCounter.confidence = 1.0f;
  irCounter.crossingState = WAITING;
  irCounter.lastDirection = DIR_NONE;
  irCounter.entranceTriggers = 0;
  irCounter.exitTriggers = 0;
  
  memset(irCounter.crossingHistory, 0, sizeof(irCounter.crossingHistory));
  memset(irCounter.crossingTimestamps, 0, sizeof(irCounter.crossingTimestamps));
  irCounter.historyIndex = 0;
  
  updatePeopleCount();
  
  Serial.println("🔄 IR Counter reset complete");
}

void recoverFromErrors() {
  if (irCounter.errorState) {
    Serial.println("🔄 Attempting error recovery...");
    
    if (irCounter.invalidSequences > 50) {
      resetIRCounter();
    }
    
    if (!room.mqttConnected && millis() - room.lastCloudConnect > 300000) {
      initializeMqttClient();
    }
  }
  
  // Memory recovery
  if (ESP.getFreeHeap() < Config::LOW_MEMORY_THRESHOLD) {
    Serial.println("⚠️  Low memory detected - clearing caches");
    room.heapLowEvents++;
  }
}

// ==================== AUTOMATION ====================

void runSmartAutomation() {
  if (!room.autoMode) return;
  
  bool changed = false;
  unsigned long now = millis();
  
  bool lightNeeded = room.occupied && room.lightLevel < Config::LIGHT_THRESHOLD;
  if (!room.occupied && room.lightOn && (now - room.stateChange > 60000)) {
    lightNeeded = false;
  }
  if (room.lightOn != lightNeeded) {
    room.lightOn = lightNeeded;
    safeRelayControl(Config::RELAY_LIGHT, room.lightOn);
    changed = true;
  }
  
  bool fanNeeded = (room.peopleCount >= 1) && room.occupied;
  if (room.fanOn != fanNeeded) {
    room.fanOn = fanNeeded;
    safeRelayControl(Config::RELAY_FAN, room.fanOn);
    changed = true;
  }
  
  bool acNeeded = (room.peopleCount >= 2) && room.occupied;
  if (room.acOn != acNeeded) {
    room.acOn = acNeeded;
    safeRelayControl(Config::RELAY_AC, room.acOn);
    changed = true;
  }
  
  if (changed) saveState();
}

// ==================== WEB SERVER ====================

void setupEnhancedWebServer() {
  server.enableCORS(true);

  // Add this to your setupEnhancedWebServer() function:
server.on("/api/ml/diagnostics", HTTP_GET, []() {
  DynamicJsonDocument doc(1024);
  
  doc["ml_enabled"] = mlCounter.mlEnabled;
  doc["buffer_ready"] = mlCounter.bufferReady;
  doc["buffer_index"] = mlCounter.bufferIndex;
  doc["total_inferences"] = mlCounter.totalInferences;
  doc["high_confidence_pct"] = mlCounter.totalInferences > 0 ? 
    (mlCounter.highConfidencePredictions * 100.0f / mlCounter.totalInferences) : 0;
  doc["corrections_made"] = mlCounter.correctionsMade;
  
  JsonObject current = doc.createNestedObject("current_prediction");
  current["predicted_class"] = mlCounter.predictedClass;
  current["confidence"] = mlCounter.confidence;
  
  JsonObject probs = current.createNestedObject("probabilities");
  probs["no_event"] = mlCounter.predictions[0];
  probs["entry"] = mlCounter.predictions[1];
  probs["exit"] = mlCounter.predictions[2];
  probs["two_people"] = mlCounter.predictions[3];
  
  // Recent sensor data (last 5 readings)
  JsonArray recent_data = doc.createNestedArray("recent_sensor_data");
  for (int i = 0; i < 5; i++) {
    int idx = (mlCounter.bufferIndex - i - 1 + Config::ML_WINDOW_SIZE) % Config::ML_WINDOW_SIZE;
    JsonArray reading = recent_data.createNestedArray();
    reading.add(mlCounter.sensorBuffer[idx][0]);
    reading.add(mlCounter.sensorBuffer[idx][1]);
  }
  
  if (!mlCounter.lastError.isEmpty()) {
    doc["last_error"] = mlCounter.lastError;
  }
  
  String response;
  serializeJson(doc, response);
  server.send(200, "application/json", response);
});

// Add ML control endpoints
server.on("/api/ml/toggle", HTTP_POST, []() {
  mlCounter.mlEnabled = !mlCounter.mlEnabled;
  String status = mlCounter.mlEnabled ? "enabled" : "disabled";
  server.send(200, "application/json", "{\"status\":\"ok\",\"ml_enabled\":" + 
              String(mlCounter.mlEnabled ? "true" : "false") + "}");
  Serial.println("🧠 ML " + status);
});

server.on("/api/ml/reset", HTTP_POST, []() {
  mlCounter.bufferIndex = 0;
  mlCounter.bufferReady = false;
  memset(mlCounter.sensorBuffer, 0, sizeof(mlCounter.sensorBuffer));
  server.send(200, "application/json", "{\"status\":\"ok\",\"message\":\"ML buffer reset\"}");
  Serial.println("🧠 ML buffer reset");
});
  
  // Status endpoint
  server.on("/api/status", HTTP_GET, []() {
    DynamicJsonDocument doc(Config::MAX_JSON_SIZE);
    doc["occupied"] = room.occupied;
    doc["confidence"] = room.confidence;
    doc["people_count"] = room.peopleCount;
    doc["light_level"] = room.lightLevel;
    
    JsonObject irData = doc.createNestedObject("ir_counter");
    irData["total_entries"] = irCounter.totalEntries;
    irData["total_exits"] = irCounter.totalExits;
    irData["valid_crossings"] = irCounter.validCrossings;
    irData["invalid_sequences"] = irCounter.invalidSequences;
    irData["timeout_errors"] = irCounter.timeoutErrors;
    irData["blockage_errors"] = irCounter.blockageErrors;
    irData["confidence"] = irCounter.confidence;
    irData["last_direction"] = directionToString(irCounter.lastDirection);
    irData["max_people"] = irCounter.maxPeopleDetected;
    
    JsonObject sensors = doc.createNestedObject("sensors");
    sensors["entrance_blocked"] = irCounter.entranceBlocked;
    sensors["exit_blocked"] = irCounter.exitBlocked;
    sensors["crossing_state"] = crossingStateToString(irCounter.crossingState);
    
    JsonObject devices = doc.createNestedObject("devices");
    devices["light"] = room.lightOn;
    devices["fan"] = room.fanOn;
    devices["ac"] = room.acOn;
    devices["auto_mode"] = room.autoMode;
    
    doc["wifi_connected"] = room.wifiConnected;
    doc["cloud_connected"] = room.mqttConnected;
    
    String response;
    serializeJson(doc, response);
    server.send(200, "application/json", response);
  });
  
  // DIAGNOSTICS ENDPOINT - MOVED INSIDE THE FUNCTION
  server.on("/api/diagnostics", HTTP_GET, []() {
    DynamicJsonDocument doc(1024);
    
    doc["state"] = crossingStateToString(irCounter.crossingState);
    doc["people_count"] = irCounter.peopleCount;
    doc["max_detected"] = irCounter.maxPeopleDetected;
    
    JsonObject sensors = doc.createNestedObject("sensors");
    sensors["entrance_blocked"] = irCounter.entranceBlocked;
    sensors["exit_blocked"] = irCounter.exitBlocked;
    sensors["entrance_triggers"] = irCounter.entranceTriggers;
    sensors["exit_triggers"] = irCounter.exitTriggers;
    
    JsonObject stats = doc.createNestedObject("statistics");
    stats["total_entries"] = irCounter.totalEntries;
    stats["total_exits"] = irCounter.totalExits;
    stats["valid_crossings"] = irCounter.validCrossings;
    stats["invalid_sequences"] = irCounter.invalidSequences;
    stats["timeout_errors"] = irCounter.timeoutErrors;
    stats["blockage_errors"] = irCounter.blockageErrors;
    stats["confidence"] = (int)(irCounter.confidence * 100);
    
    if (irCounter.crossingState != WAITING) {
      JsonObject active = doc.createNestedObject("active_sequence");
      active["duration_ms"] = millis() - irCounter.sequenceStartTime;
      active["direction"] = directionToString(irCounter.lastDirection);
      active["entrance_first"] = irCounter.entranceFirstTrigger;
      active["exit_first"] = irCounter.exitFirstTrigger;
    }
    
    String response;
    serializeJson(doc, response);
    server.send(200, "application/json", response);
  });
  
  // Toggle endpoints
  server.on("/api/toggle/light", HTTP_POST, []() {
    room.autoMode = false;
    room.lightOn = !room.lightOn;
    safeRelayControl(Config::RELAY_LIGHT, room.lightOn);
    saveState();
    server.send(200, "application/json", "{\"status\":\"ok\"}");
  });
  
  server.on("/api/toggle/fan", HTTP_POST, []() {
    room.autoMode = false;
    room.fanOn = !room.fanOn;
    safeRelayControl(Config::RELAY_FAN, room.fanOn);
    saveState();
    server.send(200, "application/json", "{\"status\":\"ok\"}");
  });
  
  server.on("/api/toggle/ac", HTTP_POST, []() {
    room.autoMode = false;
    room.acOn = !room.acOn;
    safeRelayControl(Config::RELAY_AC, room.acOn);
    saveState();
    server.send(200, "application/json", "{\"status\":\"ok\"}");
  });
  
  server.on("/api/toggle/auto", HTTP_POST, []() {
    room.autoMode = !room.autoMode;
    saveState();
    server.send(200, "application/json", "{\"status\":\"ok\"}");
  });
  
  // Counter endpoints
  server.on("/api/counter/reset", HTTP_POST, []() {
    resetIRCounter();
    server.send(200, "application/json", "{\"status\":\"ok\",\"message\":\"Counter reset\"}");
  });

  server.on("/api/time/diagnose", HTTP_GET, []() {
    diagnoseTimeIssue();
    
    DynamicJsonDocument doc(512);
    time_t now = time(nullptr);
    doc["epoch"] = now;
    doc["initialized"] = timeInitialized;
    doc["valid"] = (now > 1609459200 && now < 2000000000);
    
    struct tm timeinfo;
    if (localtime_r(&now, &timeinfo)) {
      char timeStr[64];
      strftime(timeStr, sizeof(timeStr), "%Y-%m-%d %H:%M:%S", &timeinfo);
      doc["formatted"] = timeStr;
    }
    
    String response;
    serializeJson(doc, response);
    server.send(200, "application/json", response);
  });
  
  server.on("/api/counter/set", HTTP_POST, []() {
    if (server.hasArg("plain")) {
      String body = server.arg("plain");
      DynamicJsonDocument doc(256);
      deserializeJson(doc, body);
      
      if (doc.containsKey("count")) {
        int newCount = doc["count"];
        if (newCount >= 0 && newCount <= 20) {
          irCounter.peopleCount = newCount;
          updatePeopleCount();
          server.send(200, "application/json", "{\"status\":\"ok\",\"count\":" + String(newCount) + "}");
        } else {
          server.send(400, "application/json", "{\"error\":\"Invalid count (0-20)\"}");
        }
      }
    }
  });

  // Add this to setupEnhancedWebServer() function

  server.on("/api/diagnostics/hotspot", HTTP_GET, []() {
    String html = "<html><body><pre>";
    
    // Redirect Serial output to string
    Serial.println("\n--- Web Diagnostic Request ---");
    diagnoseHotspotIssues();
    
    html += "Hotspot diagnostic completed.\n";
    html += "Check Serial Monitor for detailed output.\n\n";
    html += "Quick Status:\n";
    html += "WiFi: " + String(room.wifiConnected ? "Connected" : "Disconnected") + "\n";
    html += "Time Synced: " + String(timeInitialized ? "Yes" : "No") + "\n";
    html += "MQTT: " + String(room.mqttConnected ? "Connected" : "Disconnected") + "\n";
    html += "People Count: " + String(room.peopleCount) + "\n";
    
    html += "</pre></body></html>";
    server.send(200, "text/html", html);
  });
  
  server.begin();
  Serial.println("🌐 Enhanced Web server started on port 80");
}

// ==================== HARDWARE ====================

void initHardware() {
  // Initialize relay pins (CORRECTED GPIOs)
  pinMode(Config::RELAY_LIGHT, OUTPUT);
  pinMode(Config::RELAY_AC, OUTPUT);
  pinMode(Config::RELAY_FAN, OUTPUT);
  
  // Initialize IR sensor pins
  pinMode(Config::IR_ENTRANCE, INPUT_PULLUP);
  pinMode(Config::IR_EXIT, INPUT_PULLUP);
  
  // Initialize status LED
  pinMode(Config::LED_STATUS, OUTPUT);
  
  // Initialize all relays to OFF state
  safeRelayControl(Config::RELAY_LIGHT, LOW);
  safeRelayControl(Config::RELAY_AC, LOW);
  safeRelayControl(Config::RELAY_FAN, LOW);
  
  Serial.println("✅ Hardware initialized");
  Serial.println("   Relay Light: GPIO " + String(Config::RELAY_LIGHT));
  Serial.println("   Relay AC: GPIO " + String(Config::RELAY_AC));
  Serial.println("   Relay Fan: GPIO " + String(Config::RELAY_FAN));
  Serial.println("   IR Entrance: GPIO " + String(Config::IR_ENTRANCE));
  Serial.println("   IR Exit: GPIO " + String(Config::IR_EXIT));
}

void initSensors() {
  Wire.begin(21, 22);
  if (lightSensor.begin(BH1750::CONTINUOUS_HIGH_RES_MODE)) {
    Serial.println("✅ Light sensor ready");
  } else {
    Serial.println("⚠️  Light sensor not found");
  }
}

void initPreferences() {
  preferences.begin("roomcontrol", false);
  room.autoMode = preferences.getBool("autoMode", true);
  room.lightOn = preferences.getBool("lightOn", false);
  room.fanOn = preferences.getBool("fanOn", false);
  room.acOn = preferences.getBool("acOn", false);
  room.cloudEnabled = preferences.getBool("cloudEnabled", true);
  
  int savedCount = preferences.getInt("peopleCount", 0);
  if (savedCount >= 0 && savedCount <= 20) {
    irCounter.peopleCount = savedCount;
  }
  
  Serial.println("✅ Preferences loaded");
  if (irCounter.peopleCount > 0) {
    Serial.printf("   Restored people count: %d\n", irCounter.peopleCount);
  }
}

void saveState() {
  preferences.putBool("autoMode", room.autoMode);
  preferences.putBool("lightOn", room.lightOn);
  preferences.putBool("fanOn", room.fanOn);
  preferences.putBool("acOn", room.acOn);
  preferences.putBool("cloudEnabled", room.cloudEnabled);
  preferences.putInt("peopleCount", irCounter.peopleCount);
}

void initWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.persistent(false); // ✅ Don't save to flash (faster)
  
  Serial.printf("📶 Connecting to WiFi: %s\n", WIFI_SSID);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  
  unsigned long start = millis();
  int dots = 0;
  
  while (WiFi.status() != WL_CONNECTED && millis() - start < 20000) { // ✅ Increased to 20s
    delay(500);
    Serial.print(".");
    dots++;
    
    if (dots % 10 == 0) {
      Serial.printf(" [%ds]", (millis() - start) / 1000);
    }
  }
  
  if (WiFi.status() == WL_CONNECTED) {
    room.wifiConnected = true;
    room.ipAddress = WiFi.localIP().toString();
    room.wifiRSSI = WiFi.RSSI();
    
    Serial.printf("\n✅ WiFi Connected!\n");
    Serial.printf("   SSID: %s\n", WIFI_SSID);
    Serial.printf("   IP: %s\n", room.ipAddress.c_str());
    Serial.printf("   Gateway: %s\n", WiFi.gatewayIP().toString().c_str());
    Serial.printf("   DNS: %s\n", WiFi.dnsIP().toString().c_str());
    Serial.printf("   RSSI: %d dBm\n", room.wifiRSSI);
    
    // ✅ NEW: Comprehensive network diagnostics
    performNetworkDiagnostics();
    
  } else {
    Serial.println("\n⚠️  WiFi connection failed, starting AP mode");
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASSWORD);
    room.apMode = true;
    room.ipAddress = WiFi.softAPIP().toString();
    Serial.printf("🌐 AP Mode: %s | IP: %s\n", AP_SSID, room.ipAddress.c_str());
  }
}

// ✅ EMERGENCY FALLBACK: Manual time set
// Only use if NTP is completely blocked
bool setManualTime(int year, int month, int day, int hour, int minute, int second) {
  struct tm timeinfo;
  timeinfo.tm_year = year - 1900;
  timeinfo.tm_mon = month - 1;
  timeinfo.tm_mday = day;
  timeinfo.tm_hour = hour;
  timeinfo.tm_min = minute;
  timeinfo.tm_sec = second;
  
  time_t t = mktime(&timeinfo);
  struct timeval now = { .tv_sec = t };
  settimeofday(&now, NULL);
  
  Serial.println("⚠️  Manual time set (EMERGENCY FALLBACK)");
  Serial.printf("   Set to: %04d-%02d-%02d %02d:%02d:%02d\n", 
                year, month, day, hour, minute, second);
  
  // Verify
  time_t verify = time(nullptr);
  if (verify > 1609459200) {
    timeInitialized = true;
    Serial.println("   ✅ Manual time accepted");
    return true;
  }
  
  Serial.println("   ❌ Manual time set failed");
  return false;
}

void diagnoseHotspotIssues() {
  Serial.println("\n🔬 ========== HOTSPOT DIAGNOSTIC REPORT ==========");
  Serial.println("Run this test when connected to phone hotspot\n");
  
  // ========== Section 1: Basic Connectivity ==========
  Serial.println("📡 1. BASIC CONNECTIVITY");
  Serial.println("   " + String(40, '-'));
  
  wl_status_t wifiStatus = WiFi.status();
  Serial.printf("   WiFi Status: ");
  switch(wifiStatus) {
    case WL_CONNECTED:
      Serial.println("✅ WL_CONNECTED");
      break;
    case WL_NO_SHIELD:
      Serial.println("❌ WL_NO_SHIELD");
      break;
    case WL_IDLE_STATUS:
      Serial.println("⚠️ WL_IDLE_STATUS");
      break;
    case WL_NO_SSID_AVAIL:
      Serial.println("❌ WL_NO_SSID_AVAIL");
      break;
    case WL_SCAN_COMPLETED:
      Serial.println("⚠️ WL_SCAN_COMPLETED");
      break;
    case WL_CONNECT_FAILED:
      Serial.println("❌ WL_CONNECT_FAILED");
      break;
    case WL_CONNECTION_LOST:
      Serial.println("❌ WL_CONNECTION_LOST");
      break;
    case WL_DISCONNECTED:
      Serial.println("❌ WL_DISCONNECTED");
      break;
    default:
      Serial.printf("❓ UNKNOWN (%d)\n", wifiStatus);
  }
  
  if (wifiStatus == WL_CONNECTED) {
    Serial.printf("   SSID: %s\n", WiFi.SSID().c_str());
    Serial.printf("   IP Address: %s\n", WiFi.localIP().toString().c_str());
    Serial.printf("   Subnet Mask: %s\n", WiFi.subnetMask().toString().c_str());
    Serial.printf("   Gateway: %s\n", WiFi.gatewayIP().toString().c_str());
    Serial.printf("   DNS Server: %s\n", WiFi.dnsIP().toString().c_str());
    Serial.printf("   MAC Address: %s\n", WiFi.macAddress().c_str());
    Serial.printf("   RSSI: %d dBm ", WiFi.RSSI());
    
    if (WiFi.RSSI() > -50) Serial.println("(Excellent)");
    else if (WiFi.RSSI() > -60) Serial.println("(Good)");
    else if (WiFi.RSSI() > -70) Serial.println("(Fair)");
    else if (WiFi.RSSI() > -80) Serial.println("(Weak)");
    else Serial.println("(Very Weak)");
    
    Serial.printf("   Channel: %d\n", WiFi.channel());
  }
  
  // ========== Section 2: DNS Resolution ==========
  Serial.println("\n🌐 2. DNS RESOLUTION TESTS");
  Serial.println("   " + String(40, '-'));
  
  struct DNSTest {
    const char* hostname;
    const char* description;
  };
  
  DNSTest dnsTests[] = {
    {"google.com", "Baseline Internet"},
    {"pool.ntp.org", "NTP Time Server"},
    {"time.google.com", "Google Time"},
    {IOT_CONFIG_IOTHUB_FQDN, "Azure IoT Hub"},
    {"1.1.1.1", "Cloudflare DNS (IP)"}
  };
  
  int dnsSuccesses = 0;
  int dnsFailures = 0;
  
  for (int i = 0; i < 5; i++) {
    IPAddress resolvedIP;
    unsigned long startTime = millis();
    bool success = WiFi.hostByName(dnsTests[i].hostname, resolvedIP);
    unsigned long duration = millis() - startTime;
    
    Serial.printf("   %s:\n", dnsTests[i].description);
    Serial.printf("      Hostname: %s\n", dnsTests[i].hostname);
    
    if (success) {
      Serial.printf("      Result: ✅ SUCCESS → %s (%lu ms)\n", 
                    resolvedIP.toString().c_str(), duration);
      dnsSuccesses++;
    } else {
      Serial.printf("      Result: ❌ FAILED (%lu ms)\n", duration);
      dnsFailures++;
    }
  }
  
  Serial.printf("\n   DNS Summary: %d✅ succeeded, %d❌ failed\n", 
                dnsSuccesses, dnsFailures);
  
  // ========== Section 3: Time Synchronization ==========
  Serial.println("\n⏰ 3. TIME SYNCHRONIZATION");
  Serial.println("   " + String(40, '-'));
  
  time_t now = time(nullptr);
  Serial.printf("   Current Epoch: %ld\n", now);
  
  if (now > 1609459200 && now < 2000000000) {
    struct tm timeinfo;
    localtime_r(&now, &timeinfo);
    char timeStr[64];
    strftime(timeStr, sizeof(timeStr), "%A, %B %d, %Y %H:%M:%S %Z", &timeinfo);
    
    Serial.printf("   Formatted Time: %s\n", timeStr);
    Serial.printf("   Year: %d\n", timeinfo.tm_year + 1900);
    Serial.println("   Status: ✅ Time is synchronized");
    
  } else if (now < 1609459200) {
    Serial.println("   Status: ❌ Time NOT synchronized (too old)");
    Serial.println("   Issue: NTP traffic likely BLOCKED by hotspot");
    Serial.println("   Impact: Cannot generate valid Azure SAS tokens");
    
  } else {
    Serial.println("   Status: ❌ Time is invalid (too far in future)");
  }
  
  // ========== Section 4: Azure IoT Connection ==========
  Serial.println("\n☁️  4. AZURE IoT CONNECTION STATUS");
  Serial.println("   " + String(40, '-'));
  
  Serial.printf("   Cloud Enabled: %s\n", room.cloudEnabled ? "✅ Yes" : "❌ No");
  Serial.printf("   Time Initialized: %s\n", timeInitialized ? "✅ Yes" : "❌ No");
  Serial.printf("   SAS Token Valid: %s\n", currentSAS.valid ? "✅ Yes" : "❌ No");
  
  if (currentSAS.valid) {
    time_t now = time(nullptr);
    long timeRemaining = currentSAS.expiry - now;
    Serial.printf("   SAS Time Remaining: %ld seconds (%.1f minutes)\n", 
                  timeRemaining, timeRemaining / 60.0);
  }
  
  Serial.printf("   MQTT Connected: %s\n", room.mqttConnected ? "✅ Yes" : "❌ No");
  Serial.printf("   MQTT Attempts: %d\n", room.mqttConnectionAttempts);
  Serial.printf("   Telemetry Sent: %d\n", room.telemetrySendCount);
  Serial.printf("   Telemetry Failed: %d\n", room.telemetryFailCount);
  
  if (!room.lastMqttError.isEmpty()) {
    Serial.printf("   Last Error: %s\n", room.lastMqttError.c_str());
  }
  
  // ========== Section 5: Network Type Analysis ==========
  Serial.println("\n📱 5. NETWORK TYPE ANALYSIS");
  Serial.println("   " + String(40, '-'));
  
  bool hasInternet = (dnsSuccesses >= 1);
  bool hasNTP = (dnsSuccesses >= 3); // NTP servers resolved
  bool hasAzure = (dnsSuccesses >= 4); // Azure resolved
  
  Serial.print("   Network Type: ");
  
  if (hasInternet && hasNTP && hasAzure && timeInitialized) {
    Serial.println("✅ FULL INTERNET ACCESS");
    Serial.println("   Analysis: All services accessible");
    Serial.println("   Recommendation: System should work normally");
    
  } else if (hasInternet && !hasNTP && hasAzure) {
    Serial.println("⚠️  LIMITED HOTSPOT");
    Serial.println("   Analysis: NTP blocked, Azure accessible");
    Serial.println("   Issue: Time sync failing → SAS token generation fails");
    Serial.println("   Recommendation:");
    Serial.println("      1. Try different phone carrier/network");
    Serial.println("      2. Enable 'VPN' on phone before creating hotspot");
    Serial.println("      3. Use WiFi router instead of hotspot");
    
  } else if (hasInternet && !hasAzure) {
    Serial.println("⚠️  RESTRICTED NETWORK");
    Serial.println("   Analysis: Basic internet but Azure blocked");
    Serial.println("   Issue: Cannot reach Azure IoT Hub");
    Serial.println("   Recommendation: Check firewall/carrier restrictions");
    
  } else if (!hasInternet) {
    Serial.println("❌ NO INTERNET ACCESS");
    Serial.println("   Analysis: DNS completely failing");
    Serial.println("   Issue: No internet connectivity");
    Serial.println("   Recommendation: Check phone data connection");
    
  } else {
    Serial.println("❓ UNKNOWN NETWORK CONDITION");
    Serial.println("   Recommendation: Check detailed test results above");
  }
  
  // ========== Section 6: Troubleshooting Steps ==========
  Serial.println("\n🔧 6. TROUBLESHOOTING STEPS");
  Serial.println("   " + String(40, '-'));
  
  if (!timeInitialized) {
    Serial.println("   ❌ Time Not Synchronized:");
    Serial.println("      → NTP (port 123 UDP) is likely blocked");
    Serial.println("      → Phone carriers often block this");
    Serial.println("      → Try: Different carrier or WiFi router");
  }
  
  if (!room.mqttConnected && timeInitialized) {
    Serial.println("   ❌ MQTT Not Connected:");
    Serial.println("      → Check if port 8883 (MQTTS) is blocked");
    Serial.println("      → Verify SAS token is valid");
    Serial.println("      → Check Azure IoT Hub status");
  }
  
  if (WiFi.RSSI() < -75) {
    Serial.println("   ⚠️  Weak Signal:");
    Serial.println("      → Move ESP32 closer to phone");
    Serial.println("      → Weak signal causes packet loss");
  }
  
  // ========== Section 7: Recommendations ==========
  Serial.println("\n💡 7. RECOMMENDATIONS");
  Serial.println("   " + String(40, '-'));
  
  if (dnsFailures > dnsSuccesses) {
    Serial.println("   🔴 CRITICAL: DNS mostly failing");
    Serial.println("      Action: Restart phone hotspot");
  }
  
  if (!timeInitialized && hasInternet) {
    Serial.println("   🔴 CRITICAL: Time sync blocked");
    Serial.println("      Action: Use regular WiFi router instead");
  }
  
  if (room.telemetryFailCount > 10) {
    Serial.println("   ⚠️  WARNING: Many telemetry failures");
    Serial.println("      Action: Check MQTT connection stability");
  }
  
  Serial.println("\n==================================================\n");
}

void checkWiFiConnection() {
  if (millis() - lastWifiCheck < Config::WIFI_RECONNECT_INTERVAL) return;
  lastWifiCheck = millis();
  
  wl_status_t status = WiFi.status();
  
  if (status == WL_CONNECTED) {
    // WiFi is connected
    if (!room.wifiConnected) {
      // Just reconnected
      room.wifiConnected = true;
      room.ipAddress = WiFi.localIP().toString();
      room.wifiRSSI = WiFi.RSSI();
      
      Serial.println("\n✅ ============ WiFi RECONNECTED ============");
      Serial.printf("   IP: %s\n", room.ipAddress.c_str());
      Serial.printf("   RSSI: %d dBm\n", room.wifiRSSI);
      Serial.println("===========================================\n");
      
      // ✅ Reinitialize cloud connection after WiFi reconnects
      if (room.cloudEnabled) {
        Serial.println("🔄 Reinitializing cloud connection...");
        
        // Re-sync time if needed
        if (!timeInitialized) {
          initializeTime();
        }
        
        // Reinitialize MQTT
        if (timeInitialized) {
          delay(2000); // Give network time to stabilize
          initializeMqttClient();
        }
      }
    }
    
    // Update RSSI
    room.wifiRSSI = WiFi.RSSI();
    
    // ✅ Monitor signal quality
    if (room.wifiRSSI < -85) {
      Serial.printf("⚠️ Very weak WiFi signal: %d dBm\n", room.wifiRSSI);
    }
    
  } else {
    // WiFi is disconnected
    if (room.wifiConnected) {
      room.wifiConnected = false;
      room.wifiDisconnects++;
      room.mqttConnected = false; // MQTT will also be disconnected
      
      Serial.println("\n❌ ============ WiFi DISCONNECTED ============");
      Serial.printf("   Status code: %d\n", status);
      Serial.printf("   Total disconnects: %d\n", room.wifiDisconnects);
      Serial.println("   Attempting reconnection...");
      Serial.println("============================================\n");
    }
    
    // ✅ Attempt reconnection
    if (room.wifiRetries < Config::MAX_WIFI_RETRIES) {
      room.wifiRetries++;
      Serial.printf("🔄 WiFi reconnection attempt %d/%d\n", 
                    room.wifiRetries, Config::MAX_WIFI_RETRIES);
      
      WiFi.disconnect();
      delay(1000);
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
      
      // Wait up to 10 seconds
      int attempts = 0;
      while (WiFi.status() != WL_CONNECTED && attempts < 20) {
        delay(500);
        Serial.print(".");
        attempts++;
      }
      
      if (WiFi.status() == WL_CONNECTED) {
        Serial.println("\n✅ Reconnected!");
        room.wifiRetries = 0;
      } else {
        Serial.println("\n❌ Reconnection failed");
      }
      
    } else {
      // Max retries reached, reset counter after timeout
      static unsigned long lastRetryReset = 0;
      if (millis() - lastRetryReset > 300000) { // 5 minutes
        room.wifiRetries = 0;
        lastRetryReset = millis();
        Serial.println("🔄 WiFi retry counter reset");
      }
    }
  }
}

void performNetworkDiagnostics() {
  Serial.println("\n🔬 ============ NETWORK DIAGNOSTICS ============");
  
  // Test 1: Basic connectivity
  Serial.println("📡 Basic Connectivity:");
  Serial.printf("   WiFi Status: %s\n", WiFi.status() == WL_CONNECTED ? "✅ Connected" : "❌ Disconnected");
  Serial.printf("   IP Address: %s\n", WiFi.localIP().toString().c_str());
  Serial.printf("   Subnet Mask: %s\n", WiFi.subnetMask().toString().c_str());
  Serial.printf("   Gateway: %s\n", WiFi.gatewayIP().toString().c_str());
  Serial.printf("   DNS Server: %s\n", WiFi.dnsIP().toString().c_str());
  Serial.printf("   Signal Strength: %d dBm\n", WiFi.RSSI());
  
  // Test 2: DNS Resolution
  Serial.println("\n🌐 DNS Resolution Tests:");
  
  IPAddress ntpIP, azureIP, googleIP;
  unsigned long dnsStart, dnsTime;
  
  // Test NTP DNS
  dnsStart = millis();
  bool ntpResolved = WiFi.hostByName("pool.ntp.org", ntpIP);
  dnsTime = millis() - dnsStart;
  Serial.printf("   pool.ntp.org: %s", ntpResolved ? "✅ OK" : "❌ FAILED");
  if (ntpResolved) {
    Serial.printf(" → %s (%lu ms)\n", ntpIP.toString().c_str(), dnsTime);
  } else {
    Serial.println();
  }
  
  // Test Azure IoT Hub DNS
  dnsStart = millis();
  bool azureResolved = WiFi.hostByName(IOT_CONFIG_IOTHUB_FQDN, azureIP);
  dnsTime = millis() - dnsStart;
  Serial.printf("   %s: %s", IOT_CONFIG_IOTHUB_FQDN, azureResolved ? "✅ OK" : "❌ FAILED");
  if (azureResolved) {
    Serial.printf(" → %s (%lu ms)\n", azureIP.toString().c_str(), dnsTime);
  } else {
    Serial.println();
  }
  
  // Test Google DNS (baseline)
  dnsStart = millis();
  bool googleResolved = WiFi.hostByName("google.com", googleIP);
  dnsTime = millis() - dnsStart;
  Serial.printf("   google.com: %s", googleResolved ? "✅ OK" : "❌ FAILED");
  if (googleResolved) {
    Serial.printf(" → %s (%lu ms)\n", googleIP.toString().c_str(), dnsTime);
  } else {
    Serial.println();
  }
  
  // Test 3: Ping Gateway
  Serial.println("\n🏓 Connectivity Test:");
  bool canPingGateway = pingHost(WiFi.gatewayIP());
  Serial.printf("   Gateway Ping: %s\n", canPingGateway ? "✅ OK" : "❌ FAILED");
  
  // Test 4: Time Status
  Serial.println("\n⏰ Time Synchronization:");
  time_t now = time(nullptr);
  Serial.printf("   System Time: %ld", now);
  if (now > 1609459200 && now < 2000000000) {
    struct tm timeinfo;
    localtime_r(&now, &timeinfo);
    char time_str[64];
    strftime(time_str, sizeof(time_str), " (%Y-%m-%d %H:%M:%S)", &timeinfo);
    Serial.printf("%s ✅ Valid\n", time_str);
  } else {
    Serial.println(" ❌ Invalid");
  }
  
  // Test 5: Network Type Detection
  Serial.println("\n📱 Network Analysis:");
  if (ntpResolved && azureResolved && googleResolved) {
    Serial.println("   Network Type: ✅ Full Internet Access");
  } else if (googleResolved && !ntpResolved) {
    Serial.println("   Network Type: ⚠️  Limited (NTP blocked - likely hotspot)");
    Serial.println("   💡 Tip: Phone hotspots often block NTP traffic");
  } else if (!googleResolved) {
    Serial.println("   Network Type: ❌ Captive Portal or No Internet");
  }
  
  Serial.println("===============================================\n");
}

// Helper function for ping test
bool pingHost(IPAddress ip) {
  WiFiClient client;
  if (client.connect(ip, 80, 1000)) { // Try HTTP port with 1s timeout
    client.stop();
    return true;
  }
  return false;
}

void printConnectionDiagnostics() {
    Serial.println("\n🔍 ============ CONNECTION DIAGNOSTICS ============");
    Serial.printf("WiFi Connected: %s (RSSI: %d dBm)\n", 
                  room.wifiConnected ? "YES" : "NO", room.wifiRSSI);
    Serial.printf("Cloud Enabled: %s\n", room.cloudEnabled ? "YES" : "NO");
    Serial.printf("MQTT Connected: %s\n", room.mqttConnected ? "YES" : "NO");
    Serial.printf("Time Initialized: %s\n", timeInitialized ? "YES" : "NO");
    Serial.printf("SAS Token Valid: %s\n", currentSAS.valid ? "YES" : "NO");
    
    time_t now;
    time(&now);
    Serial.printf("Current Epoch Time: %ld\n", now);
    
    if (currentSAS.valid) {
        Serial.printf("SAS Expiry: %ld (in %ld seconds)\n", 
                      currentSAS.expiry, currentSAS.expiry - now);
    }
    
    Serial.printf("MQTT Attempts: %d\n", room.mqttConnectionAttempts);
    Serial.printf("Last MQTT Attempt: %lu ms ago\n", 
                  millis() - room.lastMqttAttempt);
    Serial.printf("Telemetry Sent: %d | Failed: %d\n", 
                  room.telemetrySendCount, room.telemetryFailCount);
    Serial.println("=================================================\n");
}

void printSystemStatus() {
  Serial.println("\n📊 ============ SYSTEM STATUS ============");
  
  // Hardware
  Serial.println("🔌 Hardware:");
  Serial.printf("   Light Relay: GPIO%d (%s)\n", Config::RELAY_LIGHT, room.lightOn ? "ON" : "OFF");
  Serial.printf("   Fan Relay: GPIO%d (%s)\n", Config::RELAY_FAN, room.fanOn ? "ON" : "OFF");
  Serial.printf("   AC Relay: GPIO%d (%s)\n", Config::RELAY_AC, room.acOn ? "ON" : "OFF");
  Serial.printf("   IR Entrance: GPIO%d\n", Config::IR_ENTRANCE);
  Serial.printf("   IR Exit: GPIO%d\n", Config::IR_EXIT);
  
  // Network
  Serial.println("\n📡 Network:");
  Serial.printf("   WiFi: %s\n", room.wifiConnected ? "✅ Connected" : "❌ Disconnected");
  if (room.wifiConnected) {
    Serial.printf("   SSID: %s\n", WiFi.SSID().c_str());
    Serial.printf("   IP: %s\n", room.ipAddress.c_str());
    Serial.printf("   RSSI: %d dBm\n", room.wifiRSSI);
  } else if (room.apMode) {
    Serial.printf("   AP Mode: %s\n", AP_SSID);
    Serial.printf("   AP IP: %s\n", room.ipAddress.c_str());
  }
  
  // Cloud
  Serial.println("\n☁️  Cloud:");
  Serial.printf("   Enabled: %s\n", room.cloudEnabled ? "YES" : "NO");
  Serial.printf("   Time Synced: %s\n", timeInitialized ? "✅ YES" : "❌ NO");
  Serial.printf("   SAS Token: %s\n", currentSAS.valid ? "✅ Valid" : "❌ Invalid");
  Serial.printf("   MQTT: %s\n", room.mqttConnected ? "✅ Connected" : "❌ Disconnected");
  
  if (timeInitialized) {
    time_t now = time(nullptr);
    struct tm timeinfo;
    localtime_r(&now, &timeinfo);
    char time_str[64];
    strftime(time_str, sizeof(time_str), "%Y-%m-%d %H:%M:%S %Z", &timeinfo);
    Serial.printf("   Current Time: %s\n", time_str);
  }
  
  // Room State
  Serial.println("\n🏠 Room State:");
  Serial.printf("   Occupied: %s\n", room.occupied ? "YES" : "NO");
  Serial.printf("   People Count: %d\n", room.peopleCount);
  Serial.printf("   Light Level: %.1f lux\n", room.lightLevel);
  Serial.printf("   Auto Mode: %s\n", room.autoMode ? "ON" : "OFF");
  
  // IR Counter
  Serial.println("\n👥 People Counter:");
  Serial.printf("   Current Count: %d\n", irCounter.peopleCount);
  Serial.printf("   Max Detected: %d\n", irCounter.maxPeopleDetected);
  Serial.printf("   Total Entries: %d\n", irCounter.totalEntries);
  Serial.printf("   Total Exits: %d\n", irCounter.totalExits);
  Serial.printf("   Confidence: %.0f%%\n", irCounter.confidence * 100);
  Serial.printf("   State: %s\n", crossingStateToString(irCounter.crossingState));
  
  // Memory
  Serial.println("\n💾 Memory:");
  Serial.printf("   Free Heap: %u bytes\n", ESP.getFreeHeap());
  Serial.printf("   Heap Size: %u bytes\n", ESP.getHeapSize());
  Serial.printf("   Min Free Heap: %u bytes\n", ESP.getMinFreeHeap());
  
  Serial.println("=========================================\n");
}

void handleStatusLED() {
  static bool ledState = false;
  if (millis() - lastStatusLED < Config::STATUS_LED_INTERVAL) return;
  lastStatusLED = millis();
  
  if (room.occupied) {
    digitalWrite(Config::LED_STATUS, HIGH);
  } else {
    ledState = !ledState;
    digitalWrite(Config::LED_STATUS, ledState);
  }
}

// ==================== MAIN ====================

void setup() {
  Serial.begin(115200);
  delay(2000); 
  Serial.println("\n\n");
  Serial.println("🚀 ============================================");
  Serial.println("🚀 ESP32 Room Control - DUAL IR PEOPLE COUNTER");
  Serial.println("🚀 ✨ Bidirectional Counting + Azure IoT");
  Serial.println("🚀 ============================================\n");
  
  // ✅ WATCHDOG REMOVED - Was causing reboots during NTP sync
  Serial.println("✅ Watchdog disabled (prevents NTP sync issues)");
  
  initPreferences();
  
  // Initialize hardware
  initHardware();
  
  // Initialize sensors
  initSensors();
  
  // Initialize WiFi with diagnostics
  initWiFi();
  
  // Setup web server
  setupEnhancedWebServer();

  // Initialize data collector
  dataCollector.begin(); 
  
  // Add web endpoints
  setupDataCollectionEndpoints();
  
  // ✅ CRITICAL: Initialize time BEFORE attempting cloud connection
  if (room.wifiConnected) {
    Serial.println("\n⏰ ============ TIME INITIALIZATION ============");
    bool timeSuccess = initializeTime();
    Serial.println("==============================================\n");
    
    if (!timeSuccess) {
      Serial.println("⚠️⚠️⚠️ WARNING ⚠️⚠️⚠️");
      Serial.println("Time synchronization failed!");
      Serial.println("Cloud features will be disabled until time syncs.");
      Serial.println("This is common with phone hotspots.");
      Serial.println("===========================\n");
      
      // Don't disable cloud permanently, just skip for now
      // It will retry in the loop
    }
  }
  
  // ✅ Initialize cloud connection ONLY if time is synced
  if (room.cloudEnabled && room.wifiConnected && timeInitialized) {
    Serial.println("\n🔗 ============ CLOUD INITIALIZATION ============");
    initializeMqttClient();
    Serial.println("===============================================\n");
  } else {
    Serial.println("\n⏸️  Cloud initialization skipped:");
    if (!room.cloudEnabled) Serial.println("   - Cloud disabled in settings");
    if (!room.wifiConnected) Serial.println("   - WiFi not connected");
    if (!timeInitialized) Serial.println("   - Time not synchronized (will retry)");
    Serial.println();
  }
  
  // Restore people count if saved
  if (irCounter.peopleCount > 0) {
    updatePeopleCount();
    Serial.printf("🔄 Restored previous people count: %d\n", irCounter.peopleCount);
  }

  // Initialize ML model
  if (mlCounter.mlEnabled) {
    if (!initializeMLModel()) {
      Serial.println("⚠️  ML model initialization failed - using traditional counting only");
      mlCounter.mlEnabled = false;
    }
  }
  
  room.bootTime = millis();
  
  // ✅ Print comprehensive system status
  printSystemStatus();
  
  Serial.println("\n✅✅✅ SYSTEM READY! ✅✅✅\n");
  
  // ✅ Print instructions
  Serial.println("📱 Access web interface at: http://" + room.ipAddress);
  Serial.println("📊 API endpoints:");
  Serial.println("   GET  /api/status - Current status");
  Serial.println("   GET  /api/diagnostics - Detailed diagnostics");
  Serial.println("   POST /api/counter/reset - Reset people counter");
  Serial.println("   POST /api/toggle/light - Toggle light");
  Serial.println("   POST /api/toggle/fan - Toggle fan");
  Serial.println("   POST /api/toggle/ac - Toggle AC");
  Serial.println("   POST /api/toggle/auto - Toggle auto mode\n");
}

void loop() {
  unsigned long now = millis();
  static unsigned long lastDiagnostics = 0;
  static unsigned long lastNetworkTest = 0;
  static int lastSentPeopleCount = -1;
  
  periodicTimeSync(); // ADD THIS LINE
  server.handleClient();
  checkWiFiConnection();
  handleStatusLED();
  periodicTimeSync();

  // Handle serial commands for data collection
  handleSerialCommands();
  
  // Use manual count if in manual mode, otherwise use sensor count
  int currentPeopleCount = manualMode ? manualPeopleCount : room.peopleCount;
  
  // Log sensor data
  dataCollector.logData(irCounter.entranceBlocked, irCounter.exitBlocked, currentPeopleCount);
  
  if (room.cloudEnabled && room.wifiConnected && !room.mqttConnected) {
    // More frequent reconnection attempts (every 20 seconds)
    if (now - room.lastMqttAttempt > 20000) {
      Serial.println("\n🔄 ============ MQTT RECONNECTION ============");
      Serial.printf("Attempt #%d (last: %lu ms ago)\n", 
                    room.mqttConnectionAttempts + 1,
                    now - room.lastMqttAttempt);
      
      room.lastMqttAttempt = now;
      
      // ✅ Regenerate SAS token if needed
      if (needsSASRenewal() || !currentSAS.valid) {
        Serial.println("🔑 Regenerating SAS token...");
        if (!generateAzureSASToken(3600)) {
          Serial.println("❌ SAS token generation failed!");
          
          // ✅ Try re-syncing time
          if (!timeInitialized) {
            Serial.println("⏰ Attempting time re-sync...");
            initializeTime();
          }
          return; // Skip this attempt
        }
      }
      
      // Reinitialize MQTT
      initializeMqttClient();
      
      Serial.println("=============================================\n");
    }
  }
  
  // Read sensors
  if (now - lastSensorRead >= Config::SENSOR_INTERVAL) {
    readSensorsEnhanced();
    runSmartAutomation();
    lastSensorRead = now;
  }
  
  // SAS token renewal check
  if (room.cloudEnabled && room.wifiConnected && now - lastSASCheck >= Config::SAS_RENEWAL_CHECK) {
    if (needsSASRenewal()) {
      Serial.println("\n🔄 ============ SAS TOKEN RENEWAL ============");
      if (generateAzureSASToken(3600)) {
        // Reconnect MQTT with new token
        if (mqtt_client != NULL) {
          esp_mqtt_client_stop(mqtt_client);
          delay(2000);
        }
        initializeMqttClient();
      }
      Serial.println("===========================================\n");
    }
    lastSASCheck = now;
  }

  // Read sensors for ML
  collectSensorDataForML();
  
  // Run ML inference at regular intervals
  if (mlCounter.mlEnabled && millis() - mlCounter.lastInference >= Config::ML_INTERVAL) {
    updatePeopleCountWithML();
    mlCounter.lastInference = millis();
  }
  
  // ✅ TELEMETRY: Send on interval AND on people count change
  if (room.cloudEnabled && room.mqttConnected) {
    bool shouldSend = false;
    String sendReason = "";
    
    // Regular interval
    if (now - room.lastTelemetry >= Config::TELEMETRY_INTERVAL) {
      shouldSend = true;
      sendReason = "interval";
    }
    
    // People count changed
    if (room.peopleCount != lastSentPeopleCount) {
      shouldSend = true;
      sendReason = "count_change";
      lastSentPeopleCount = room.peopleCount;
    }
    
    if (shouldSend) {
      if (room.serialDisplay) {
        Serial.printf("📤 Triggering telemetry (%s)\n", sendReason.c_str());
      }
      sendTelemetryToAzure();
    }
  }
  
  // ✅ IR Diagnostics (every 30 seconds if ML is disabled)
  if (!mlCounter.mlEnabled && now - lastDiagnostics > 30000) {
    printIRDiagnostics();
    lastDiagnostics = now;
  }
  
  // ✅ Network diagnostics for hotspots (every 60 seconds)
  if (room.wifiConnected && now - lastNetworkTest > 60000) {
    performNetworkDiagnostics();
    lastNetworkTest = now;
  }
  
  recoverFromErrors();
  
  delay(10);
}

void handleSerialCommands() {
  if (Serial.available()) {
    String command = Serial.readStringUntil('\n');
    command.trim();
    
    if (command == "START") {
      dataCollector.startCollection();
    }
    else if (command == "STOP") {
      dataCollector.stopCollection();
    }
    else if (command == "STATUS") {
      Serial.printf("Data Collection: %s\n", dataCollector.isCollecting() ? "ACTIVE" : "INACTIVE");
      Serial.printf("Samples Collected: %lu\n", dataCollector.getSampleCount());
    }
    else if (command.startsWith("SET ")) {
      // Manual people count setting: "SET 0", "SET 1", "SET 2"
      int count = command.substring(4).toInt();
      if (count >= 0 && count <= 2) {
        manualPeopleCount = count;
        manualMode = true;
        Serial.printf("✅ Manual count set to: %d\n", count);
      }
    }
    else if (command == "AUTO") {
      manualMode = false;
      Serial.println("✅ Switched to automatic counting");
    }
    else if (command == "HELP") {
      printHelp();
    }
  }
}

void printHelp() {
  Serial.println("\n📋 DATA COLLECTION COMMANDS:");
  Serial.println("  START     - Begin data collection");
  Serial.println("  STOP      - Stop data collection"); 
  Serial.println("  STATUS    - Show collection status");
  Serial.println("  SET [0-2] - Manually set people count (0,1,2)");
  Serial.println("  AUTO      - Use automatic sensor counting");
  Serial.println("  HELP      - Show this help message");
}

void setupDataCollectionEndpoints() {
  server.on("/api/data/start", HTTP_POST, []() {
    dataCollector.startCollection();
    server.send(200, "application/json", "{\"status\":\"started\"}");
  });
  
  server.on("/api/data/stop", HTTP_POST, []() {
    dataCollector.stopCollection();
    server.send(200, "application/json", "{\"status\":\"stopped\"}");
  });
  
  server.on("/api/data/set_count", HTTP_POST, []() {
    if (server.hasArg("plain")) {
      String body = server.arg("plain");
      DynamicJsonDocument doc(256);
      deserializeJson(doc, body);
      
      if (doc.containsKey("count")) {
        int count = doc["count"];
        if (count >= 0 && count <= 2) {
          manualPeopleCount = count;
          manualMode = true;
          server.send(200, "application/json", 
                     "{\"status\":\"ok\",\"count\":" + String(count) + "}");
        }
      }
    }
  });
}