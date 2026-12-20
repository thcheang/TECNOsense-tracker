# TECNOsense — Smart Campus Occupancy & Automation System

> **Finalist — Codenection Hackathon (Hardware Track)** | Built by Team TECNOLOGIA (Universiti Malaya)

**TECNOsense** is a privacy-first, low-cost (~RM56/node) IoT room-occupancy and environmental automation system designed to reduce campus lighting and HVAC energy waste **without cameras**.

An **ESP32** monitors doorway crossings and ambient light to automate lighting, fans, and air conditioning locally, while streaming real-time telemetry to **Microsoft Azure** (`IoT Hub → Azure Functions → Cosmos DB`) and supporting remote manual overrides from a **Streamlit** dashboard via **Azure IoT Hub Direct Methods**.

---

## System Architecture

```mermaid
flowchart LR
    ESP["ESP32 Node<br/>(Dual IR + BH1750 + Relays<br/>+ TFLite Micro 1D-CNN)"]
    HUB["Azure IoT Hub<br/>(MQTTS / TLS + SAS Auth)"]
    FUNC["Azure Function<br/>(IotHubTrigger1)"]
    DB["Azure Cosmos DB<br/>(iot_database / sensor_data)"]
    UI["Streamlit Dashboard<br/>(dashboard/azurec2d.py)"]
    SIM["PC Device Simulator<br/>(simulator/simulate_esp32.py)"]

    ESP -- "D2C Telemetry (MQTTS)" --> HUB
    SIM -. "Test Telemetry" .-> HUB
    HUB -- "Event Hub Trigger" --> FUNC
    FUNC -- "Output Binding" --> DB
    DB -- "Query Latest & History" --> UI
    UI -- "C2D Direct Methods<br/>(toggleLight/Fan/AC/Auto)" --> HUB
    HUB -- "MQTT Direct Method" --> ESP
```

### Key Features
- **Privacy-First Sensing:** Combines doorway **dual breakbeam IR sensors** and a **BH1750 ambient light sensor** with a **4-channel relay module**—zero cameras or personal data collected.
- **Hybrid Edge + Cloud Control:** Runs local occupancy automation and a local HTTP API on the ESP32 alongside encrypted **MQTTS** connectivity (TLS + HMAC-SHA256 SAS tokens, with HTTP time-sync fallback for NTP-blocked hotspots).
- **Serverless Azure Telemetry Pipeline:** Streams JSON telemetry through **Azure IoT Hub** → **Python Azure Function** (dedicated consumer group) → **Azure Cosmos DB** (partitioned by `/deviceId`).
- **Two-Way Remote Override (C2D):** Invokes synchronous **Azure IoT Hub Direct Methods** (`toggleLight`, `toggleFan`, `toggleAC`, `toggleAuto`, `resetCounter`) directly from the dashboard.
- **On-Device TinyML People Counter:** Prototypes a compact **INT8-quantized 1D-CNN** (`6.3 KB`, 920 parameters, `8 KB` tensor arena) trained in Google Colab and deployed via **TensorFlow Lite Micro** to classify noisy doorway IR crossing patterns (`no_event`, `entry`, `exit`, `two_people`).
- **Independent Cloud Testing:** Includes a Python device simulator (`simulator/simulate_esp32.py`) to validate the Azure ingestion pipeline separately before connecting physical hardware.

---

## Hardware Overview

![TECNOsense Hardware Schematic](docs/schematic_TECNOsense.png)
*Initial prototype wiring schematic (ESP32, BH1750 light sensor, 4-channel relay module, and doorway IR; the final firmware in `firmware/esp32_azure_ml/` uses dual breakbeam IR sensors for bidirectional doorway counting).*

| Component | Role | Approx. Cost |
| :--- | :--- | :--- |
| ESP32 Dev Board | MCU, Wi-Fi/MQTTS, local automation & TFLite Micro | RM 17.00 |
| Breakbeam IR Sensors | Doorway entry/exit detection | RM 10.00 |
| BH1750 (I2C) | Ambient light (lux) sensing | RM 4.50 |
| 4-Channel Relay Module | Switching Light, Fan, and AC loads | RM 6.60 |
| LD2410S mmWave Radar *(v1 prototype)* | Stationary micro-movement presence testing | RM 18.00 |

---

## Repository Structure

```text
.
├── firmware/
│   ├── esp32_azure_ml/            # Final hybrid ESP32 firmware (Azure MQTTS + Dual-IR + TinyML)
│   │   ├── pureaz.ino
│   │   ├── people_counter_model.h # 6.3 KB INT8 quantized 1D-CNN C array
│   │   ├── data_collector.h/.cpp  # Serial CSV data logger (10 Hz)
│   └── legacy/                    # Earlier prototypes (local HTTP & Firebase versions)
├── azure-function/                # Serverless Python IoT Hub → Cosmos DB trigger
│   ├── IotHubTrigger1/
│   ├── host.json
│   ├── local.settings.example.json
│   └── requirements.txt
├── dashboard/
│   ├── azurec2d.py                # Main Streamlit dashboard (Cosmos DB + C2D Direct Methods)
│   └── legacy/                    # Earlier local HTTP & Firebase dashboards
├── simulator/
│   └── simulate_esp32.py          # PC telemetry simulator for independent Azure debugging
├── ml/
│   ├── dataset_generator.py       # Synthetic 10 Hz dual-IR dataset generator
│   ├── train_lstm_baseline.py     # Earlier LSTM baseline script
│   ├── tflite_to_header.py        # Converts .tflite flatbuffers into C header arrays
│   └── models/                    # Float32 (7.4 KB) and INT8 (6.3 KB) CNN TFLite models & headers
├── docs/                          # Hardware schematic, presentation slides, radar coverage notebook
├── .env.example                   # Environment variable template (never commit .env)
└── requirements.txt               # Python dependencies for dashboard & simulator
```

---

## Quick Start

### 1. Install Python Dependencies
```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your Azure credentials:
```bash
cp .env.example .env
```

### 3. Test the Azure Pipeline with the PC Simulator
```bash
python simulator/simulate_esp32.py
```

### 4. Run the Streamlit Dashboard
```bash
streamlit run dashboard/azurec2d.py
```

### 5. Deploy the Azure Function (Optional)
Copy `azure-function/local.settings.example.json` to `azure-function/local.settings.json`, fill in your Event Hub-compatible IoT Hub endpoint and Cosmos DB connection string, and deploy with Azure Functions Core Tools (`func start` / `func azure functionapp publish`).

### 6. Flash the ESP32 Firmware
Open `firmware/esp32_azure_ml/pureaz.ino` in Arduino IDE, update `WIFI_SSID`, `WIFI_PASSWORD`, `IOT_CONFIG_IOTHUB_FQDN`, `IOT_CONFIG_DEVICE_ID`, and `IOT_CONFIG_DEVICE_KEY` with your own credentials, and upload to the ESP32.

---

## Project Evolution
1. **v1 (Firebase Prototype):** Early proposal & prototype using Firebase + mmWave radar coverage simulations (`docs/radar_coverage_sim.ipynb`, `firmware/legacy/esp32_firebase.ino`, `dashboard/legacy/firebase_dashboard.py`).
2. **v2 (Local LAN HTTP):** Direct ESP32 REST API with LAN IP auto-discovery (`firmware/legacy/esp32_local_http.ino`, `dashboard/legacy/local_http_dashboard.py`).
3. **v3 (Final — Azure Hybrid + Edge TinyML):** Serverless Azure IoT Hub → Azure Functions → Cosmos DB pipeline with C2D Direct Methods (`dashboard/azurec2d.py`, `azure-function/`), PC simulator (`simulator/simulate_esp32.py`), and dual-IR + TFLite Micro 1D-CNN firmware (`firmware/esp32_azure_ml/`).
