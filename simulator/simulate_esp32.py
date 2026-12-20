import os
import time
import json
import random
from dotenv import load_dotenv
from azure.iot.device import IoTHubDeviceClient, Message

load_dotenv()

# Set AZURE_IOTHUB_DEVICE_CONNECTION_STRING in your local .env file
# (Use the device-specific connection string, NOT the iothubowner string)
CONNECTION_STRING = os.getenv("AZURE_IOTHUB_DEVICE_CONNECTION_STRING", "")

# --- Simulation Configuration ---
MESSAGE_INTERVAL_SECONDS = 10  # Send a message every 10 seconds
DEVICE_ID = os.getenv("DEVICE_ID", "tecno-sense-living-room") # Must match DeviceId in connection string

def create_fake_sensor_data():
    """Generates a JSON payload with random sensor data."""
    
    # Simulate realistic sensor values
    occupied = random.choice([True, False])
    confidence = random.randint(1, 10) if occupied else 0
    light_level = random.uniform(50.0, 400.0)
    radar_distance = random.randint(30, 500) if occupied else 0
    ir_count = random.randint(1, 20)
    
    # This data structure MUST match what your Azure Function and Streamlit app expect
    data = {
        "deviceId": DEVICE_ID,
        "occupied": occupied,
        "confidence": confidence,
        "occupancy_level": 3 if confidence > 7 else (2 if confidence > 4 else (1 if confidence > 1 else 0)),
        "ir_count": ir_count,
        "light_level": round(light_level, 2),
        "radar_distance": radar_distance,
        "radar_readings": random.randint(1, 10) if occupied else 0,
        "devices": {
            "light": random.choice([True, False]),
            "fan": random.choice([True, False]),
            "ac": random.choice([True, False]),
            "auto_mode": True
        },
        "uptime": int(time.time() % 86400), # Fake uptime
        "free_heap": random.randint(20000, 50000),
        "health": {
            "wifi_rssi": random.randint(-70, -40)
        }
    }
    
    # Convert the Python dictionary to a JSON string
    return json.dumps(data)

def main():
    if not CONNECTION_STRING:
        print("Error: AZURE_IOTHUB_DEVICE_CONNECTION_STRING is not set in .env.")
        return

    print("Starting ESP32 device simulator...")
    print(f"Sending messages to Azure IoT Hub for device: '{DEVICE_ID}'")

    try:
        # Create an instance of the device client
        device_client = IoTHubDeviceClient.create_from_connection_string(CONNECTION_STRING)
        
        # Connect the client
        device_client.connect()
        print("Simulator connected to Azure IoT Hub.")

        while True:
            # 1. Create the fake data payload
            payload = create_fake_sensor_data()
            
            # 2. Create an IoT Hub message
            message = Message(payload)
            message.content_encoding = "utf-8"
            message.content_type = "application/json"

            # 3. Send the message
            print(f"Sending message: {payload}")
            device_client.send_message(message)
            print("Message sent successfully.")
            
            # 4. Wait for the next interval
            time.sleep(MESSAGE_INTERVAL_SECONDS)

    except KeyboardInterrupt:
        print("Simulator stopped by user.")
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        if 'device_client' in locals() and device_client.connected:
            device_client.disconnect()
            print("Simulator disconnected.")

if __name__ == '__main__':
    main()