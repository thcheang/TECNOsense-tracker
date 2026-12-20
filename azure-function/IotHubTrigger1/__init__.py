import logging
import json
import azure.functions as func

def main(event: func.EventHubEvent, outputDocument: func.Out[func.Document]) -> None:
    """
    Processes a single IoT Hub message and saves to Cosmos DB.
    """
    logging.info("--- FUNCTION STARTED ---")

    try:
        # Process the single event directly
        raw_body = event.get_body().decode('utf-8')
        logging.info(f'Received message: {raw_body}')
        
        data = json.loads(raw_body)
        device_id = data.get('deviceId')
        logging.info(f"Processing data from device: {device_id}")

        # Create document for Cosmos DB
        document = {
            "id": f"{device_id}_{event.sequence_number}",
            "deviceId": device_id,
            "timestamp": event.enqueued_time.isoformat(),
            "sequenceNumber": event.sequence_number,
            "offset": event.offset,
            "partitionId": event.partition_key,
            "sensorData": data
        }

        # Save to Cosmos DB using the output binding
        outputDocument.set(func.Document.from_dict(document))
        logging.info(f"✅ Successfully processed and saved message from device: {device_id}")
        
        # At the end of your try block:
        return None

    except json.JSONDecodeError as e:
        logging.error(f"Failed to parse JSON: {e}")
        raise
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")
        raise