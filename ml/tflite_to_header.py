# --- Configuration ---
input_filename = 'people_counter_model.tflite' # Or your .tflite file name
output_filename = 'people_counter_model.h'
array_name = 'g_model' # Use the variable name you prefer
# ---------------------

try:
    # Read all the binary data from the input file
    with open(input_filename, 'rb') as f:
        binary_data = f.read()

    data_len = len(binary_data)

    # Open the output file to write the C header
    with open(output_filename, 'w') as f:
        # Write the C array definition
        f.write(f'alignas(16) const unsigned char {array_name}[] = {{\n  ')

        # Write each byte as a correctly formatted hex value
        for i, byte in enumerate(binary_data):
            f.write(f'0x{byte:02x}, ')
            # Add a newline every 12 bytes for readability
            if (i + 1) % 12 == 0:
                f.write('\n  ')

        # Finalize the array and add the length variable
        f.write('\n};\n\n')
        f.write(f'const unsigned int {array_name}_len = sizeof({array_name});\n')

    print(f"Successfully converted '{input_filename}' to '{output_filename}'")
    print(f"Array name: '{array_name}', Length: {data_len} bytes.")

except FileNotFoundError:
    print(f"Error: Input file '{input_filename}' not found.")
except Exception as e:
    print(f"An error occurred: {e}")