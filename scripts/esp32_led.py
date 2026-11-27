
import time
import serial
from serial.tools import list_ports

# ESP32 serial configuration
COM_PORT = "COM3"
BAUD_RATE = 115200


def list_available_ports():
    print("\nAvailable serial ports:")

    ports = list(list_ports.comports())

    if not ports:
        print("  No serial ports found.")
        return

    for port in ports:
        print(f"  {port.device} - {port.description}")


def main():
    list_available_ports()

    try:
        with serial.Serial(
            port=COM_PORT,
            baudrate=BAUD_RATE,
            timeout=1,
            write_timeout=2
        ) as esp32:

            # Allow ESP32 to initialize
            time.sleep(2)

            # Clear startup messages from the input buffer
            esp32.reset_input_buffer()

            print(f"\nConnected to ESP32 on {COM_PORT}")
            print("\nAvailable commands:")
            print("  AUTHORIZED - Green LED blinks")
            print("  BLOCKED    - Red LED blinks")
            print("  UNKNOWN    - Status LEDs OFF")
            print("  ALARM_ON   - Enable alarm system")
            print("  ALARM_OFF  - Disable alarm and turn both LEDs OFF")
            print("  EXIT       - Close the program\n")

            while True:
                status = input("Enter command: ").strip().upper()

                if status == "EXIT":
                    print("Closing connection...")
                    break

                valid_commands = (
                    "AUTHORIZED",
                    "BLOCKED",
                    "UNKNOWN",
                    "ALARM_ON",
                    "ALARM_OFF"
                )

                if status not in valid_commands:
                    print("Invalid command. Please try again.")
                    continue

                # Send command to ESP32
                message = status + "\n"
                esp32.write(message.encode("utf-8"))
                esp32.flush()

                print(f"Sent to ESP32: {status}")

                # Display ESP32 response, if available
                time.sleep(0.1)

                while esp32.in_waiting > 0:
                    response = esp32.readline().decode(
                        "utf-8",
                        errors="replace"
                    ).strip()

                    if response:
                        print(f"ESP32: {response}")

    except serial.SerialException as error:
        print(f"\nSerial connection error: {error}")
        print("Check the USB cable and COM port.")
        print("Close other programs using the ESP32 serial port.")

    except KeyboardInterrupt:
        print("\nProgram stopped.")

    finally:
        print("Program ended.")


if __name__ == "__main__":
    main()
