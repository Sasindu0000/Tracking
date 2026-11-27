"""ESP32 status lights and alarm over USB serial.

  * set_esp32_led / esp32_report  - the light follows the people the chosen camera sees right now
  * esp32_event_blink             - Authorized event: green 2 s, Blocked event: red 2 s
  * apply_alarm_armed / trigger_blocked_alarm - the board's alarm
  * a watchdog thread reconnects when the USB cable is re-plugged

State that other code reads (esp32_serial, esp32_last_status, ...) is REBOUND here, so read it
as esp32.<name> - never "from ... import" it (you would keep the old value).
"""
import os
import sqlite3
import time
from datetime import datetime

from smart_security import database


# Optional ESP32 serial output. Face detection/recognition/anti-spoofing modules remain unchanged.
try:
    import serial
except ImportError:
    serial = None


ESP32_PORT = os.environ.get("ESP32_PORT", "COM3")  # Set to the ESP32 COM port in Device Manager.


ESP32_BAUD = 115200


esp32_serial = None


esp32_lock = __import__("threading").Lock()


esp32_last_status = None


esp32_alarm_enabled = False


esp32_port_in_use = ESP32_PORT          # the port actually opened (may be auto-detected)


esp32_board_log = __import__("collections").deque(maxlen=30)   # (time text, line, seq) the board printed


esp32_board_seq = 0                      # running count of board lines (the deque above drops old ones)


esp32_last_error = ""


_esp32_generation = 0                    # bumped on every (re)connect: an old reader thread stops itself


ESP32_USB_NAMES = ("CP210", "CH340", "CH910", "CH9102", "USB-SERIAL", "USB TO UART", "USB SERIAL", "FTDI", "ESP32")


def _esp32_port_candidates():
    """The configured port first (Settings > Alarm, else the ESP32_PORT env), then any other
    USB-to-serial adapter the PC can see - the ESP32 sometimes comes back as another COM number."""
    configured = ESP32_PORT
    try:
        with sqlite3.connect(database.DB_PATH, timeout=1) as db_:
            row = db_.execute("SELECT setting_value FROM app_settings WHERE setting_key='esp32_port'").fetchone()
            if row and str(row[0]).strip():
                configured = str(row[0]).strip()
    except Exception:
        pass
    out = [configured]
    try:
        from serial.tools import list_ports
        for p_ in list_ports.comports():
            desc = f"{p_.description} {p_.manufacturer or ''}".upper()
            if p_.device not in out and any(k in desc for k in ESP32_USB_NAMES):
                out.append(p_.device)
    except Exception:
        pass
    return out


ESP32_FAIL_LOG_SECONDS = 300.0           # repeat an unchanged "connection failed" line at most this often
_esp32_fail_logged = {"msg": "", "at": 0.0}


def connect_esp32():
    """Open the ESP32 serial connection (configured port, else an auto-detected USB adapter)
    and start the reader that watches the board's replies."""
    global esp32_serial, esp32_port_in_use, esp32_last_error, _esp32_generation
    if serial is None:
        esp32_last_error = "pyserial is not installed: python -m pip install pyserial"
        print("[ESP32] pyserial is not installed; run: python -m pip install pyserial")
        return
    errors = []
    for port in _esp32_port_candidates():
        try:
            ser = serial.Serial(port, ESP32_BAUD, timeout=0.5, write_timeout=2)
        except Exception as exc:
            errors.append(f"{port}: {exc}")
            continue
        time.sleep(1.5)   # opening the port resets the board; it is ready after ~0.2 s
        with esp32_lock:
            esp32_serial = ser
            esp32_port_in_use = port
            _esp32_generation += 1
            gen = _esp32_generation
        esp32_last_error = ""
        _esp32_fail_logged.update(msg="", at=0.0)   # a later disconnect is reported again
        print(f"[ESP32] Connected on {port}")
        __import__("threading").Thread(target=_esp32_reader, args=(ser, gen), daemon=True,
                                       name="ESP32-reader").start()
        return
    esp32_serial = None
    esp32_last_error = "; ".join(errors) or "no serial port found"
    # The watchdog retries every 5 s while the board is unplugged: say so ONCE (again only when the
    # reason changes, or every ESP32_FAIL_LOG_SECONDS) instead of filling the console with it.
    now = time.monotonic()
    if esp32_last_error != _esp32_fail_logged["msg"] or now - _esp32_fail_logged["at"] >= ESP32_FAIL_LOG_SECONDS:
        first = not _esp32_fail_logged["msg"]
        _esp32_fail_logged.update(msg=esp32_last_error, at=now)
        print(f"[ESP32] Connection failed: {esp32_last_error}"
              + (" - retrying every 5 s in the background (only changes are logged)" if first else ""))
        if any("denied" in e.lower() or "permission" in e.lower() for e in errors):
            print("[ESP32] The port is in use - close the Arduino Serial Monitor / esp32_led.py tester.")


def _esp32_reader(ser, gen):
    """Read what the board prints. The firmware IGNORES status (LED) commands while its alarm
    is OFF and boots with the alarm OFF - so after a board reset, or whenever it says it
    ignored a command while the app is armed, the app re-arms it and resends the colour."""
    global esp32_serial, esp32_last_status, esp32_board_seq
    while gen == _esp32_generation:
        try:
            raw = ser.readline()
        except Exception as exc:
            if gen == _esp32_generation:
                print(f"[ESP32] Connection lost ({exc}) - reconnecting automatically")
                with esp32_lock:
                    esp32_serial = None
                try:
                    ser.close()
                except Exception:
                    pass
            return
        if not raw:
            continue
        line = raw.decode(errors="replace").strip()
        if not line:
            continue
        if line.count("�") > 3:
            # Not text at 115200 baud: the board's boot ROM (74880 baud) after a RESET / power dip,
            # or electrical noise on the USB cable. Show it readably instead of a row of '?'.
            line = f"[unreadable bytes from board - reset or USB noise] {raw[:12].hex(' ')}"
            print(f"[ESP32] {line}")
        esp32_board_seq += 1
        esp32_board_log.append((datetime.now().strftime("%H:%M:%S"), line, esp32_board_seq))
        reset = "Controller Ready" in line
        ignored = "command ignored" in line.lower()
        if esp32_alarm_enabled and (reset or ignored):
            print(f"[ESP32] Board said '{line}' while armed - re-arming and resending the LED status")
            esp32_last_status = None
            send_esp32_command("ALARM_ON")


def _esp32_watchdog():
    """Reconnect every 5 s while the board is not connected (USB unplugged / port busy at start)."""
    while True:
        time.sleep(5)
        if serial is None or (esp32_serial is not None and getattr(esp32_serial, "is_open", False)):
            continue
        connect_esp32()
        if esp32_serial is not None:
            try:
                with sqlite3.connect(database.DB_PATH, timeout=1) as db_:
                    row = db_.execute("SELECT setting_value FROM app_settings WHERE setting_key='alarm_enabled'").fetchone()
                apply_alarm_armed(bool(row) and row[0] == "1")
            except Exception as exc:
                print(f"[ESP32] Could not restore the alarm state: {exc}")


def start_esp32_watchdog():
    __import__("threading").Thread(target=_esp32_watchdog, daemon=True, name="ESP32-watchdog").start()


def send_esp32_command(command):
    """Send an explicit command such as ALARM_ON / ALARM_OFF over the open serial connection."""
    global esp32_last_status, esp32_alarm_enabled
    command = str(command or "").strip().upper()
    if command not in ("ALARM_ON", "ALARM_OFF", "AUTHORIZED", "BLOCKED", "UNKNOWN"):
        print(f"[ESP32] Rejected invalid command: {command}")
        return False

    with esp32_lock:
        if esp32_serial is None or not getattr(esp32_serial, "is_open", False):
            print("[ESP32] Cannot send command: serial connection is not open")
            return False
        try:
            esp32_serial.write((command + "\n").encode("utf-8"))
            esp32_serial.flush()
            if command == "ALARM_ON":
                esp32_alarm_enabled = True
                esp32_last_status = None
            elif command == "ALARM_OFF":
                esp32_alarm_enabled = False
                esp32_last_status = None
            elif command in ("AUTHORIZED", "BLOCKED", "UNKNOWN"):
                esp32_last_status = command
            print(f"[ESP32] Command sent: {command}")
            return True
        except Exception as exc:
            print(f"[ESP32] Command send failed: {exc}")
            return False


def set_esp32_led(status):
    """Send only changed statuses; non-authorized statuses switch both LEDs off."""
    global esp32_last_status
    status = str(status or "UNKNOWN").strip().upper()
    if status not in ("AUTHORIZED", "BLOCKED"):
        status = "UNKNOWN"
    # Do not let recognition events turn LEDs back on while Alarm System is OFF.
    if not esp32_alarm_enabled:
        return
    with esp32_lock:
        if esp32_serial is None or not getattr(esp32_serial, "is_open", False):
            return
        if status == esp32_last_status:
            return
        try:
            esp32_serial.write((status + "\n").encode("utf-8"))
            esp32_last_status = status
            print(f"[ESP32] LED status: {status}")
        except Exception as exc:
            print(f"[ESP32] Send failed: {exc}")


# True while a Blocked face is currently triggering the alarm (so ALARM_ON is sent
# once per blocked episode, not every frame).
esp32_blocked_active = False


def apply_alarm_armed(armed):
    """Set the armed state in memory AND on the ESP32 (if connected).

    The in-memory flag is set regardless of whether the board is reachable, so the
    alarm works the moment the ESP32 (re)connects - it no longer depends on the
    board being plugged in at the exact moment the alarm is switched on.
    """
    global esp32_alarm_enabled, esp32_last_status, esp32_blocked_active
    esp32_alarm_enabled = bool(armed)
    esp32_last_status = None
    if not armed:
        esp32_blocked_active = False
    if esp32_serial is not None and getattr(esp32_serial, "is_open", False):
        send_esp32_command("ALARM_ON" if armed else "ALARM_OFF")
    return esp32_alarm_enabled


def trigger_blocked_alarm():
    """Start the alarm the first time a Blocked face appears (armed systems only)."""
    global esp32_blocked_active
    if esp32_alarm_enabled and not esp32_blocked_active:
        esp32_blocked_active = True
        send_esp32_command("ALARM_ON")  # sound/arm the siren on a blocked person
        print("[ESP32] Alarm triggered: blocked face detected")


def clear_blocked_alarm():
    """A blocked face is no longer present; allow the next one to re-trigger."""
    global esp32_blocked_active
    esp32_blocked_active = False


# ONE decision drives the board. Every camera worker used to send its own LED command each
# cycle, so a camera that saw nobody switched the LEDs off right after another had lit them.
# Now each camera only REPORTS what it sees; the camera chosen in Settings > Alarm > "Camera
# for ESP32 Signal" (or "All cameras": Blocked beats Authorized beats nothing) decides.
ESP32_REPORT_STALE_SECONDS = 3.0


_esp32_reports = {}            # camera_id -> (status, monotonic time)


_esp32_reports_lock = __import__("threading").Lock()


_esp32_choice_cache = {"value": "all", "at": -1e9}


esp32_test_until = 0.0          # Settings "Test Lights" is running: camera reports wait


def esp32_signal_camera():
    """'all' or a camera id (str) - which camera drives the ESP32 (cached 2 s)."""
    now = time.monotonic()
    if now - _esp32_choice_cache["at"] >= 2.0:
        _esp32_choice_cache["at"] = now
        try:
            with sqlite3.connect(database.DB_PATH, timeout=1) as db_:
                row = db_.execute("SELECT setting_value FROM app_settings WHERE setting_key='esp32_camera'").fetchone()
            _esp32_choice_cache["value"] = (str(row[0]).strip() if row and str(row[0]).strip() else "all")
        except Exception:
            pass
    return _esp32_choice_cache["value"]


def esp32_decide(reports, choice, now):
    """BLOCKED / AUTHORIZED / UNKNOWN from {camera_id: (status, t)} (pure - unit tested)."""
    fresh = {cam: st for cam, (st, t) in reports.items() if now - t <= ESP32_REPORT_STALE_SECONDS}
    if choice != "all":
        fresh = {cam: st for cam, st in fresh.items() if str(cam) == str(choice)}
    if "BLOCKED" in fresh.values():
        return "BLOCKED"
    if "AUTHORIZED" in fresh.values():
        return "AUTHORIZED"
    return "UNKNOWN"


ESP32_LED_HOLD_SECONDS = 2.0   # a colour stays on this long after the person was last recognised


_esp32_seen = {}               # camera_id -> {"BLOCKED": t, "AUTHORIZED": t} last time each was seen


esp32_signal_source = {"camera": None, "status": "UNKNOWN"}   # which camera the LEDs follow now (Settings page)


def esp32_held_status(seen, status, now, hold=ESP32_LED_HOLD_SECONDS):
    """Per-camera hold (pure - unit tested): one frame where the face is turned / blurred must
    not switch the light off - a colour stays for `hold` s after it was last seen. Blocked wins."""
    if status in ("BLOCKED", "AUTHORIZED"):
        seen[status] = now
    if now - seen.get("BLOCKED", -1e9) <= hold:
        return "BLOCKED"
    if now - seen.get("AUTHORIZED", -1e9) <= hold:
        return "AUTHORIZED"
    return "UNKNOWN"


def esp32_report(camera_id, status):
    """A camera worker reports what it sees this cycle; the chosen camera(s) drive the board."""
    status = status if status in ("BLOCKED", "AUTHORIZED") else "UNKNOWN"
    now = time.monotonic()
    cam = int(camera_id)
    with _esp32_reports_lock:
        held = esp32_held_status(_esp32_seen.setdefault(cam, {}), status, now)
        _esp32_reports[cam] = (held, now)
        reports = dict(_esp32_reports)
    if now < esp32_test_until:
        return
    choice = esp32_signal_camera()
    final = esp32_decide(reports, choice, now)
    if final == "BLOCKED":
        trigger_blocked_alarm()
    else:
        clear_blocked_alarm()


ESP32_PULSE_SECONDS = 2.0      # an Authorized / Blocked EVENT blinks its colour this long, then both LEDs go off


_esp32_pulse = {"led": "UNKNOWN", "until": 0.0, "token": 0}


_esp32_pulse_lock = __import__("threading").Lock()


def esp32_pulse_step(state, status, now, pulse=ESP32_PULSE_SECONDS):
    """A new event arrived: (LED command to send now, blink started?) - pure, unit tested.
    Authorized -> green for `pulse` s, Blocked -> red for `pulse` s, then off. A new event restarts
    the 2 s; a red blink is never cut short by a green one (fail-safe)."""
    status = str(status or "").strip().upper()
    if status not in ("AUTHORIZED", "BLOCKED"):
        return None, False   # Unknown / Candidate / profile markers: no blink
    if state["led"] == "BLOCKED" and now < state["until"] and status == "AUTHORIZED":
        return None, False
    state["led"], state["until"] = status, now + pulse
    return status, True


def esp32_event_blink(camera_id, status):
    """Called right after an event row is saved. Blinks only for the camera chosen in
    Settings > Alarm > Camera for ESP32 Signal ("all" = any camera). No anti-spoofing condition."""
    choice = esp32_signal_camera()
    if choice != "all" and str(choice) != str(camera_id):
        return
    if time.monotonic() < esp32_test_until:
        return   # Settings "Test Lights" is running
    with _esp32_pulse_lock:
        led, started = esp32_pulse_step(_esp32_pulse, status, time.monotonic())
        if not started:
            return
        _esp32_pulse["token"] += 1
        token = _esp32_pulse["token"]
    esp32_signal_source.update(camera=int(camera_id), status=led)
    global esp32_last_status
    esp32_last_status = None   # always send: a 2nd event of the same colour restarts the blink
    set_esp32_led(led)
    print(f"[ESP32] Event on camera {camera_id}: {led} blink {ESP32_PULSE_SECONDS:g} s")
    t_ = __import__("threading").Timer(ESP32_PULSE_SECONDS, _esp32_pulse_off, args=(token,))
    t_.daemon = True
    t_.start()


def _esp32_pulse_off(token):
    with _esp32_pulse_lock:
        if _esp32_pulse.get("token") != token:
            return   # a newer event's blink is running
        _esp32_pulse["led"] = "UNKNOWN"
    esp32_signal_source.update(camera=None, status="UNKNOWN")
    set_esp32_led("UNKNOWN")


def _esp32_status():
    connected = esp32_serial is not None and bool(getattr(esp32_serial, "is_open", False))
    return {"connected": connected, "port": esp32_port_in_use, "baud": ESP32_BAUD,
            "pyserial_installed": serial is not None, "error": "" if connected else esp32_last_error,
            "led": esp32_last_status or "UNKNOWN", "armed": bool(esp32_alarm_enabled),
            "signal_camera": esp32_signal_camera(),
            "source_camera": esp32_signal_source.get("camera"),
            "board_log": [f"{t} {l}" for t, l, _ in list(esp32_board_log)[-8:]]}
