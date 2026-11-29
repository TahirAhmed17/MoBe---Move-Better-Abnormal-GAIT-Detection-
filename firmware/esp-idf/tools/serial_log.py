"""Record the board's serial output to a file (optionally resetting it first).

Usage:  python tools/serial_log.py <port> <seconds> <out.log> [--reset]
Uses pyserial (installed in the ESP-IDF Python environment).

ESP32-C6 USB-Serial-JTAG notes:
 * DTR/RTS drive the chip's reset/boot logic, so the port is opened with both lines LOW.
 * --reset pulses RTS (DTR low), like esptool's "Hard resetting via RTS pin".
 * The USB device can disappear/re-appear (re-enumerate) around a reset; the logger then
   re-opens the port and keeps recording. Events are written to stderr.
"""
import os, sys, time
import serial

port, secs, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
reset = '--reset' in sys.argv
t0 = time.time()
ev = lambda msg: print(f'[{time.time() - t0:6.2f}s] {msg}', file=sys.stderr)

def open_port():
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = port, 115200, 0.05
    s.dtr = False
    s.rts = False
    s.open()
    return s

s = None
n = 0
with open(out, 'wb') as f:
    while time.time() - t0 < secs:
        if s is None:
            if not os.path.exists(port):
                time.sleep(0.05)
                continue
            try:
                s = open_port()
                ev('port opened')
                if reset:
                    # esptool's USB-Serial-JTAG hard reset: RTS high (EN low), RTS low; after each
                    # RTS change re-send DTR so the host driver issues the line-state request.
                    s.rts = True
                    s.dtr = s.dtr
                    time.sleep(0.2)
                    s.rts = False
                    s.dtr = s.dtr
                    time.sleep(0.2)
                    reset = False
                    ev('reset pulse sent')
            except (serial.SerialException, OSError) as e:
                ev(f'open failed: {e}')
                s = None
                time.sleep(0.2)
                continue
        try:
            b = s.read(4096)
            if b:
                f.write(b)
                f.flush()
                n += len(b)
            elif not os.path.exists(port):
                raise serial.SerialException('device node disappeared')
        except (serial.SerialException, OSError) as e:
            ev(f'port lost ({e}); re-opening')
            try:
                s.close()
            except Exception:
                pass
            s = None
if s:
    s.close()
print(f'recorded {n} bytes in {secs:.0f} s -> {out}')
