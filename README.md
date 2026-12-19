# Two camera views of a ping-pong throw

The goal of this project is to track an orange ping-pong ball in 3D. A single camera shows where the ball appears in a picture, but it’s hard to tell how far away it is. Two cameras see the ball from slightly different angles. Eventually, we can use that difference to estimate its position in space.

The first step is to find out whether **both cameras can see the whole throw**. If the ball leaves one view halfway through its flight, we lose the second angle we need to estimate depth. This viewer puts both feeds side by side on a Mac so we can adjust the camera positions and check the overlap before collecting any data.

The current version is a live preview. The Pi uses software synchronisation. The viewer doesn’t yet pair frames, record video or track the ball.

## How a frame gets from the Pi to the browser

Two Camera Module 3 cameras connect to a Raspberry Pi 5. The Pi handles the cameras, and the Mac runs a small web server so we can watch both feeds in a browser.

```text
Raspberry Pi 5                         Mac
Camera 0 ─┐                                      ┌─ Camera 0 view
          ├─ cameras.py ── SSH ──▶ main.py ── HTTP ┤
Camera 1 ─┘                                      └─ Camera 1 view
                                                     index.html
```

### The Mac starts the cameras

[main.py](main.py) sends [cameras.py](cameras.py) to the Pi over SSH. The Pi runs the script for the duration of the viewing session.

### The Pi streams both views

The two cameras are mounted upside down, roughly 20 cm apart. Picamera2 rotates both views 180° and requests **1536 × 864 at 110 fps** per camera. This leaves room for the client to shorten frames while adjusting its timing, as described in [Raspberry Pi’s software sync guide](https://www.raspberrypi.com/documentation/accessories/camera-software.html#software-camera-synchronisation). The independent preview still targets 120 fps.

Camera 1 starts first as the client. Camera 0 then starts as the timing server. The Pi waits up to 12 seconds for both cameras to report `SyncReady` before streaming. This confirms startup readiness. Measuring timestamp differences between individual frames is a separate step.

To reduce the amount of data sent over SSH, the Pi compresses a **768 × 432** preview from each camera as a JPEG. Each image travels with its camera number, sensor timestamp and camera settings. The Pi releases the full-resolution frames without saving or transmitting them.

### The browser displays the latest images

[main.py](main.py) keeps the latest image from each camera and serves [index.html](index.html) on the Mac. The page displays both feeds side by side, along with the sensor and received frame rates, data throughput and estimated skipped frames. Matching frame rates alone don’t establish that the cameras captured the same moment.

The viewer has shared exposure and gain controls. In automatic mode, each camera adjusts to the light independently. In manual mode, both receive the same settings. Focus stays fixed, and white balance is automatic by default.
