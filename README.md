# Two camera views of a ping-pong throw

The goal of this project is to track an orange ping-pong ball in 3D. A single camera shows where the ball appears in a picture, but it’s hard to tell how far away it is. Two cameras see the ball from slightly different angles. Eventually, we can use that difference to estimate its position in space.

The first step is to find out whether **both cameras can see the whole throw**. If the ball leaves one view halfway through its flight, we lose the second angle we need to estimate depth. This viewer puts both feeds side by side on a Mac so we can adjust the camera positions and check the overlap before collecting any data.

The current version is a live preview. The cameras run independently, and the viewer doesn’t record video, synchronise frames or track the ball yet.

## How a frame gets from the Pi to the browser

Two Camera Module 3 cameras connect to a Raspberry Pi 5. The Pi handles the cameras, and the Mac runs a small web server so we can watch both feeds in a browser.

```text
Raspberry Pi 5                         Mac
Camera 0 ─┐                                      ┌─ Camera 0 view
          ├─ cameras.py ── SSH ──▶ main.py ── HTTP ┤
Camera 1 ─┘                                      └─ Camera 1 view
                                                     index.html
```

### 1. The Mac starts the cameras

The entry point is [main.py](main.py). When you run it, `ssh_command()` reads [cameras.py](cameras.py) and sends the code to the Pi over SSH. 

### 2. The Pi streams both views

[cameras.py](cameras.py) rotates both views 180° because the cameras are mounted upside down. It labels each image with its camera number and size so both feeds can share one SSH connection.

### 3. The browser displays the latest images

[main.py](main.py) keeps the newest image from each camera and serves [index.html](index.html) on the Mac. Each camera requests **1536 × 864 at 120 fps**. The page shows the rate the Mac actually receives. Matching rates don’t guarantee that both cameras captured the same moment.

The browser opens when the first image arrives. 

Closing the tab alone leaves the cameras running.

## Test without a Pi

Run `/usr/bin/python3 -m unittest discover -s tests -v` from the project folder to check the camera settings and simulated video streams.
