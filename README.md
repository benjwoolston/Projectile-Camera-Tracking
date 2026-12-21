# Two camera views of a ping-pong throw

The goal of this project is to track an orange ping-pong ball in 3D. A single camera shows where the ball appears in a picture, but it’s hard to tell how far away it is. Two cameras see the ball from slightly different angles. The Mac uses that difference to estimate the ball’s position in space.

The first step is to find out whether **both cameras can see the whole throw**. If the ball leaves one view halfway through its flight, we lose the second angle we need to estimate depth. This viewer puts both feeds side by side on a Mac so we can adjust the camera positions and check the overlap before collecting any data.

The Mac uses matched checkerboard photographs to calculate how the cameras are positioned relative to each other. The website shows either the original feeds or a rectified pair with matching horizontal guides. It can measure a stationary ball or record a throw for offline 3D tracking.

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

The two cameras are mounted upside down, roughly 20 cm apart. Picamera2 rotates both views 180° and requests **1536 × 864 at 100 fps** per camera. This leaves room for the client to shorten frames while adjusting its timing, as described in [Raspberry Pi’s software sync guide](https://www.raspberrypi.com/documentation/accessories/camera-software.html#software-camera-synchronisation). Both modes default to 100 fps. At 120 fps there is less room for sync corrections.

Camera 1 starts first as the client. Camera 0 then starts as the timing server. The Pi waits up to 12 seconds for both cameras to report `SyncReady` before streaming. This confirms startup readiness.

The frame rate menu changes both cameras together from 50 to 120 fps in steps of 10. The optional `--fps` argument sets the starting value.

Both cameras share one Pi, so their IPv4 sync messages can stay on its loopback interface (`lo`) even when SSH uses IPv6. [setup-sync.sh](setup-sync.sh) installs a small systemd service on the Pi that restores the route for `239.255.255.250/32` at each boot. The route applies to all Pi traffic sent to that address.

To reduce the amount of data sent over SSH, the Pi compresses a **768 × 432** preview from each camera as a JPEG. Each image travels with its camera number, sensor timestamp and camera settings. Checkerboard captures and stationary measurements use uncompressed full-resolution images. Throws use full-resolution JPEGs.

### Why we use a floodlight and 100 fps

The floodlight puts more light on the orange ball so both cameras can use shorter exposures. This reduces motion blur and helps the detector pick out the ball’s edge.

We changed the default from 110 to **100 fps** for synchronised capture. A floodlight on a 50 Hz supply can pulse twice per mains cycle, giving 100 light pulses per second. At 100 fps, each frame starts about 10 ms after the previous one, matching that pulse interval. This can reduce the strobe effect. The cameras synchronise with each other independently of the light, so some flicker or horizontal banding may remain.

### The browser displays the latest images

[main.py](main.py) keeps the latest image from each camera and serves [index.html](index.html) on the Mac. The page displays both feeds side by side, along with the sensor and received frame rates, data throughput and estimated skipped frames. Matching frame rates alone don’t establish that the cameras captured the same moment.

The viewer has shared exposure and gain controls. In automatic mode, each camera adjusts to the light independently. In manual mode, both receive the same settings. Focus stays fixed, and white balance is automatic by default.

### How the Mac pairs frames

The Mac compares sensor timestamps from the Pi. Each preview frame can be used once. A pair is accepted when its absolute timestamp difference is within the live threshold of **25–200 µs** (default 50 µs). The red section marks 25–50 µs. At 8 m/s the ball travels 0.4 mm in 50 µs. This is a timing tolerance, not a guarantee of 3D accuracy.

The website reports accepted pairs per second and the latest, median and maximum absolute timestamp difference for accepted pairs over the last second. The two live panels still update independently. The Mac keeps the latest matched preview pair separately.

Changing the rate clears queued pairs and starts fresh timing, throughput and skipped-frame measurements. The skew limit stays the same. The lens calibration still applies while focus, crop and camera positions remain fixed.

Changing the threshold resets pairing statistics, leaving camera streams and skipped-frame counts running. The viewer counts rejected pairs when the difference exceeds the selected threshold but stays below half a frame period. For larger gaps the older frame counts as unmatched. Missing timestamps and expired frames also count as unmatched. The paired percentage excludes frames still waiting for a partner and frames that never reached the Mac. Independent preview disables pairing.

### Checkerboard capture

New sessions default to **8 × 8 squares**, each **25 mm** wide. Existing sessions retain their recorded square size. The intersections inside the board form a **7 × 7 grid of 49 corners**. The Calibration panel accepts different board dimensions for future sessions.

[calibration.py](calibration.py) uses OpenCV on the Mac to highlight corners on matched previews. These images help with positioning. **Capture pair** requests fresh 1536 × 864 images from both cameras. The Mac checks the sensor timestamps against the current pairing threshold and retries timing misses up to twice. The transfer can briefly slow the preview.

Both full-resolution images must show the complete inner grid. The square pattern has no unique top-left corner, so the Mac orders corners by their position in the image. It rejects ambiguous orientations and near-duplicate poses. The progress indicator has a target of 20 varied poses. It measures the number of saved pairs, not calibration accuracy.

Each new session creates a separate folder under `calibration_data/` on the Mac. The folder contains the board measurements and one directory per accepted pose. Each directory holds two unmarked, lossless PNGs, the image coordinates of the corners, camera settings, sensor timestamps and signed skew (camera 1 minus camera 0). Git ignores these local files.

### Stereo calibration

**Calculate calibration** and the offline version of [calibration.py](calibration.py) use the same OpenCV calculation. The saved corners and board measurements are enough to repeat it with the Pi switched off. Every pair in the selected session counts, including any beyond the target of 20.

OpenCV fits both lenses and the relative camera positions together. The model assumes square pixels and estimates one radial distortion coefficient per lens. The measured square width sets the scale in metres. The approximate 20 cm spacing serves only as a comparison.

The session’s `calibration.json` stores both camera matrices, distortion coefficients, rotation and translation from camera 0 to camera 1, and the distance between the lens centres. Camera 0 is the origin, with x pointing right, y down and z forward. The calibration belongs to that mounting arrangement, focus and image size.

The RMS reprojection error measures how far the model's projected corners fall from their detected positions in pixels. The file includes errors for each camera and pose. A separate check at a known distance is needed to measure depth accuracy.

### Rectified view

The Mac loads the newest session with a saved `calibration.json`. It scales the lens matrices to the 768 × 432 previews and builds an OpenCV pixel map for each camera. These maps correct lens distortion and align the two views, cropping the edges to avoid blank borders.

The website displays the most recent accepted pair as one side-by-side image. Matching features should sit on the same horizontal line. Their horizontal separation changes with depth. The alignment lines are optional, and the panel shows the session, lens spacing and timestamp difference for the displayed pair.

The combined display requests up to 30 updates per second. Capture and pairing continue at their own rate. If no fresh pair arrives for half a second, the image clears. The original images and full-resolution calibration captures stay unchanged.

### Stationary ball check

**Measure ball** requests a fresh 1536 × 864 pair within the selected timing threshold. On the Mac, [ball.py](ball.py) finds a single round orange region in each frame, corrects the centre coordinates for lens distortion and triangulates the position in metres relative to camera 0. It checks that the centres agree with the stereo geometry and that the apparent size is plausible for a 40 mm ball.

The detector smooths colour noise and looks for a strongly saturated ball. It accepts bright yellow highlights from the floodlight when part of the ball is still orange. It adjusts the brightness cutoff for each image to keep the shaded edge of the ball while excluding darker reflections.

The green outline shows a circle fitted to the visible outer rim. The fit ignores points well inside the rim, where a shadow or reflection can cut into the orange region. The cross marks the fitted centre used for triangulation.

The rectified display freezes with a cross on each detected centre, even when a measurement fails. If either centre is missing or the projected position misses either centre by more than two full-resolution pixels, the viewer explains why it withheld the reading.

X points right, Y down and Z forward. The optional known depth is measured along camera 0’s forward axis to the plane through the ball’s centre. The signed error is the measured Z minus that reference, in millimetres. The reference only affects the comparison. The website discards the reading when live preview resumes.

### Current depth measurements

Across 14 captures of the stationary ball at roughly 70 cm, the measured depth ranged from 704.4 to 706.4 mm. The readings varied by **up to about 2 mm**. This measures repeatability at one position. Establishing absolute depth error requires comparison with an independently measured distance.

### Recording and tracking a throw

**Record throw** in the rectified view starts a three-second countdown. At **Throw now!** the Pi pauses the preview and buffers five seconds of 1536 × 864 JPEGs at quality 90 in memory. It then sends both sequences to the Mac over SSH. Short exposures help keep the ball round enough to detect. At 8 m/s the ball moves 4 mm during a 500 µs exposure.

The Mac saves the images, frame metadata and a copy of the calibration in `throws/<throw_id>/`. Git ignores these folders. [throw.py](throw.py) pairs the original images by sensor timestamp using the selected threshold, finds the ball in each image and triangulates its centre. The viewer reports the number of matched pairs per second of recording and how many yielded a 3D position.

`track.csv` covers the whole recording, including any time the ball is held still. Each pair uses the midpoint of its sensor timestamps. The file includes elapsed seconds, XYZ in metres relative to camera 0, signed skew in microseconds and a quality flag. Missing frames, timing failures and unreliable detections leave gaps. The interactive graph in the viewer and `path.html` supports dragging to rotate, scrolling to zoom and hovering over a point to see its time and position. The toolbar allows panning and resetting the view. The HTML works offline and `path.png` keeps a static copy. Both plots use colour for time and put −Y on the vertical axis so the ball rises on screen as it rises in the room.

### Scanning the room before a throw

**Scan room** in the rectified view gives a three-second countdown, then captures five synchronised, uncompressed 1536 × 864 pairs. The room should be still and clear of people and the ball. [room.py](room.py) compares each pair in both directions. At least three pairs must agree within one pixel of the median horizontal offset. The calibration converts those offsets into metres relative to camera 0.

For the room only, the Mac reduces each image to 768 × 432 and retries gaps at 384 × 216 and 192 × 108. The ball still uses the original full-resolution images.

The Mac filters small disconnected clusters and extreme depths. It fills gaps up to 24 pixels wide when the two sides are within 10 cm of each other in depth. These estimates come from the original neighbours, so a filled area cannot grow into a larger hole. The viewer reports stereo coverage and filled coverage separately, before the graph is simplified.

Each occupied 2 × 2 tile contributes one coloured point to the graph. A stereo match takes priority over a filled point. This keeps the graph responsive while retaining sparsely covered areas. Small objects or distant features can be lost during filtering.

The latest successful scan for the same calibration is reused after restart. Scans live in `calibration_data/<session>/scans/` with an interactive graph, PNG, calibration and point cloud. Each throw gets a copy of its scan. Moving the rig or rearranging the room calls for a new scan. Changing the cameras’ relative positions or focus also requires recalibration.

Without a saved scan, the Mac uses up to seven pairs from the recording to estimate the background. The graph uses the front scan to estimate the floor and walls where enough points agree on a plane. It filters detached clusters and allows connected recesses up to 30 cm behind the fitted back wall. The original scan stays unchanged.

**Estimated fill** follows nearby points’ depth relative to the fitted floor or wall. It borrows colour and depth from the same local layer, keeping steps greater than 25 mm separate. A check from camera 0 rejects fill that would cover a deeper observed surface. Estimates stay within the observed outline and 45 cm of support. Thin details and openings with no depth observations can still be missed. The viewer looks for broad furniture faces closer than the back wall. It estimates a side only when the scan also contains points extending back along that edge. The estimated side ends at the supported depth. Opaque points keep the wall from showing through furniture. The legend can hide the right wall and its fill together for a cutaway view. Other estimated areas have their own toggle. Front, left, right and overhead views all use the same geometry. Hidden surfaces remain uncertain and the fill never changes the ball coordinates. Older scans retain their original point count until a new scan is taken.

The **▶ Play** button beside the measured-time slider plays the throw once from the start using the recorded timestamps. Dragging the slider stops playback. The slider moves the orange marker between measured positions, skipping gaps. Its label shows the elapsed time for each sample. The room is for visual context only and does not change the ball coordinates or establish that a collision occurred.

Both cameras must see the same surface. Plain walls, reflections and hidden areas can leave gaps or stray points. The cameras must stay fixed throughout the recording. If the scene has too little matching detail, the graph shows the trajectory alone. The saved graphs can reveal the room and stay in the Git-ignored `throws/` folder.
