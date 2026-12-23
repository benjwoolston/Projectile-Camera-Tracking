# Tracking a ping-pong ball in 3D

I built a stereo camera system to measure the flight of an orange ping-pong ball. I can record a five-second throw, rotate the resulting 3D path and replay the ball’s movement against a scan of the room.

[Try the interactive 3D demo](https://benjwoolston.github.io/Projectile-Camera-Tracking/) · Replay five throws and switch between both camera views.

## How I keep the demo videos small

For each five-second throw, I capture 500 JPEG images per camera at 100 frames per second. I keep the original images and their sensor timestamps on my Mac so I can repeat the 3D tracking.

For the demo, I use FFmpeg to encode each camera’s JPEG sequence as an H.264 video in an MP4 file. Most of the room stays still, so the encoder can reuse details from nearby frames. Across the five tests, **5,000 JPEGs totalling 949 MB became 10 videos totalling 10.2 MB**. That saves about 99% of the space for camera footage while keeping all 500 frames per video at 1536 × 864.

## Starting the viewer on my Mac

I run `.venv/bin/python main.py` from the project folder and choose **1** to connect to the Raspberry Pi or **2** to view previous recordings. I can skip the menu with `--live` or `--offline`.

Option 2 refreshes **Saved throws** from the current recordings in `throws/`. Archived recordings are excluded. This works with the Pi switched off. I can also double-click `throws/index.html` to reopen the last list. I select a date and switch between **3D replay**, **Camera 0** and **Camera 1**. When there are no measured positions I can still watch the original footage.

I keep replays generated from older CSV files in `throws/offline/`.

## Building the GitHub Pages demo

I run `.venv/bin/python build_demo.py` on the Mac with FFmpeg and its libx264 encoder available. I can add `--ffmpeg /path/to/ffmpeg` to select the executable. The exporter uses only the five recording IDs in [build_demo.py](build_demo.py). It keeps the original JPEGs and writes two MP4s per throw at the recorded frame rate.

I preview `throws/pages/index.html` locally. For GitHub Pages the deployable files are the contents of `throws/saved-throws-pages.zip`, with `index.html` at the site root. The videos and interactive replays show the inside of the room, so I review them before publishing. The exports stay in the ignored `throws/` directory.

## Project timeline

| Stage | Goal | Achievement or next step |
| --- | --- | --- |
| 1. Camera preview | Check that both cameras can see the whole throw | I streamed both views from the Pi to my Mac and added shared exposure and gain controls. |
| 2. Synchronisation | Capture the ball at the same instant | I enabled software sync and paired frames by sensor timestamp with an adjustable tolerance. |
| 3. Calibration | Convert image coordinates into metres | I used checkerboard pairs to calibrate the cameras, aligned the views and measured a stationary ball’s 3D position. |
| 4. Throw tracking | Reconstruct a complete throw offline | I added five-second recordings, saved timestamped positions to CSV and plotted the path in 3D. |
| 5. Room scan and replay | Show where the ball moved in the room | I added a coloured room scan and playback at the recorded times. |
| 6. Motion analysis · Planned | Measure how the ball’s motion changes | I’ll estimate velocity and acceleration from the recorded positions. |
| 7. Prediction · Planned | Predict the ball’s position 50 and 100 ms ahead | I’ll compare a gravity model with learned corrections on throws held back for testing. |
| 8. Live tracking · Planned | Follow the ball during a throw | I’ll adapt the offline tracker to process incoming stereo pairs in real time. |

## How I split the work

I use a Raspberry Pi 5 to capture the images and my Mac to run the computer vision and host the local viewer. This lets me repeat calibration and analyse saved throws with the Pi switched off.

```text
Raspberry Pi 5                         Mac
Camera 0 ─┐                                      ┌─ Camera 0 view
          ├─ cameras.py ── SSH ──▶ main.py ── HTTP ┤
Camera 1 ─┘                                      └─ Camera 1 view
                                                     index.html
```

| Component | What I use it for |
| --- | --- |
| [cameras.py](cameras.py) | Configure both cameras, stream previews and buffer full-resolution throws |
| [main.py](main.py) and [index.html](index.html) | Control the cameras, pair frames and display timing statistics |
| [calibration.py](calibration.py) | Calculate lens geometry and align the two views |
| [ball.py](ball.py) | Find the ball’s centre in both images and triangulate its position |
| [room.py](room.py) and [detail.py](detail.py) | Reconstruct the visible room and compare the point cloud with both camera views |
| [throw.py](throw.py) and [detail.html](detail.html) | Save the track and replay it in 3D at the recorded times |

## How I capture a stereo pair

I check that both cameras can see the entire flight path before recording. If the ball leaves either view, I lose the second angle I need to measure depth.

[main.py](main.py) sends [cameras.py](cameras.py) to the Pi over SSH. The Pi runs the script for the duration of the viewing session.

### The Pi streams both views

I mounted two Camera Module 3 Standard cameras upside down, roughly 40 cm apart. Picamera2 rotates both views 180° and requests **1536 × 864 at 100 fps** per camera. This leaves room for the client to shorten frames while adjusting its timing, as described in [Raspberry Pi’s software sync guide](https://www.raspberrypi.com/documentation/accessories/camera-software.html#software-camera-synchronisation). Both modes default to 100 fps. At 120 fps there is less room for sync corrections.

Camera 1 starts first as the client. Camera 0 then starts as the timing server. The Pi waits up to 12 seconds for both cameras to report `SyncReady` before streaming. This confirms startup readiness.

The frame rate menu changes both cameras together from 50 to 120 fps in steps of 10. The optional `--fps` argument sets the starting value.

Both cameras share one Pi, so their IPv4 sync messages can stay on its loopback interface (`lo`) even when SSH uses IPv6. [setup-sync.sh](setup-sync.sh) installs a small systemd service on the Pi that restores the route for `239.255.255.250/32` at each boot. The route applies to all Pi traffic sent to that address.

To reduce the amount of data sent over SSH, the Pi compresses a **768 × 432** preview from each camera as a JPEG. Each image travels with its camera number, sensor timestamp and camera settings. Checkerboard captures and stationary measurements use uncompressed full-resolution images. Throws use full-resolution JPEGs.

### Why I use a floodlight and 100 fps

The floodlight puts more light on the orange ball so both cameras can use shorter exposures. This reduces motion blur and helps the detector pick out the ball’s edge.

I changed the default from 110 to **100 fps** for synchronised capture. A floodlight on a 50 Hz supply can pulse twice per mains cycle, giving 100 light pulses per second. At 100 fps, each frame starts about 10 ms after the previous one, matching that pulse interval. This can reduce the strobe effect. The cameras synchronise with each other independently of the light, so some flicker or horizontal banding may remain.

### The browser displays the latest images

[main.py](main.py) keeps the latest image from each camera and serves [index.html](index.html) on the Mac. The page displays both feeds side by side, along with the sensor and received frame rates, data throughput and estimated skipped frames. Matching frame rates alone don’t establish that the cameras captured the same moment.

I start with **Auto exposure** enabled by default so each camera adjusts to the light independently. I can uncheck it in the viewer or start with `--no-auto-exposure` to use shared manual exposure and gain. Focus stays fixed, and white balance is automatic by default.

### How I match frames by capture time

The Mac compares sensor timestamps from the Pi. Each preview frame can be used once. A pair is accepted when its absolute timestamp difference is within the live threshold of **25–200 µs** (default 75 µs). The red section marks 25–50 µs. At 8 m/s the ball travels 0.6 mm in 75 µs. The sensors also expose different rows at slightly different times. Even with closely matched timestamps, a moving ball can appear at different instants in the two views.

The website reports accepted pairs per second and the latest, median and maximum absolute timestamp difference for accepted pairs over the last second. The two live panels still update independently. The Mac keeps the latest matched preview pair separately.

Changing the rate clears queued pairs and starts fresh timing, throughput and skipped-frame measurements. The skew limit stays the same. The lens calibration still applies while focus, crop and camera positions remain fixed.

Changing the threshold resets pairing statistics, leaving camera streams and skipped-frame counts running. The viewer counts rejected pairs when the difference exceeds the selected threshold but stays below half a frame period. For larger gaps the older frame counts as unmatched. Missing timestamps and expired frames also count as unmatched. The paired percentage excludes frames still waiting for a partner and frames that never reached the Mac. Independent preview disables pairing.

## How I calibrate the cameras

I measure the printed squares and enter their actual width before starting a session. An incorrect square size changes the scale of every 3D measurement.

### Checkerboard capture

New sessions default to **8 × 8 squares**, each **25 mm** wide. Existing sessions retain their recorded square size. The intersections inside the board form a **7 × 7 grid of 49 corners**. The Calibration panel accepts different board dimensions for future sessions.

[calibration.py](calibration.py) uses OpenCV on the Mac to highlight corners on matched previews. These images help with positioning. **Capture pair** requests fresh 1536 × 864 images from both cameras. The Mac checks the sensor timestamps against the current pairing threshold and retries timing misses up to twice. The transfer can briefly slow the preview.

Both full-resolution images must show the complete inner grid. The square pattern has no unique top-left corner, so the Mac orders corners by their position in the image. It rejects ambiguous orientations and near-duplicate poses. The progress indicator has a target of 20 varied poses. It measures the number of saved pairs, not calibration accuracy.

Each new session creates a separate folder under `calibration_data/` on the Mac. The folder contains the board measurements and one directory per accepted pose. Each directory holds two unmarked, lossless PNGs, the image coordinates of the corners, camera settings, sensor timestamps and signed skew (camera 1 minus camera 0). Git ignores these local files.

### Stereo calibration

**Calculate calibration** and the offline version of [calibration.py](calibration.py) use the same OpenCV calculation. The saved corners and board measurements are enough to repeat it with the Pi switched off. Every pair in the selected session counts, including any beyond the target of 20.

OpenCV fits both lenses and the relative camera positions together. The model assumes square pixels and estimates one radial distortion coefficient per lens. The measured square width sets the scale in metres. The approximate 40 cm spacing serves only as a comparison.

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

## How I record and replay a throw

**Record throw** in the rectified view starts a three-second countdown. At **Throw now!** the Pi pauses the preview and buffers five seconds of 1536 × 864 JPEGs at quality 90 in memory. Two JPEG workers per camera compress frames while capture continues. I limit each queue to eight frames to keep memory use predictable. The Pi then sends both sequences in capture order to the Mac over SSH. Short exposures help keep the ball round enough to detect. At 8 m/s the ball moves 4 mm during a 500 µs exposure.

The Mac saves the images, frame metadata and a copy of the calibration in `throws/<throw_id>/`. Git ignores these folders. [throw.py](throw.py) pairs the original images by sensor timestamp using the selected threshold, finds the ball in each image and triangulates its centre. After each throw I compare each camera’s saved frame count with its target, then check how many pairs passed the timing limit and produced valid 3D positions. Rates cover the entire five-second recording, including time before release and after landing. The diagnostics also show median exposure and the median and maximum absolute timestamp difference of accepted pairs.

`track.csv` covers the whole recording, including any time the ball is held still. Each pair uses the midpoint of its sensor timestamps. The file includes elapsed seconds, XYZ in metres relative to camera 0, signed skew in microseconds and a quality flag. Missing frames, timing failures and unreliable detections leave gaps.

When I have a matching full scan and valid ball readings, **Record throw** opens the full-resolution room automatically. **Open replay** opens the same view in its own tab. I can also open `replay.html` offline. I use **Play**, pause or drag the slider to inspect a measured position. Playback follows the recorded timestamps and hides the orange marker during gaps. **Fill gaps** draws straight light blue estimates between measured positions up to 120 ms apart when the implied speed is at most 8 m/s. I can turn it off to see the original breaks. These estimates never enter the CSV. I can switch **Trajectory** and **Measured dots** on independently. Each gold dot marks one valid 3D reading. Zooming in helps separate overlapping readings.

I draw the path over the room so it stays visible through walls and furniture as I rotate the view. The marker shows the centre of the ball. Its screen size is fixed. The room does not change the ball coordinates or establish that a collision occurred.

I use the same replay viewer for older compact scans. If the recording has too little background detail to reconstruct the room, I can still replay the measured trajectory on its own.

## How I reconstruct the room

I scan the empty scene before recording so I can see how the path relates to the floor, walls and furniture.

**Scan room** in the rectified view gives a three-second countdown, then captures five synchronised, uncompressed 1536 × 864 pairs. The room should be still and clear of people and the ball. [room.py](room.py) compares each pair in both directions. At least three pairs must agree within one pixel of the median horizontal offset. I average the depths of the agreeing pairs, excluding missing and inconsistent matches. Each scan uses only its own five pairs.

I use the calibrated lens spacing and focal length to search down to a target depth of 75 cm. [detail.py](detail.py) checks both original and contrast-enhanced images and retries empty regions at half resolution. I discard conflicting matches and isolated clusters. The ball tracker still uses the original full-resolution calibration.

Before matching the room, I check whether distinctive features consistently land on different rows in the two rectified views. If at least 40 mutual matches spread across the image agree on a small vertical shift, I can compensate by sampling camera 1 on the shifted rows. This leaves horizontal disparities and the saved calibration unchanged. A correction warning means I need to check the rig and calibration before relying on ball positions.

### Inspecting the scan

I open **Inspect detail** or the saved `detail.html`. I drag to rotate the room, Shift-drag to pan and scroll to zoom.

Under **Inspect**, I select either camera and move the slider between the projected cloud and its rectified photo. I can drag a box on the camera 0 thumbnail to isolate furniture and select two stereo points to measure their separation. I compare both photos because a point at the wrong depth can still look correct from the first camera. Checking real dimensions with a tape measure remains essential.

I keep estimates separate from stereo points. I fit walls and floors, preserve shallow door relief and check visible fill against camera 1. On sloping surfaces I use the fitted plane to avoid spreading a nearby depth horizontally across the floor. I bridge small gaps on the fitted surface within 75 mm of support. On the floor I also fill strips up to 50 cm wide where floor samples support both sides. I follow the fitted slope and use the camera photo for colour unless a foreground object blocks the floor. I use a 5 mm sampling grid on side walls to retain door detail at steep angles and 8 mm on other planes. I reduce the effect of projecting trim with distance from its measurements.

Where a broad rectangular face has a measured side, I use the side to estimate its depth and the front edges to infer a top, underside, sides and back. The colour comes from the visible rim. **Include inferred furniture faces** hides or shows that assumption. **Show estimated surfaces** switches all fill off or on. Neither type of estimate can be selected for measurement. A single viewpoint can miss thin objects, reflective surfaces and anything outside the overlap.

### Keeping the same geometry for playback

I save the five original BGR pairs in `pairs.npy` and the full point cloud and both reference photos in `detail.npz`. The arrays for direct matches and estimates are separate. The last `inferred_count` estimates describe hidden furniture faces. The compact `room.npz` keeps one point per occupied 4 × 4 full-resolution tile, preferring stereo. I sample hidden faces separately in 16 mm cubes because they share image pixels with the front. I report stereo and estimated tile coverage separately. Grid spacing controls display density. It cannot establish accuracy.

The latest successful scan for the same calibration is reused after restart. Scans live in `calibration_data/<session>/scans/` with the interactive room viewer, calibration and point cloud. Each throw gets a copy of its scan. Moving the rig or rearranging the room calls for a new scan. Changing the cameras’ relative positions or focus also requires recalibration.

Without a saved scan, the Mac uses up to seven pairs from the recording to estimate the background. The reconstruction uses the front scan to estimate the floor and walls where enough points agree on a plane. It filters detached clusters and allows connected recesses up to 30 cm behind the fitted back wall. The original scan stays unchanged.

I fit the floor away from the back wall when there is enough support, assuming the two meet near a right angle. If a stereo match falls below that floor, I can use its viewing direction and colour to estimate a floor point within 45 cm of observed support. These estimates appear under **Estimated fill**.

### Comparing repeated scans

I use [combine_scans.py](combine_scans.py) to compare five compact scans from a fixed rig and an unchanged scene. I match points by their original 2 × 2 image tiles. Other scans fill missing tiles. I give more weight to readings closer to the median depth and reject outliers. If the readings disagree, nearby depths help select a consistent surface. I leave a gap when none fits. I fit walls and floors only after combining the points for each comparison. I save the results after one, two, three and five scans in a separate experiment folder. The live viewer keeps using individual scans.

The earlier scans and the fallback from a recording use a separate surface fit for the replay. New scans carry both layers into playback so the room keeps the geometry I inspected.

I keep scans, recordings and replays out of Git because they can reveal the inside of the room.
