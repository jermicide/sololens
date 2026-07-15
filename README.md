# SoloLens

SoloLens captures a physical webcam, removes the background with MediaPipe's
lightweight Selfie Segmentation model, and publishes the result as a system
virtual camera for applications such as Teams, Meet, Zoom, and OBS.

## Project structure

```text
sololens/
├── main.py           # Capture, segmentation, compositing, and broadcast service
├── requirements.txt  # Runtime Python dependencies
└── README.md          # Setup, operation, and tuning guide
```

## Prerequisites

- Python 3.10-3.12 is recommended. MediaPipe wheel availability, rather than
  SoloLens itself, is the limiting factor on newer Python releases.
- Install a virtual-camera driver before installing/running SoloLens.

### Windows

Install [OBS Studio](https://obsproject.com/download); its virtual camera is
supported directly by `pyvirtualcam`. OBS does not need to be running while
SoloLens owns its virtual camera. If the device is missing, repair it by running
OBS's `virtualcam-install.bat` as Administrator.

For experimental alpha output, install
[Unity Capture](https://github.com/schellingb/UnityCapture) and use
`--background transparent --virtual-backend unitycapture`. OBS Virtual Camera
does not accept RGBA frames.

### macOS

Install OBS 30 or newer. Start and stop **Virtual Camera** once in OBS, close
OBS, and approve its camera/system extension in System Settings if prompted.
The OBS virtual camera does not carry an alpha channel.

### Linux

Install and load `v4l2loopback` before starting SoloLens. On Ubuntu/Debian:

```bash
sudo apt install v4l2loopback-dkms
sudo modprobe v4l2loopback devices=1 exclusive_caps=1 card_label="SoloLens"
```

`exclusive_caps=1` improves Chromium compatibility. Re-load the module (or make
the configuration persistent) after a reboot.

## Python environment

Create an isolated environment and install the dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Do not install `opencv-python` or `opencv-python-headless` alongside these
requirements. MediaPipe uses `opencv-contrib-python`, which provides the same
`cv2` module and includes GUI support for the optional preview window.

## Running SoloLens

Start with the first working camera and a black background:

```bash
python main.py --background '#000000' --preview
```

Then select **OBS Virtual Camera** (or **SoloLens** on Linux) in Teams, Meet, or
Zoom. Press `q`/Escape in the preview, or Ctrl+C in the terminal, to stop.

Useful examples:

```bash
# Green screen, explicitly request 1080p30 from camera index 1
python main.py --camera-index 1 --width 1920 --height 1080 --fps 30 \
  --background '#00FF00'

# Lower-cost inference while preserving the captured/output resolution
python main.py --inference-width 384 --model 1 --background '#000000'

# True RGBA when the Windows Unity Capture backend is installed
python main.py --background transparent --virtual-backend unitycapture
```

### Output framing and conferencing apps

Some conferencing clients (notably the Linux Teams client, and several
browser capture paths) open a virtual camera assuming a **4:3** frame even
though the device advertises 16:9. The image is then stretched horizontally
and looks "squished." SoloLens can broadcast a different aspect than the
physical capture so the destination's expected shape is matched without
distorting the subject:

```bash
# Output 4:3 (e.g. 1440x1080 from a 1080p capture) for a 4:3-only app
python main.py --aspect 4:3

# Pad instead of crop (adds solid-color bars instead of cutting the frame)
python main.py --aspect 4:3 --fit pad
```

`--aspect source` (default) passes the camera native resolution straight
through; use it when the consumer correctly honors the 16:9 format.
`--fit crop` (default) scales to cover the target and trims the overflow,
which keeps the full vertical framing of a webcam shot; `--fit pad` scales to
fit and fills the remainder with the background color.

Run `python main.py --help` for all controls. Width and height default to 1920x1080
(the C920 and most modern webcams negotiate this as MJPG@30). Pass
`--width`/`--height` to request a different mode; a driver may negotiate the
closest mode and SoloLens always broadcasts the actual frame dimensions
returned by the camera. Remove the defaults in the parser (or pass the
original driver mode via a tiny wrapper) only if your camera lacks 1080p.

### Transparency limitation

Virtual webcam formats consumed by conferencing applications are normally
opaque RGB/YUV video. OBS Virtual Camera, macOS virtual cameras, and
`v4l2loopback` therefore cannot convey transparency. SoloLens automatically
falls back to `--alpha-fallback` (black by default) when RGBA is unavailable.
Unity Capture on Windows can accept RGBA, primarily for an OBS compositing
workflow, but browsers and conferencing apps may still discard the alpha
channel. A green background is the portable option for downstream chroma keying.

## Performance tuning

- Use `--model 1` (the default landscape model). It has fewer operations than
  model 0 and is designed for video-conference framing.
- Reduce `--inference-width` to 384 or 256. Output stays at the camera's native
  dimensions; only the segmentation input is reduced.
- Capture at 1280x720 instead of 1920x1080. Compositing and USB transfer both
  become substantially cheaper.
- Lower `--feather` and temporal smoothing if edge processing is expensive.
  Conversely, raise them slightly for softer, more stable edges at the cost of
  detail or motion ghosting.
- Close other applications that have the physical or virtual camera open. Some
  camera drivers only allow one owner.
- On Windows, SoloLens requests MJPEG from the webcam when a size is specified;
  this often lets USB 2.0 webcams sustain 1080p30.
- Watch the periodic `inference=... fps` log line. The broadcaster remains at
  the requested cadence and repeats the newest processed frame if inference is
  slower; the visible motion rate cannot exceed the inference rate.

Thirty processed frames per second depends on the CPU, camera mode, driver, and
lighting. The latest-frame capture design prevents latency from accumulating
when the machine cannot keep up.
