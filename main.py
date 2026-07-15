"""SoloLens: real-time person segmentation sent to a virtual camera.

The pipeline deliberately has two I/O threads:

* ``CameraStream`` continuously captures and retains only the newest frame.
* ``VirtualBroadcaster`` sends the newest processed frame at a stable cadence.

MediaPipe inference remains on the main thread. This avoids building a queue of
stale frames (which would increase apparent latency) and makes Ctrl+C cleanup
predictable on Windows, macOS, and Linux.
"""

from __future__ import annotations

import argparse
import logging
import platform
import re
import signal
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import pyvirtualcam

LOGGER = logging.getLogger("sololens")
HEX_COLOR = re.compile(r"^#?([0-9a-fA-F]{6})$")


class CameraError(RuntimeError):
    """Raised when no usable physical camera can be opened."""


class CameraStream:
    """Read a physical camera on a worker thread and expose its latest frame.

    A one-element/latest-frame design is intentional. If inference takes longer
    than one camera period, processing an old FIFO queue would make lip movement
    increasingly delayed. Here, old raw frames are discarded in favor of low
    latency.
    """

    def __init__(
        self,
        camera_index: Optional[int],
        width: Optional[int],
        height: Optional[int],
        fps: float,
        max_camera_index: int = 5,
    ) -> None:
        self.requested_index = camera_index
        self.requested_width = width
        self.requested_height = height
        self.requested_fps = fps
        self.max_camera_index = max_camera_index

        self.index: Optional[int] = None
        self.width = 0
        self.height = 0
        self.fps = fps

        self._capture: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._sequence = -1
        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None

    @staticmethod
    def _preferred_backend() -> int:
        """Select a low-friction OpenCV backend for the current desktop OS."""
        system = platform.system()
        if system == "Windows":
            return cv2.CAP_DSHOW
        if system == "Darwin":
            return cv2.CAP_AVFOUNDATION
        # CAP_V4L2 avoids GStreamer startup delays and is standard for USB cams.
        if system == "Linux":
            return cv2.CAP_V4L2
        return cv2.CAP_ANY

    def _configure_capture(self, capture: cv2.VideoCapture) -> None:
        # A one-frame driver buffer helps prevent latency on backends that honor
        # CAP_PROP_BUFFERSIZE. Unsupported properties simply return False.
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Select compressed USB transport before asking for a high-resolution
        # mode; several UVC drivers otherwise negotiate a low-bandwidth YUYV
        # mode and refuse 1080p30.
        if self.requested_width is not None or self.requested_height is not None:
            capture.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*"MJPG"),
            )

        if self.requested_width is not None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_width)
        if self.requested_height is not None:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_height)
        capture.set(cv2.CAP_PROP_FPS, self.requested_fps)

    def _open_first_working_camera(self) -> tuple[cv2.VideoCapture, int, np.ndarray]:
        indices = (
            [self.requested_index]
            if self.requested_index is not None
            else list(range(self.max_camera_index + 1))
        )
        backend = self._preferred_backend()

        for index in indices:
            LOGGER.info("Probing physical camera index %d", index)
            capture = cv2.VideoCapture(index, backend)
            if not capture.isOpened():
                capture.release()
                continue

            self._configure_capture(capture)

            # USB webcams can need a short warm-up before returning a valid
            # image. Do this during probing so a dead index is not accepted.
            deadline = time.monotonic() + 2.0
            first_frame: Optional[np.ndarray] = None
            while time.monotonic() < deadline:
                ok, candidate = capture.read()
                if ok and candidate is not None and candidate.size:
                    first_frame = candidate
                    break
                time.sleep(0.03)

            if first_frame is not None:
                return capture, index, first_frame
            capture.release()

        selection = (
            f"camera index {self.requested_index}"
            if self.requested_index is not None
            else f"indices 0 through {self.max_camera_index}"
        )
        raise CameraError(
            f"No usable physical camera found while probing {selection}. "
            "Connect a webcam, close other camera applications, or select "
            "an index with --camera-index."
        )

    def start(self) -> "CameraStream":
        capture, index, first_frame = self._open_first_working_camera()
        self._capture = capture
        self.index = index
        self.height, self.width = first_frame.shape[:2]

        negotiated_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if negotiated_fps > 0:
            self.fps = negotiated_fps

        with self._condition:
            self._frame = first_frame
            self._sequence = 0

        self._thread = threading.Thread(
            target=self._capture_loop,
            name="camera-capture",
            daemon=True,
        )
        self._thread.start()
        LOGGER.info(
            "Physical camera %d opened at %dx%d (driver reports %.2f FPS)",
            index,
            self.width,
            self.height,
            self.fps,
        )
        return self

    def _capture_loop(self) -> None:
        assert self._capture is not None
        consecutive_failures = 0
        try:
            while not self._stop_event.is_set():
                ok, frame = self._capture.read()
                if not ok or frame is None or not frame.size:
                    consecutive_failures += 1
                    if consecutive_failures >= 30:
                        raise CameraError("The physical camera stopped returning frames.")
                    time.sleep(0.005)
                    continue

                consecutive_failures = 0
                with self._condition:
                    # Assignment is atomic under the lock. The processing thread
                    # receives a reference that OpenCV will not mutate later.
                    self._frame = frame
                    self._sequence += 1
                    self._condition.notify_all()
        except BaseException as exc:  # Preserve worker exceptions for main.
            self._error = exc
            self._stop_event.set()
            with self._condition:
                self._condition.notify_all()

    def read(self, after_sequence: int, timeout: float = 1.0) -> tuple[np.ndarray, int]:
        """Wait for and return a frame newer than ``after_sequence``."""
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._sequence <= after_sequence and not self._stop_event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting for a camera frame.")
                self._condition.wait(remaining)

            if self._error is not None:
                raise CameraError(str(self._error)) from self._error
            if self._frame is None:
                raise CameraError("Camera stream stopped without producing a frame.")
            return self._frame, self._sequence

    def stop(self) -> None:
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()

        if self._thread is not None:
            self._thread.join(timeout=2.0)

        # Normally read() has returned by now. release() also helps unblock a
        # misbehaving OS driver before the final short join.
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)


class BackgroundRemover:
    """Run MediaPipe Selfie Segmentation and create a feathered alpha matte."""

    def __init__(
        self,
        model_selection: int = 1,
        inference_width: int = 512,
        threshold: float = 0.5,
        softness: float = 0.15,
        feather_radius: float = 2.0,
        temporal_smoothing: float = 0.35,
    ) -> None:
        # This direct import is more robust than relying on the convenience
        # ``mediapipe.solutions`` attribute across MediaPipe 0.10.x releases.
        try:
            from mediapipe.python.solutions import selfie_segmentation
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe Selfie Segmentation is unavailable. Install the "
                "versions in requirements.txt in a supported Python environment."
            ) from exc

        self._segmenter = selfie_segmentation.SelfieSegmentation(
            model_selection=model_selection
        )
        self.inference_width = inference_width
        self.threshold = threshold
        self.softness = softness
        self.feather_radius = feather_radius
        self.temporal_smoothing = temporal_smoothing
        self._previous_mask: Optional[np.ndarray] = None

    def alpha_matte(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Return a float32 HxW alpha matte in the inclusive range [0, 1]."""
        output_height, output_width = bgr_frame.shape[:2]

        # Reducing the host-side input size saves color conversion and graph
        # preprocessing work. Aspect ratio is retained to avoid distorted masks.
        if self.inference_width and output_width > self.inference_width:
            scale = self.inference_width / output_width
            inference_size = (
                self.inference_width,
                max(1, int(round(output_height * scale))),
            )
            inference_frame = cv2.resize(
                bgr_frame,
                inference_size,
                interpolation=cv2.INTER_AREA,
            )
        else:
            scale = 1.0
            inference_frame = bgr_frame

        rgb_frame = cv2.cvtColor(inference_frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        result = self._segmenter.process(rgb_frame)
        if result.segmentation_mask is None:
            raise RuntimeError("MediaPipe returned no segmentation mask.")

        mask = np.asarray(result.segmentation_mask, dtype=np.float32)

        # Gaussian filtering removes isolated mask noise. Linear upsampling then
        # provides additional anti-aliasing at the full output resolution.
        scaled_feather = self.feather_radius * scale
        if scaled_feather > 0:
            mask = cv2.GaussianBlur(
                mask,
                ksize=(0, 0),
                sigmaX=max(0.25, scaled_feather),
                sigmaY=max(0.25, scaled_feather),
            )

        if self._previous_mask is not None and self._previous_mask.shape == mask.shape:
            # A modest exponential moving average reduces sparkling edges while
            # avoiding the long motion trails caused by aggressive smoothing.
            mask = (
                self.temporal_smoothing * self._previous_mask
                + (1.0 - self.temporal_smoothing) * mask
            )
        self._previous_mask = mask.copy()

        # Convert confidence to a soft matte. smoothstep has zero slope at both
        # ends, producing a natural transition instead of a hard binary cutout.
        lower = self.threshold - self.softness
        upper = self.threshold + self.softness
        if upper <= lower:
            alpha = (mask >= self.threshold).astype(np.float32)
        else:
            alpha = np.clip((mask - lower) / (upper - lower), 0.0, 1.0)
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)

        if alpha.shape != (output_height, output_width):
            alpha = cv2.resize(
                alpha,
                (output_width, output_height),
                interpolation=cv2.INTER_LINEAR,
            )
        return np.ascontiguousarray(alpha, dtype=np.float32)

    @staticmethod
    def composite_bgr(
        bgr_frame: np.ndarray,
        alpha: np.ndarray,
        background_bgr: tuple[int, int, int],
    ) -> np.ndarray:
        """Blend a BGR foreground over a solid BGR background."""
        alpha_3 = alpha[:, :, np.newaxis]
        background = np.asarray(background_bgr, dtype=np.float32)
        output = (
            bgr_frame.astype(np.float32) * alpha_3
            + background * (1.0 - alpha_3)
        )
        return np.ascontiguousarray(np.clip(output, 0, 255).astype(np.uint8))

    @staticmethod
    def make_rgba(bgr_frame: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Attach the matte as a true alpha channel for an RGBA-capable backend."""
        rgba = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGBA)
        rgba[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(rgba)

    def close(self) -> None:
        self._segmenter.close()


def fit_to_target(
    src: np.ndarray,
    target_w: int,
    target_h: int,
    mode: str,
    pad_bgr: tuple[int, int, int],
) -> np.ndarray:
    """Fit a processed frame into the broadcast aspect (crop or pad).

    ``mode='crop'`` scales the source to cover the target and crops the
    overflow (no resampling of the kept region, ideal for webcam framing).
    ``mode='pad'`` scales the source to fit and fills the remainder with
    ``pad_bgr``. Used when the virtual camera destination expects a different
    aspect than the physical capture (e.g. a 4:3 conferencing app receiving a
    16:9 webcam), so the image is never stretched.
    """
    sh, sw = src.shape[:2]
    channels = src.shape[2] if src.ndim == 3 else 1
    src_ar = sw / sh
    tgt_ar = target_w / target_h
    if abs(src_ar - tgt_ar) < 1e-3:
        if (sw, sh) == (target_w, target_h):
            return src
        return np.ascontiguousarray(
            cv2.resize(src, (target_w, target_h), interpolation=cv2.INTER_AREA)
        )

    if mode == "crop":
        if tgt_ar > src_ar:
            nw, nh = target_w, int(round(target_w / src_ar))
        else:
            nh, nw = target_h, int(round(target_h * src_ar))
        resized = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)
        y0 = (nh - target_h) // 2
        x0 = (nw - target_w) // 2
        return np.ascontiguousarray(resized[y0 : y0 + target_h, x0 : x0 + target_w])

    if tgt_ar > src_ar:
        nh, nw = target_h, int(round(target_h * src_ar))
    else:
        nw, nh = target_w, int(round(target_w / src_ar))
    resized = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)
    if channels == 4:
        canvas = np.zeros((target_h, target_w, 4), dtype=np.uint8)
    else:
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        canvas[:] = pad_bgr
    y0 = (target_h - nh) // 2
    x0 = (target_w - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return np.ascontiguousarray(canvas)


class VirtualBroadcaster:
    """Publish the latest processed frame on a paced worker thread.

    If RGBA is requested, initialization first tries pyvirtualcam's RGBA format.
    It transparently retries BGR when the selected driver does not support alpha.
    """

    def __init__(
        self,
        width: int,
        height: int,
        fps: float,
        backend: Optional[str],
        device: Optional[str],
        request_alpha: bool,
        fallback_bgr: tuple[int, int, int],
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.backend = backend
        self.requested_device = device
        self.request_alpha = request_alpha
        self.fallback_bgr = fallback_bgr

        self.device = ""
        self.active_backend = ""
        self.supports_alpha = False
        self.alpha_error: Optional[str] = None

        self._frame: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None

    def start(self) -> "VirtualBroadcaster":
        self._thread = threading.Thread(
            target=self._broadcast_loop,
            name="virtual-camera-broadcast",
            daemon=True,
        )
        self._thread.start()
        if not self._ready_event.wait(timeout=10.0):
            self.stop()
            raise RuntimeError("Timed out while opening the virtual camera.")
        if self._error is not None:
            raise RuntimeError(f"Could not open a virtual camera: {self._error}") from self._error
        return self

    def _new_camera(self, pixel_format: pyvirtualcam.PixelFormat) -> pyvirtualcam.Camera:
        kwargs: dict[str, object] = {
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "fmt": pixel_format,
        }
        if self.backend:
            kwargs["backend"] = self.backend
        if self.requested_device:
            kwargs["device"] = self.requested_device
        return pyvirtualcam.Camera(**kwargs)

    def _broadcast_loop(self) -> None:
        camera: Optional[pyvirtualcam.Camera] = None
        try:
            if self.request_alpha:
                try:
                    camera = self._new_camera(pyvirtualcam.PixelFormat.RGBA)
                    self.supports_alpha = True
                except BaseException as exc:
                    self.alpha_error = str(exc)

            if camera is None:
                camera = self._new_camera(pyvirtualcam.PixelFormat.BGR)
                self.supports_alpha = False

            self.device = camera.device
            self.active_backend = camera.backend
            channels = 4 if self.supports_alpha else 3
            initial = np.zeros((self.height, self.width, channels), dtype=np.uint8)
            if self.supports_alpha:
                initial[:, :, 3] = 0
            else:
                initial[:, :] = self.fallback_bgr
            with self._frame_lock:
                self._frame = initial
            self._ready_event.set()

            while not self._stop_event.is_set():
                with self._frame_lock:
                    frame = self._frame
                assert frame is not None
                camera.send(frame)
                camera.sleep_until_next_frame()
        except BaseException as exc:
            self._error = exc
            self._stop_event.set()
            self._ready_event.set()
        finally:
            if camera is not None:
                camera.close()

    def submit(self, frame: np.ndarray) -> None:
        if self._error is not None:
            raise RuntimeError(f"Virtual camera stopped: {self._error}") from self._error
        expected_channels = 4 if self.supports_alpha else 3
        expected_shape = (self.height, self.width, expected_channels)
        if frame.dtype != np.uint8 or frame.shape != expected_shape:
            raise ValueError(
                f"Virtual camera needs uint8 frame shape {expected_shape}; "
                f"received {frame.dtype} {frame.shape}."
            )
        # The caller replaces frames rather than modifying them after submit(),
        # so retaining this reference avoids a full-resolution copy per frame.
        with self._frame_lock:
            self._frame = frame

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)


@dataclass(frozen=True)
class BackgroundSpec:
    transparent: bool
    bgr: tuple[int, int, int]


def parse_hex_bgr(value: str) -> tuple[int, int, int]:
    """Parse #RRGGBB and return OpenCV's BGR channel order."""
    match = HEX_COLOR.fullmatch(value.strip())
    if not match:
        raise argparse.ArgumentTypeError(
            f"{value!r} is not a hex color; expected #RRGGBB."
        )
    rgb = match.group(1)
    return int(rgb[4:6], 16), int(rgb[2:4], 16), int(rgb[0:2], 16)


def parse_background(value: str) -> BackgroundSpec:
    if value.strip().lower() == "transparent":
        return BackgroundSpec(transparent=True, bgr=(0, 0, 0))
    return BackgroundSpec(transparent=False, bgr=parse_hex_bgr(value))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Remove a webcam background and publish a virtual camera."
    )
    camera = parser.add_argument_group("physical camera")
    camera.add_argument("--camera-index", type=int, help="camera index; auto-detect by default")
    camera.add_argument("--max-camera-index", type=int, default=5, help="highest index to probe")
    camera.add_argument("--width", type=int, default=1920, help="requested capture width (default: 1920)")
    camera.add_argument("--height", type=int, default=1080, help="requested capture height (default: 1080)")
    camera.add_argument("--fps", type=float, default=30.0, help="capture/output FPS (default: 30)")
    camera.add_argument("--mirror", action="store_true", help="mirror the transmitted image")

    segmentation = parser.add_argument_group("segmentation and compositing")
    segmentation.add_argument("--model", type=int, choices=(0, 1), default=1)
    segmentation.add_argument("--inference-width", type=int, default=512)
    segmentation.add_argument("--threshold", type=float, default=0.5)
    segmentation.add_argument("--softness", type=float, default=0.15)
    segmentation.add_argument("--feather", type=float, default=2.0, help="mask feather radius")
    segmentation.add_argument(
        "--temporal-smoothing",
        type=float,
        default=0.35,
        help="previous-mask weight from 0 through 0.95",
    )
    segmentation.add_argument(
        "--background",
        type=parse_background,
        default=parse_background("#000000"),
        metavar="#RRGGBB|transparent",
    )
    segmentation.add_argument(
        "--alpha-fallback",
        type=parse_hex_bgr,
        default=parse_hex_bgr("#000000"),
        metavar="#RRGGBB",
        help="solid color used when the virtual driver cannot carry alpha",
    )

    virtual = parser.add_argument_group("virtual camera")
    virtual.add_argument("--virtual-backend", help="e.g. obs, unitycapture, v4l2loopback")
    virtual.add_argument("--virtual-device", help="exact virtual device name/path")
    virtual.add_argument("--preview", action="store_true", help="show a local preview window")
    framing = parser.add_argument_group("output framing")
    framing.add_argument(
        "--aspect",
        choices=("source", "4:3", "16:9"),
        default="source",
        help="broadcast frame aspect; 'source' uses the camera native size (default)",
    )
    framing.add_argument(
        "--fit",
        choices=("crop", "pad"),
        default="crop",
        help="fit a non-matching source into the output aspect: crop (default) or pad",
    )
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    for name in ("width", "height"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name} must be positive")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if args.max_camera_index < 0:
        parser.error("--max-camera-index cannot be negative")
    if args.inference_width <= 0:
        parser.error("--inference-width must be positive")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if not 0.0 <= args.softness <= 0.5:
        parser.error("--softness must be between 0 and 0.5")
    if args.feather < 0:
        parser.error("--feather cannot be negative")
    if not 0.0 <= args.temporal_smoothing <= 0.95:
        parser.error("--temporal-smoothing must be between 0 and 0.95")


def run(args: argparse.Namespace) -> int:
    shutdown = threading.Event()

    def request_shutdown(signum: int, _frame: object) -> None:
        LOGGER.info("Received signal %d; shutting down", signum)
        shutdown.set()

    signal.signal(signal.SIGINT, request_shutdown)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_shutdown)

    stream: Optional[CameraStream] = None
    remover: Optional[BackgroundRemover] = None
    broadcaster: Optional[VirtualBroadcaster] = None

    try:
        stream = CameraStream(
            camera_index=args.camera_index,
            width=args.width,
            height=args.height,
            fps=args.fps,
            max_camera_index=args.max_camera_index,
        ).start()

        if args.aspect == "source":
            out_w, out_h = stream.width, stream.height
        else:
            # Snap to a standard resolution the conferencing app actually
            # enumerates. v4l2loopback accepts any size, but WebRTC clients
            # (e.g. the Linux Teams client) only render standard capture sizes
            # correctly; an off-table size such as 1440x1080 is stretched to
            # fit the app's expected aspect. We pick the largest standard
            # height <= the camera height for the requested aspect.
            std_4_3 = [(960, 720), (800, 600), (640, 480)]
            std_16_9 = [(1920, 1080), (1280, 720), (640, 360)]
            candidates = std_4_3 if args.aspect == "4:3" else std_16_9
            out_h, out_w = max(
                (h, w) for (w, h) in candidates if h <= stream.height
            )

        remover = BackgroundRemover(
            model_selection=args.model,
            inference_width=args.inference_width,
            threshold=args.threshold,
            softness=args.softness,
            feather_radius=args.feather,
            temporal_smoothing=args.temporal_smoothing,
        )

        broadcaster = VirtualBroadcaster(
            width=out_w,
            height=out_h,
            fps=args.fps,
            backend=args.virtual_backend,
            device=args.virtual_device,
            request_alpha=args.background.transparent,
            fallback_bgr=args.alpha_fallback,
        ).start()
        LOGGER.info(
            "Broadcasting %dx%d at %.2f FPS to %s (%s backend, %s)",
            out_w,
            out_h,
            args.fps,
            broadcaster.device,
            broadcaster.active_backend,
            "RGBA" if broadcaster.supports_alpha else "BGR",
        )

        if args.background.transparent and not broadcaster.supports_alpha:
            LOGGER.warning(
                "The virtual camera rejected RGBA (%s). Using solid alpha "
                "fallback color instead.",
                broadcaster.alpha_error or "format unsupported",
            )

        sequence = -1
        measured_frames = 0
        measurement_start = time.perf_counter()

        while not shutdown.is_set():
            try:
                frame, sequence = stream.read(sequence, timeout=1.0)
            except TimeoutError:
                LOGGER.warning("Waiting for the physical camera...")
                continue

            if args.mirror:
                frame = cv2.flip(frame, 1)

            alpha = remover.alpha_matte(frame)
            background_bgr = (
                args.alpha_fallback
                if args.background.transparent
                else args.background.bgr
            )
            if args.background.transparent and broadcaster.supports_alpha:
                output = remover.make_rgba(frame, alpha)
                # OpenCV previews have no alpha-aware window. Show the same matte
                # over the configured fallback so the cutout remains visible.
                preview = (
                    remover.composite_bgr(frame, alpha, args.alpha_fallback)
                    if args.preview
                    else None
                )
            else:
                output = remover.composite_bgr(frame, alpha, background_bgr)
                preview = output

            if (out_w, out_h) != (stream.width, stream.height):
                # Pad color is transparent only when the backend carries alpha;
                # otherwise the solid fallback color keeps borders consistent.
                pad_bgr = (0, 0, 0) if broadcaster.supports_alpha else background_bgr
                output = fit_to_target(output, out_w, out_h, args.fit, pad_bgr)
                if preview is not None:
                    preview = fit_to_target(
                        preview, out_w, out_h, args.fit, args.alpha_fallback
                    )

            broadcaster.submit(output)

            if args.preview and preview is not None:
                cv2.imshow("SoloLens (q/Esc to quit)", preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    shutdown.set()

            measured_frames += 1
            elapsed = time.perf_counter() - measurement_start
            if elapsed >= 5.0:
                LOGGER.info("Processing rate: inference=%.1f FPS", measured_frames / elapsed)
                measured_frames = 0
                measurement_start = time.perf_counter()

        return 0
    except (CameraError, RuntimeError, cv2.error) as exc:
        LOGGER.error("%s", exc)
        return 1
    finally:
        # Stop I/O threads before releasing the single-threaded MediaPipe graph.
        if broadcaster is not None:
            broadcaster.stop()
        if stream is not None:
            stream.stop()
        if remover is not None:
            remover.close()
        cv2.destroyAllWindows()
        LOGGER.info("SoloLens stopped cleanly")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
