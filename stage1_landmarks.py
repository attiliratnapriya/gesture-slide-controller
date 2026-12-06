"""Stage 1: Real-time single-hand 21-landmark detection with OpenCV and MediaPipe.

Captures frames from the default webcam, mirrors each frame horizontally for a
natural self-view, detects a single hand (21 3D landmarks), draws the landmarks
and hand skeleton, and overlays real-time FPS in the top-left corner.

Note on MediaPipe version:
    MediaPipe 1.3.0 (Python 3.13) uses the `mediapipe.tasks.vision.HandLandmarker`
    API (`num_hands=1` is the Tasks equivalent of legacy `max_num_hands=1`).
    Requires the `hand_landmarker.task` model bundle, which is downloaded
    automatically next to this script if not already present.

Press 'q' or 'Esc' to quit.
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"


def ensure_model_file(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Ensure the MediaPipe HandLandmarker model file exists locally.

    Args:
        model_path: Filesystem path where `hand_landmarker.task` should reside.

    Returns:
        Resolved path to the existing (or freshly downloaded) `.task` model.
    """
    if not model_path.exists():
        print(f"Downloading HandLandmarker model to {model_path}...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
    return model_path


def _try_open_camera(
    index: int,
    backend: int,
    frame_width: int,
    frame_height: int,
    require_non_black: bool = True,
    require_fast: bool = True,
    warmup_reads: int = 12,
) -> tuple[cv2.VideoCapture | None, str]:
    """Try opening a camera with a specific backend and verify live frames."""
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None, "not_opened"

    # Keep the capture buffer minimal so frames stay real-time instead of lagging.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if frame_width > 0 and frame_height > 0:
        # On Windows DirectShow, requesting MJPG before resolution avoids 1-FPS
        # uncompressed YUY2/blank-frame issues at 720p on many laptop webcams.
        if backend == cv2.CAP_DSHOW:
            cap.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*"MJPG"),
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)

    # Discard initial warm-up frames and check brightness + capture latency.
    saw_any_frame = False
    for attempt in range(warmup_reads):
        t0 = time.perf_counter()
        ok, frame = cap.read()
        read_ms = (time.perf_counter() - t0) * 1000.0

        if ok and frame is not None and frame.size > 0:
            saw_any_frame = True
            # Reject stalled virtual/dummy devices (e.g. 1-FPS black feeds)
            # after allowing initial sensor startup on frames 0-1.
            if require_fast and attempt >= 2 and read_ms > 400.0:
                cap.release()
                return None, "too_slow"

            mean_brightness = float(frame.mean())
            if attempt >= 5 and (not require_non_black or mean_brightness >= 0.5):
                return cap, "ok"
        else:
            if require_fast and attempt >= 2 and not saw_any_frame:
                cap.release()
                return None, "no_frames"
            time.sleep(0.02)

    cap.release()
    return None, ("black_frames" if saw_any_frame else "no_frames")


VIRTUAL_CAMERA_KEYWORDS: tuple[str, ...] = (
    "virtual camera",
    "phone link",
    "droidcam",
    "iriun",
    "epoccam",
    "camo",
    "obs",
)


def _list_physical_cameras(backend: int) -> list[tuple[int, str]]:
    """Return `(cam_idx, cam_name)` pairs excluding virtual/mobile cameras."""
    if not hasattr(cv2, "videoio_registry"):
        return []
    devices = cv2.videoio_registry.enumerateDevices(backend)
    physical: list[tuple[int, str]] = []
    for dev in devices:
        name = getattr(dev, "cam_name", "") or ""
        lowered = name.lower()
        if any(keyword in lowered for keyword in VIRTUAL_CAMERA_KEYWORDS):
            continue
        physical.append((int(dev.cam_idx), name))
    return physical


def open_webcam(
    camera_index: int | None = None,
    frame_width: int = 1280,
    frame_height: int = 720,
) -> cv2.VideoCapture:
    """Open and configure the PC's physical webcam capture stream.

    When `camera_index` is `None`, uses OpenCV's device registry to pick the
    built-in/physical PC camera and skips virtual/mobile cameras (such as
    Windows Virtual Camera / Phone Link devices) so the OS never prompts for
    phone camera access.

    Args:
        camera_index: Explicit camera device index, or `None` to auto-select
            the first working physical PC camera.
        frame_width: Requested capture width in pixels (CAP_PROP_FRAME_WIDTH).
        frame_height: Requested capture height in pixels (CAP_PROP_FRAME_HEIGHT).

    Returns:
        An opened cv2.VideoCapture instance verified to produce live frames.

    Raises:
        RuntimeError: If the PC camera is blocked, shuttered, or produces no
            live frames.
    """
    backends = (
        [
            (cv2.CAP_DSHOW, "DirectShow"),
            (cv2.CAP_MSMF, "Media Foundation"),
            (cv2.CAP_ANY, "Default"),
        ]
        if sys.platform == "win32"
        else [(cv2.CAP_ANY, "Default")]
    )
    resolutions = ((frame_width, frame_height), (640, 480), (0, 0))
    discovered_names: list[str] = []

    for backend, backend_name in backends:
        if camera_index is not None:
            candidates = [(camera_index, f"index {camera_index}")]
        else:
            candidates = _list_physical_cameras(backend)
            if not candidates:
                candidates = [(0, "index 0")]

        for idx, cam_name in candidates:
            if cam_name and cam_name not in discovered_names:
                discovered_names.append(cam_name)
            for req_w, req_h in resolutions:
                cap, reason = _try_open_camera(
                    idx,
                    backend,
                    req_w,
                    req_h,
                    require_non_black=True,
                    require_fast=True,
                )
                if cap is not None:
                    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    print(
                        f"Opened PC webcam '{cam_name}' (index {idx}) via "
                        f"{backend_name} ({actual_w}x{actual_h})."
                    )
                    return cap
                if reason in ("not_opened", "too_slow", "black_frames"):
                    break

    cam_desc = ", ".join(discovered_names) if discovered_names else "index 0"
    raise RuntimeError(
        f"PC webcam ({cam_desc}) opened but returned no live image frames "
        "(black/stalled stream).\n"
        "Please check:\n"
        "  1. On HP laptops: press the Camera Privacy / Shutter key on your "
        "keyboard (e.g. F8/F10/camera-slash key) or slide open the physical "
        "shutter above the screen.\n"
        "  2. Close any app locking the camera (Windows Camera, Zoom, Teams, "
        "Chrome/Edge).\n"
        "  3. Test your webcam in the built-in Windows 'Camera' app first."
    )


def read_frame_with_retry(
    cap: cv2.VideoCapture,
    max_consecutive_failures: int = 15,
    retry_delay: float = 0.02,
) -> tuple[bool, object | None]:
    """Read a frame from the webcam, tolerating brief transient drop-outs."""
    for _ in range(max_consecutive_failures):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return True, frame
        time.sleep(retry_delay)
    return False, None


def create_hand_detector(
    model_path: Path = DEFAULT_MODEL_PATH,
    max_num_hands: int = 1,
    min_hand_detection_confidence: float = 0.7,
    min_hand_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> vision.HandLandmarker:
    """Initialize and return a configured MediaPipe HandLandmarker detector.

    Args:
        model_path: Path to the `hand_landmarker.task` model bundle.
        max_num_hands: Maximum number of hands to detect per frame (passed to
            `num_hands=1` in HandLandmarkerOptions for single-hand tracking).
        min_hand_detection_confidence: Minimum confidence [0.0, 1.0] required
            for the palm detector to consider a hand detection successful.
        min_hand_presence_confidence: Minimum confidence [0.0, 1.0] required
            for the hand presence score in landmark prediction before falling
            back to palm detection.
        min_tracking_confidence: Minimum confidence [0.0, 1.0] required to
            keep tracking a hand across video frames without re-detecting.

    Returns:
        Configured `vision.HandLandmarker` instance running in `VIDEO` mode.
    """
    resolved_model = ensure_model_file(model_path)

    options = vision.HandLandmarkerOptions(
        # BaseOptions loads the TFLite/LiteRT model bundle from disk.
        base_options=mp_tasks.BaseOptions(model_asset_path=str(resolved_model)),
        # RunningMode.VIDEO tracks hands across consecutive timestamped frames,
        # avoiding full palm re-detection on every frame for higher FPS.
        running_mode=vision.RunningMode.VIDEO,
        num_hands=max_num_hands,
        min_hand_detection_confidence=min_hand_detection_confidence,
        min_hand_presence_confidence=min_hand_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    return vision.HandLandmarker.create_from_options(options)


def detect_and_draw_landmarks(
    frame_bgr,
    detector: vision.HandLandmarker,
    timestamp_ms: int,
) -> tuple:
    """Run HandLandmarker video inference on a BGR frame and draw 21 landmarks.

    Args:
        frame_bgr: Input video frame in OpenCV's default BGR color order.
        detector: Initialized `vision.HandLandmarker` in `VIDEO` mode.
        timestamp_ms: Strictly increasing frame timestamp in milliseconds.

    Returns:
        Tuple of (annotated_frame_bgr, hand_landmarks_list) where
        `hand_landmarks_list` contains up to `max_num_hands` hands, each with
        21 `NormalizedLandmark` points.
    """
    # MediaPipe Image expects RGB pixel order; OpenCV frames are BGR.
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    result = detector.detect_for_video(mp_image, timestamp_ms)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            # draw_landmarks arguments:
            # - image: Target BGR frame annotated in-place.
            # - landmark_list: List of 21 normalized (x, y, z) landmarks.
            # - connections: Index pairs defining the 21-point hand skeleton.
            # - landmark_drawing_spec: Color/radius/thickness per landmark dot.
            # - connection_drawing_spec: Color/thickness per skeleton bone.
            vision.drawing_utils.draw_landmarks(
                image=frame_bgr,
                landmark_list=hand_landmarks,
                connections=vision.HandLandmarksConnections.HAND_CONNECTIONS,
                landmark_drawing_spec=vision.drawing_styles.get_default_hand_landmarks_style(),
                connection_drawing_spec=vision.drawing_styles.get_default_hand_connections_style(),
            )

    return frame_bgr, result.hand_landmarks


def update_fps(
    prev_time: float,
    curr_time: float,
    smoothed_fps: float,
    smoothing_alpha: float = 0.2,
) -> float:
    """Compute an exponentially smoothed frames-per-second value.

    Args:
        prev_time: High-resolution timestamp (seconds) of the previous frame.
        curr_time: High-resolution timestamp (seconds) of the current frame.
        smoothed_fps: Running FPS estimate from the previous frame.
        smoothing_alpha: Weight [0.0, 1.0] for the newest frame's FPS; lower
            values produce a steadier readout, higher values react faster.

    Returns:
        Updated smoothed FPS value.
    """
    elapsed = curr_time - prev_time
    if elapsed <= 0.0:
        return smoothed_fps

    instant_fps = 1.0 / elapsed
    if smoothed_fps == 0.0:
        return instant_fps

    return (smoothing_alpha * instant_fps) + ((1.0 - smoothing_alpha) * smoothed_fps)


def draw_fps(
    frame_bgr,
    fps: float,
    origin: tuple[int, int] = (15, 40),
    font_scale: float = 1.0,
    color_bgr: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> None:
    """Overlay the current FPS counter in the top-left corner of the frame.

    Args:
        frame_bgr: Target BGR image modified in-place.
        fps: Frames-per-second value to display.
        origin: (x, y) pixel coordinates of the bottom-left corner of the text.
        font_scale: Scale factor multiplied by the base font size.
        color_bgr: Text color in BGR order (default: bright green).
        thickness: Stroke thickness of the text in pixels.
    """
    cv2.putText(
        img=frame_bgr,
        text=f"FPS: {int(round(fps))}",
        org=origin,
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,  # Clean sans-serif OpenCV font
        fontScale=font_scale,
        color=color_bgr,
        thickness=thickness,
        lineType=cv2.LINE_AA,  # Anti-aliased edges for smoother text rendering
    )


def run(
    camera_index: int | None = None,
    window_title: str = "Stage 1 - Hand Landmarks",
) -> None:
    """Run the webcam capture, landmark detection, and display loop."""
    cap = open_webcam(camera_index=camera_index)
    prev_time = time.perf_counter()
    prev_timestamp_ms = 0
    smoothed_fps = 0.0

    try:
        with create_hand_detector(max_num_hands=1) as detector:
            while cap.isOpened():
                success, frame = read_frame_with_retry(cap)
                if not success:
                    print("Warning: Failed to read frame from webcam; exiting.")
                    break

                # Mirror the frame horizontally (flipCode=1 flips around the y-axis;
                # 0 flips vertically, -1 flips both axes).
                mirrored_frame = cv2.flip(frame, flipCode=1)

                # Ensure strictly monotonically increasing timestamps for VIDEO mode.
                curr_time = time.perf_counter()
                timestamp_ms = max(prev_timestamp_ms + 1, int(curr_time * 1000))
                prev_timestamp_ms = timestamp_ms

                # Detect a single hand and draw its 21 landmarks + connections.
                annotated_frame, _ = detect_and_draw_landmarks(
                    mirrored_frame, detector, timestamp_ms
                )

                # Calculate and render real-time FPS in the top-left corner.
                smoothed_fps = update_fps(prev_time, curr_time, smoothed_fps)
                prev_time = curr_time
                draw_fps(annotated_frame, smoothed_fps)

                cv2.imshow(window_title, annotated_frame)

                # waitKey(1) waits 1 ms for a key event and keeps the GUI responsive.
                # Mask with 0xFF for cross-platform keycode compatibility.
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:  # 'q' or Esc key
                    break
                # Also exit cleanly if the user clicks the window's 'X' close button.
                if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 1: Hand Landmark Detection")
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Explicit camera index (default: auto-select PC webcam, skipping virtual/mobile cameras).",
    )
    args = parser.parse_args()
    run(camera_index=args.camera)
