"""Production Gesture-Controlled Presentation Assistant.

Combines static finger-pose classification with directional anchor-point swipe
tracking in `main.py` (built on `stage1_landmarks.py` and `stage2_gestures.py`)
and dispatches OS-level slide keystrokes via PyAutoGUI.

Active Commands (ONLY two commands; all other poses stay NEUTRAL):
    - NEXT_SLIDE (2-Finger Right-to-Left Swipe):
        * Pose: `index=True, middle=True, ring=False, pinky=False`
        * Anchors `swipe_start_x = landmark[8].x` (4-frame grace for blur).
        * `dx = landmark[8].x - swipe_start_x < -0.09` -> `pyautogui.press('right')`
    - PREV_SLIDE (3-Finger Left-to-Right Swipe):
        * Pose: `index=True, middle=True, ring=True, pinky=False`
        * Anchors `prev_start_x = landmark[8].x` (4-frame grace for blur).
        * `dx = landmark[8].x - prev_start_x > +0.09` -> `pyautogui.press('left')`
    - Strict Neutral Default:
        * Closed fist, open palm, 1 finger, stationary hold, etc. -> NEUTRAL.

Safety Hotkeys (on the OpenCV preview window):
    - 'p' : Toggle ACTIVE / PAUSED mode (safe for Q&A without flipping slides)
    - 'q' : Quit cleanly (Esc and window 'X' button also exit cleanly)
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import time
from typing import Sequence

import cv2
import pyautogui

from stage1_landmarks import (
    create_hand_detector,
    detect_and_draw_landmarks,
    draw_fps,
    open_webcam,
    read_frame_with_retry,
    update_fps,
)
from stage2_gestures import COOLDOWN_SECONDS, get_finger_states

# Compact corner-monitor window dimensions (width, height) in pixels.
PREVIEW_SIZE: tuple[int, int] = (480, 360)

# Swipe detection constants.
INDEX_TIP_IDX = 8
SWIPE_THRESHOLD = 0.09
SWIPE_GRACE_FRAMES = 4
TRAIL_MAX_POINTS = 16

MODE_HELP_TEXT = "MODE: 2-FINGER NEXT | 3-FINGER PREV | OTHER = NEUTRAL"

# Maps the two active commands to PyAutoGUI key names.
# NEUTRAL is intentionally omitted so no other pose ever sends a keystroke.
KEYSTROKE_MAP: dict[str, str] = {
    "NEXT_SLIDE": "right",
    "PREV_SLIDE": "left",
}


@dataclass(frozen=True)
class ControllerStatus:
    """Snapshot of the directional swipe recognizer for the current frame."""

    current_gesture: str
    active_pose: str | None
    cooldown_remaining: float
    triggered_command: str | None
    swipe_dx: float
    swipe_anchor_xy: tuple[float, float] | None
    trail_points: tuple[tuple[float, float], ...]


@dataclass
class _SwipeTracker:
    """Internal anchor-point tracker shared by NEXT_SLIDE and PREV_SLIDE."""

    start_x: float | None = None
    grace_frames: int = 0
    anchor_xy: tuple[float, float] | None = None
    last_dx: float = 0.0
    trail_points: deque[tuple[float, float]] | None = None

    def __post_init__(self) -> None:
        if self.trail_points is None:
            self.trail_points = deque(maxlen=TRAIL_MAX_POINTS)

    def reset(self) -> None:
        """Clear the anchor point, grace counter, and visual trail."""
        self.start_x = None
        self.grace_frames = 0
        self.anchor_xy = None
        self.last_dx = 0.0
        self.trail_points.clear()

    def step(
        self,
        pose_active: bool,
        tip_xy: tuple[float, float] | None,
        max_grace_frames: int,
    ) -> float | None:
        """Update anchor tracking for one frame; return `dx` if active."""
        if pose_active and tip_xy is not None:
            self.grace_frames = 0
            tip_x, tip_y = tip_xy
            if self.start_x is None:
                self.start_x = tip_x
                self.anchor_xy = (tip_x, tip_y)
                self.trail_points.clear()
            self.trail_points.append((tip_x, tip_y))
            self.last_dx = tip_x - self.start_x
            return self.last_dx

        if self.start_x is not None:
            self.grace_frames += 1
            if self.grace_frames > max_grace_frames:
                self.reset()
        return None


def configure_pyautogui() -> None:
    """Configure PyAutoGUI timing and emergency fail-safe settings."""
    # Disable PyAutoGUI's default 0.1s post-action sleep so video stays smooth.
    pyautogui.PAUSE = 0
    # Moving the mouse cursor to any screen corner aborts PyAutoGUI safely.
    pyautogui.FAILSAFE = True


def dispatch_presentation_key(command: str | None) -> str | None:
    """Send the OS keystroke corresponding to NEXT_SLIDE or PREV_SLIDE.

    Args:
        command: Triggered command name from `SwipeGestureController.update()`,
            or `None`.

    Returns:
        The dispatched command name if a keystroke was sent, otherwise `None`.
    """
    if command is None:
        return None

    key = KEYSTROKE_MAP.get(command)
    if key is None:
        return None

    try:
        pyautogui.press(key)
        return command
    except pyautogui.FailSafeException:
        print("Warning: PyAutoGUI fail-safe triggered (cursor at screen corner).")
        return None


def is_two_finger_pose(finger_states: Sequence[bool]) -> bool:
    """Return True for NEXT_SLIDE pose (index & middle up; ring & pinky down)."""
    # finger_states is [thumb, index, middle, ring, pinky].
    return list(finger_states[1:5]) == [True, True, False, False]


def is_three_finger_pose(finger_states: Sequence[bool]) -> bool:
    """Return True for PREV_SLIDE pose (index, middle & ring up; pinky down)."""
    return list(finger_states[1:5]) == [True, True, True, False]


class SwipeGestureController:
    """Two-command directional swipe recognizer with strict NEUTRAL fallback."""

    def __init__(
        self,
        swipe_threshold: float = SWIPE_THRESHOLD,
        max_grace_frames: int = SWIPE_GRACE_FRAMES,
        cooldown_seconds: float = COOLDOWN_SECONDS,
    ) -> None:
        """Initialize anchor trackers, grace counters, and cooldown timer.

        Args:
            swipe_threshold: Minimum normalized x displacement (`0.09`) from
                the pose anchor to trigger `NEXT_SLIDE` (`< -0.09`) or
                `PREV_SLIDE` (`> +0.09`).
            max_grace_frames: Consecutive non-matching frames (`4`) tolerated
                before resetting a pose anchor (shields against motion blur).
            cooldown_seconds: Delay (`1.2s`) after any action trigger before
                another trigger is permitted.
        """
        self.swipe_threshold = swipe_threshold
        self.max_grace_frames = max_grace_frames
        self.cooldown_seconds = cooldown_seconds

        self._next_tracker = _SwipeTracker()
        self._prev_tracker = _SwipeTracker()
        self._cooldown_until: float = 0.0

    @property
    def swipe_start_x(self) -> float | None:
        """Current anchor x for 2-finger NEXT_SLIDE tracking."""
        return self._next_tracker.start_x

    @property
    def prev_start_x(self) -> float | None:
        """Current anchor x for 3-finger PREV_SLIDE tracking."""
        return self._prev_tracker.start_x

    def reset_buffers(self) -> None:
        """Clear both 2-finger and 3-finger swipe anchors and trails."""
        self._next_tracker.reset()
        self._prev_tracker.reset()

    def update(
        self,
        finger_states: Sequence[bool] | None,
        index_tip_xy: tuple[float, float] | None,
        now: float | None = None,
    ) -> ControllerStatus:
        """Process one frame of finger states and index fingertip coordinates.

        Args:
            finger_states: 5 booleans `[thumb, index, middle, ring, pinky]`, or
                `None` when no hand is detected or the controller is PAUSED.
            index_tip_xy: Normalized `(x, y)` coordinates of `landmark[8]`, or
                `None` when unavailable.
            now: Monotonic timestamp in seconds (`time.perf_counter()` if None).

        Returns:
            `ControllerStatus` with `NEXT_SLIDE`, `PREV_SLIDE`, or `NEUTRAL`,
            live `swipe_dx`, active pose label, cooldown, and trail points.
        """
        current_time = time.perf_counter() if now is None else now
        cooldown_remaining = max(0.0, self._cooldown_until - current_time)

        if cooldown_remaining > 0.0:
            self.reset_buffers()
            return ControllerStatus(
                current_gesture="NEUTRAL",
                active_pose=None,
                cooldown_remaining=cooldown_remaining,
                triggered_command=None,
                swipe_dx=0.0,
                swipe_anchor_xy=None,
                trail_points=(),
            )

        two_finger = (
            finger_states is not None
            and index_tip_xy is not None
            and is_two_finger_pose(finger_states)
        )
        three_finger = (
            finger_states is not None
            and index_tip_xy is not None
            and is_three_finger_pose(finger_states)
        )

        dx_next = self._next_tracker.step(
            two_finger, index_tip_xy, self.max_grace_frames
        )
        dx_prev = self._prev_tracker.step(
            three_finger, index_tip_xy, self.max_grace_frames
        )

        # 1) NEXT_SLIDE: 2-finger Right-to-Left swipe (dx < -0.09)
        if dx_next is not None:
            if dx_next < -self.swipe_threshold:
                self.reset_buffers()
                self._cooldown_until = current_time + self.cooldown_seconds
                return ControllerStatus(
                    current_gesture="NEXT_SLIDE",
                    active_pose="2-FINGER",
                    cooldown_remaining=self.cooldown_seconds,
                    triggered_command="NEXT_SLIDE",
                    swipe_dx=dx_next,
                    swipe_anchor_xy=None,
                    trail_points=(),
                )
            return ControllerStatus(
                current_gesture="NEUTRAL",
                active_pose="2-FINGER",
                cooldown_remaining=0.0,
                triggered_command=None,
                swipe_dx=dx_next,
                swipe_anchor_xy=self._next_tracker.anchor_xy,
                trail_points=tuple(self._next_tracker.trail_points),
            )

        # 2) PREV_SLIDE: 3-finger Left-to-Right swipe (dx > +0.09)
        if dx_prev is not None:
            if dx_prev > self.swipe_threshold:
                self.reset_buffers()
                self._cooldown_until = current_time + self.cooldown_seconds
                return ControllerStatus(
                    current_gesture="PREV_SLIDE",
                    active_pose="3-FINGER",
                    cooldown_remaining=self.cooldown_seconds,
                    triggered_command="PREV_SLIDE",
                    swipe_dx=dx_prev,
                    swipe_anchor_xy=None,
                    trail_points=(),
                )
            return ControllerStatus(
                current_gesture="NEUTRAL",
                active_pose="3-FINGER",
                cooldown_remaining=0.0,
                triggered_command=None,
                swipe_dx=dx_prev,
                swipe_anchor_xy=self._prev_tracker.anchor_xy,
                trail_points=tuple(self._prev_tracker.trail_points),
            )

        # 3) Strict Neutral Fallback: closed fist, open palm, 1 finger, or grace gap.
        if self._next_tracker.start_x is not None:
            return ControllerStatus(
                current_gesture="NEUTRAL",
                active_pose="2-FINGER",
                cooldown_remaining=0.0,
                triggered_command=None,
                swipe_dx=self._next_tracker.last_dx,
                swipe_anchor_xy=self._next_tracker.anchor_xy,
                trail_points=tuple(self._next_tracker.trail_points),
            )
        if self._prev_tracker.start_x is not None:
            return ControllerStatus(
                current_gesture="NEUTRAL",
                active_pose="3-FINGER",
                cooldown_remaining=0.0,
                triggered_command=None,
                swipe_dx=self._prev_tracker.last_dx,
                swipe_anchor_xy=self._prev_tracker.anchor_xy,
                trail_points=tuple(self._prev_tracker.trail_points),
            )

        return ControllerStatus(
            current_gesture="NEUTRAL",
            active_pose=None,
            cooldown_remaining=0.0,
            triggered_command=None,
            swipe_dx=0.0,
            swipe_anchor_xy=None,
            trail_points=(),
        )


def setup_preview_window(
    window_title: str,
    size: tuple[int, int] = PREVIEW_SIZE,
    pin_on_top: bool = True,
) -> None:
    """Create a compact OpenCV preview window, optionally pinned above slides.

    Args:
        window_title: Unique title string identifying the OpenCV window.
        size: `(width, height)` in pixels for the discreet corner monitor.
        pin_on_top: If `True`, sets `WND_PROP_TOPMOST` so the preview stays
            visible over full-screen PowerPoint / Google Slides.
    """
    width, height = size
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_title, width, height)
    if pin_on_top and hasattr(cv2, "WND_PROP_TOPMOST"):
        cv2.setWindowProperty(window_title, cv2.WND_PROP_TOPMOST, 1)


def handle_keypress(key_code: int, is_active: bool) -> tuple[bool, bool]:
    """Process OpenCV window hotkeys for pause/resume and clean exit.

    Args:
        key_code: Raw integer returned by `cv2.waitKey(1)`.
        is_active: Current presentation-control mode (`True` = ACTIVE,
            `False` = PAUSED).

    Returns:
        Tuple `(should_quit, updated_is_active)`.
    """
    masked = key_code & 0xFF
    if masked == 255:
        return False, is_active

    if masked in (ord("q"), ord("Q"), 27):  # 'q', 'Q', or Esc
        return True, is_active

    if masked in (ord("p"), ord("P")):
        return False, not is_active

    return False, is_active


def draw_swipe_trail(
    frame_bgr,
    trail_points: Sequence[tuple[float, float]],
    anchor_xy: tuple[float, float] | None = None,
    active_pose: str | None = None,
    swipe_threshold: float = SWIPE_THRESHOLD,
) -> None:
    """Draw the index-fingertip swipe trail and directional threshold tick.

    Args:
        frame_bgr: Preview BGR frame modified in-place.
        trail_points: Normalized `(x, y)` points recorded since anchor start.
        anchor_xy: Normalized `(x, y)` anchor where the swipe started.
        active_pose: `'2-FINGER'` (shows `-0.09` left target) or `'3-FINGER'`
            (shows `+0.09` right target).
        swipe_threshold: Normalized horizontal distance (`0.09`).
    """
    if not trail_points:
        return

    frame_h, frame_w = frame_bgr.shape[:2]
    pixel_pts = [
        (
            max(0, min(frame_w - 1, int(round(x * frame_w)))),
            max(0, min(frame_h - 1, int(round(y * frame_h)))),
        )
        for x, y in trail_points
    ]

    anchor = anchor_xy if anchor_xy is not None else trail_points[0]
    x0_norm, y0_norm = anchor
    x0_px = max(0, min(frame_w - 1, int(round(x0_norm * frame_w))))
    y0_px = max(0, min(frame_h - 1, int(round(y0_norm * frame_h))))

    # Show the directional target threshold tick (-0.09 for 2F, +0.09 for 3F).
    target_norm = (
        x0_norm + swipe_threshold
        if active_pose == "3-FINGER"
        else x0_norm - swipe_threshold
    )
    target_px = max(0, min(frame_w - 1, int(round(target_norm * frame_w))))

    cv2.line(
        frame_bgr, (x0_px, y0_px), (target_px, y0_px), (105, 105, 105), 1, cv2.LINE_AA
    )
    cv2.line(
        frame_bgr,
        (target_px, max(0, y0_px - 9)),
        (target_px, min(frame_h - 1, y0_px + 9)),
        (0, 220, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.circle(frame_bgr, (x0_px, y0_px), 4, (255, 180, 0), 1, lineType=cv2.LINE_AA)

    total = len(pixel_pts)
    for i in range(1, total):
        intensity = int(120 + (135 * i / max(1, total - 1)))
        cv2.line(
            frame_bgr,
            pixel_pts[i - 1],
            pixel_pts[i],
            (intensity, 255, 0),
            thickness=2 if i == total - 1 else 1,
            lineType=cv2.LINE_AA,
        )

    for i, pt in enumerate(pixel_pts):
        radius = 4 if i == total - 1 else 2
        color = (0, 255, 255) if i == total - 1 else (180, 220, 80)
        cv2.circle(frame_bgr, pt, radius, color, -1, lineType=cv2.LINE_AA)


def format_dx_hud(
    active_pose: str | None,
    dx: float,
    swipe_threshold: float = SWIPE_THRESHOLD,
) -> str:
    """Format live horizontal displacement against the active pose threshold."""
    if active_pose == "2-FINGER":
        return f"2F dx: {dx:+.2f} / -{swipe_threshold:.2f}"
    if active_pose == "3-FINGER":
        return f"3F dx: {dx:+.2f} / +{swipe_threshold:.2f}"
    return "NEUTRAL | dx: +0.00"


def draw_status_bar(
    frame_bgr,
    is_active: bool,
    status: ControllerStatus,
    last_action: str | None,
    cooldown_seconds: float = COOLDOWN_SECONDS,
    swipe_threshold: float = SWIPE_THRESHOLD,
    bar_height: int = 84,
    bg_alpha: float = 0.72,
) -> None:
    """Render a compact bottom status bar with mode guide, dx, and cooldown.

    Args:
        frame_bgr: Compact preview BGR image (480x360) modified in-place.
        is_active: Whether gesture-to-keystroke dispatching is ACTIVE or PAUSED.
        status: Latest `ControllerStatus` from `SwipeGestureController.update()`.
        last_action: Name of the most recent dispatched presentation command.
        cooldown_seconds: Configured cooldown duration used to scale the bar.
        swipe_threshold: Swipe displacement threshold displayed alongside `dx`.
        bar_height: Height of the bottom overlay strip in pixels.
        bg_alpha: Opacity [0.0, 1.0] of the dark status bar backdrop.
    """
    frame_h, frame_w = frame_bgr.shape[:2]
    y_top = max(0, frame_h - bar_height)

    roi = frame_bgr[y_top:frame_h, 0:frame_w]
    overlay = roi.copy()
    overlay[:] = (18, 18, 18)
    cv2.addWeighted(overlay, bg_alpha, roi, 1.0 - bg_alpha, 0.0, dst=roi)

    # Row 1: Gesture mapping guide.
    cv2.putText(
        img=frame_bgr,
        text=MODE_HELP_TEXT,
        org=(10, y_top + 18),
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=0.38,
        color=(180, 220, 255),
        thickness=1,
        lineType=cv2.LINE_AA,
    )

    # Row 2: STATUS (left) and live dx progress (right).
    status_label = "STATUS: ACTIVE" if is_active else "STATUS: PAUSED"
    status_color = (0, 230, 118) if is_active else (0, 165, 255)
    cv2.putText(
        img=frame_bgr,
        text=status_label,
        org=(10, y_top + 43),
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=0.52,
        color=status_color,
        thickness=2,
        lineType=cv2.LINE_AA,
    )

    dx_text = format_dx_hud(status.active_pose, status.swipe_dx, swipe_threshold)
    dx_color = (0, 255, 255) if status.active_pose else (200, 200, 200)
    cv2.putText(
        img=frame_bgr,
        text=dx_text,
        org=(max(210, frame_w - 210), y_top + 43),
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=0.44,
        color=dx_color,
        thickness=1,
        lineType=cv2.LINE_AA,
    )

    # Row 3: LAST ACTION (left) and visual cooldown progress bar (right).
    action_label = f"LAST ACTION: {last_action or 'NONE'}"
    cv2.putText(
        img=frame_bgr,
        text=action_label,
        org=(10, y_top + 70),
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=0.46,
        color=(255, 255, 255),
        thickness=1,
        lineType=cv2.LINE_AA,
    )

    bar_w = 135
    bar_h = 11
    bar_x = max(230, frame_w - bar_w - 12)
    bar_y = y_top + 61

    if cooldown_seconds > 0.0 and status.cooldown_remaining > 0.0:
        progress = max(
            0.0, min(1.0, 1.0 - (status.cooldown_remaining / cooldown_seconds))
        )
        bar_color = (0, 165, 255)
        cd_caption = f"{status.cooldown_remaining:.1f}s"
    else:
        progress = 1.0
        bar_color = (0, 230, 118) if is_active else (120, 120, 120)
        cd_caption = "READY" if is_active else "PAUSED"

    cv2.rectangle(
        img=frame_bgr,
        pt1=(bar_x, bar_y),
        pt2=(bar_x + bar_w, bar_y + bar_h),
        color=(95, 95, 95),
        thickness=1,
    )
    fill_w = int(round((bar_w - 2) * progress))
    if fill_w > 0:
        cv2.rectangle(
            img=frame_bgr,
            pt1=(bar_x + 1, bar_y + 1),
            pt2=(bar_x + 1 + fill_w, bar_y + bar_h - 1),
            color=bar_color,
            thickness=-1,
        )

    cv2.putText(
        img=frame_bgr,
        text=cd_caption,
        org=(bar_x, bar_y - 3),
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=0.36,
        color=bar_color,
        thickness=1,
        lineType=cv2.LINE_AA,
    )


def run(
    camera_index: int | None = None,
    pin_on_top: bool = True,
    preview_size: tuple[int, int] = PREVIEW_SIZE,
    window_title: str = "Gesture Slide Controller",
) -> None:
    """Run the real-time presentation gesture controller."""
    configure_pyautogui()
    cap = open_webcam(camera_index=camera_index)
    setup_preview_window(window_title, size=preview_size, pin_on_top=pin_on_top)

    controller = SwipeGestureController(
        swipe_threshold=SWIPE_THRESHOLD,
        max_grace_frames=SWIPE_GRACE_FRAMES,
        cooldown_seconds=COOLDOWN_SECONDS,
    )
    is_active = True
    last_action: str | None = None
    prev_time = time.perf_counter()
    prev_timestamp_ms = 0
    smoothed_fps = 0.0

    print("Controls: press 'p' to pause/resume, 'q' or Esc to quit.")

    try:
        with create_hand_detector(max_num_hands=1) as detector:
            while cap.isOpened():
                success, frame = read_frame_with_retry(cap)
                if not success:
                    print("Warning: Failed to read frame from webcam; exiting.")
                    break

                mirrored_frame = cv2.flip(frame, flipCode=1)

                curr_time = time.perf_counter()
                timestamp_ms = max(prev_timestamp_ms + 1, int(curr_time * 1000))
                prev_timestamp_ms = timestamp_ms

                annotated_frame, hand_landmarks_list = detect_and_draw_landmarks(
                    mirrored_frame, detector, timestamp_ms
                )

                finger_states: list[bool] | None = None
                index_tip_xy: tuple[float, float] | None = None
                if is_active and hand_landmarks_list:
                    landmarks = hand_landmarks_list[0]
                    finger_states = get_finger_states(landmarks)
                    tip = landmarks[INDEX_TIP_IDX]
                    index_tip_xy = (float(tip.x), float(tip.y))

                status = controller.update(
                    finger_states=finger_states,
                    index_tip_xy=index_tip_xy,
                    now=curr_time,
                )
                if is_active and status.triggered_command:
                    sent = dispatch_presentation_key(status.triggered_command)
                    if sent:
                        last_action = sent
                        print(f"[ACTION] {sent} -> pressed '{KEYSTROKE_MAP[sent]}'")

                preview_frame = cv2.resize(
                    annotated_frame, preview_size, interpolation=cv2.INTER_AREA
                )

                draw_swipe_trail(
                    preview_frame,
                    status.trail_points,
                    anchor_xy=status.swipe_anchor_xy,
                    active_pose=status.active_pose,
                    swipe_threshold=SWIPE_THRESHOLD,
                )

                smoothed_fps = update_fps(prev_time, curr_time, smoothed_fps)
                prev_time = curr_time

                draw_fps(
                    preview_frame,
                    smoothed_fps,
                    origin=(10, 24),
                    font_scale=0.6,
                    thickness=2,
                )
                draw_status_bar(
                    preview_frame,
                    is_active=is_active,
                    status=status,
                    last_action=last_action,
                    cooldown_seconds=COOLDOWN_SECONDS,
                    swipe_threshold=SWIPE_THRESHOLD,
                )

                cv2.imshow(window_title, preview_frame)

                should_quit, new_active = handle_keypress(cv2.waitKey(1), is_active)
                if new_active != is_active:
                    is_active = new_active
                    controller.reset_buffers()
                    print(f"[MODE] {'ACTIVE' if is_active else 'PAUSED'}")

                if should_quit:
                    break
                if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Gesture-controlled presentation slide navigator."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Explicit camera index (default: auto-select PC webcam).",
    )
    parser.add_argument(
        "--no-topmost",
        action="store_true",
        help="Do not pin the 480x360 preview window above other windows.",
    )
    args = parser.parse_args()
    run(camera_index=args.camera, pin_on_top=not args.no_topmost)
