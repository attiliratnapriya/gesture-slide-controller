"""Stage 2: Rule-based hand gesture classification with stability & cooldown.

Builds on `stage1_landmarks.py` to:
1. Extract 5 boolean finger states [thumb, index, middle, ring, pinky] from the
   21 detected MediaPipe hand landmarks.
2. Map exact finger patterns to presentation commands:
   - [False, True,  True,  False, False] -> NEXT_SLIDE
   - [True,  False, False, False, False] -> PREV_SLIDE
   - [False, False, False, False, False] -> BLANK_SCREEN
   - [True,  True,  True,  True,  True ] -> NEUTRAL
3. Require a 5-frame stability buffer before triggering any action.
4. Enforce a 1.2-second cooldown after each triggered action.
5. Display FPS, current gesture, stability count (0/5 to 5/5), and cooldown
   status cleanly on the OpenCV window.

Press 'q' or 'Esc' to quit.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import time
from typing import Sequence

import cv2

from stage1_landmarks import (
    create_hand_detector,
    detect_and_draw_landmarks,
    draw_fps,
    open_webcam,
    read_frame_with_retry,
    update_fps,
)

# MediaPipe 21-landmark indices used for finger state geometry:
# - Thumb: IP joint (3), Tip (4), and opposite-palm anchor Pinky MCP (17).
# - Four fingers: (Tip, PIP) pairs for Index (8, 6), Middle (12, 10),
#   Ring (16, 14), and Pinky (20, 18).
THUMB_IP_IDX = 3
THUMB_TIP_IDX = 4
PINKY_MCP_IDX = 17
FINGER_TIP_PIP_PAIRS: tuple[tuple[int, int], ...] = (
    (8, 6),    # Index finger
    (12, 10),  # Middle finger
    (16, 14),  # Ring finger
    (20, 18),  # Pinky finger
)

# Exact 5-finger boolean patterns -> command names.
GESTURE_COMMANDS: dict[tuple[bool, bool, bool, bool, bool], str] = {
    (False, True, True, False, False): "NEXT_SLIDE",    # Index + Middle up
    (True, False, False, False, False): "PREV_SLIDE",   # Only Thumb up
    (False, False, False, False, False): "BLANK_SCREEN",  # Closed Fist
    (True, True, True, True, True): "NEUTRAL",          # Open Palm
}

# Commands that represent active triggers and therefore engage the cooldown timer.
ACTION_COMMANDS: frozenset[str] = frozenset(
    {"NEXT_SLIDE", "PREV_SLIDE", "BLANK_SCREEN"}
)

STABILITY_FRAMES = 5
COOLDOWN_SECONDS = 1.2


@dataclass(frozen=True)
class GestureStatus:
    """Snapshot of the gesture state machine for the current video frame."""

    current_gesture: str | None
    stability_count: int
    required_frames: int
    cooldown_remaining: float
    triggered_command: str | None
    last_triggered: str | None


def get_finger_states(landmarks: Sequence) -> list[bool]:
    """Determine raised/extended state for all 5 fingers from 21 landmarks.

    Args:
        landmarks: Sequence of 21 MediaPipe landmarks (each exposing `.x` and
            `.y` normalized coordinates in [0.0, 1.0]), or a landmark container
            with a `.landmark` attribute.

    Returns:
        List of 5 booleans `[thumb, index, middle, ring, pinky]`, where `True`
        indicates the finger is extended/raised and `False` indicates folded.
    """
    points = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks
    if len(points) < 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(points)}.")

    # Thumb: compare horizontal x distance from the opposite side of the palm
    # (pinky MCP, landmark 17) to thumb tip (4) vs thumb IP joint (3).
    # Using abs() distance makes this work symmetrically for both left and
    # right hands in mirrored or unmirrored views.
    palm_anchor_x = points[PINKY_MCP_IDX].x
    thumb_tip_dist = abs(points[THUMB_TIP_IDX].x - palm_anchor_x)
    thumb_ip_dist = abs(points[THUMB_IP_IDX].x - palm_anchor_x)
    thumb_open = thumb_tip_dist > thumb_ip_dist

    # Four fingers: in image coordinates y=0 is the top edge, so a raised
    # fingertip has a strictly smaller y value than its lower PIP joint.
    finger_states = [thumb_open]
    for tip_idx, pip_idx in FINGER_TIP_PIP_PAIRS:
        finger_states.append(points[tip_idx].y < points[pip_idx].y)

    return finger_states


def classify_gesture(finger_states: Sequence[bool]) -> str | None:
    """Map a 5-boolean finger state pattern to a named gesture command.

    Args:
        finger_states: 5 booleans `[thumb, index, middle, ring, pinky]`.

    Returns:
        Command string (`NEXT_SLIDE`, `PREV_SLIDE`, `BLANK_SCREEN`, `NEUTRAL`),
        or `None` if the finger pattern does not match a defined gesture.
    """
    return GESTURE_COMMANDS.get(tuple(bool(s) for s in finger_states))


class GestureBuffer:
    """Debounces raw frame-by-frame gestures with stability and cooldown logic."""

    def __init__(
        self,
        required_frames: int = STABILITY_FRAMES,
        cooldown_seconds: float = COOLDOWN_SECONDS,
    ) -> None:
        """Initialize the gesture stability buffer and cooldown timer.

        Args:
            required_frames: Number of consecutive matching frames needed to
                confirm a gesture (default: 5).
            cooldown_seconds: Minimum delay in seconds after any action trigger
                before another action can fire (default: 1.2).
        """
        self.required_frames = required_frames
        self.cooldown_seconds = cooldown_seconds
        self._candidate_gesture: str | None = None
        self._consecutive_frames: int = 0
        self._cooldown_until: float = 0.0
        self._last_triggered: str | None = None

    def update(
        self,
        gesture: str | None,
        now: float | None = None,
    ) -> GestureStatus:
        """Advance the state machine by one frame.

        Args:
            gesture: Classified gesture name for the current frame, or `None`.
            now: Monotonic timestamp in seconds (`time.perf_counter()` used
                automatically if omitted).

        Returns:
            A `GestureStatus` snapshot describing current gesture, stability
            count (`0` to `required_frames`), cooldown status, and any trigger.
        """
        current_time = time.perf_counter() if now is None else now
        cooldown_remaining = max(0.0, self._cooldown_until - current_time)

        if cooldown_remaining > 0.0:
            # Clear accumulated stability during cooldown so the user must hold
            # a fresh 5 consecutive frames once the cooldown finishes.
            self._candidate_gesture = None
            self._consecutive_frames = 0
            return GestureStatus(
                current_gesture=gesture,
                stability_count=0,
                required_frames=self.required_frames,
                cooldown_remaining=cooldown_remaining,
                triggered_command=None,
                last_triggered=self._last_triggered,
            )

        if gesture is None:
            self._candidate_gesture = None
            self._consecutive_frames = 0
        elif gesture == self._candidate_gesture:
            self._consecutive_frames = min(
                self._consecutive_frames + 1, self.required_frames
            )
        else:
            self._candidate_gesture = gesture
            self._consecutive_frames = 1

        triggered_command: str | None = None
        if (
            gesture in ACTION_COMMANDS
            and self._consecutive_frames >= self.required_frames
        ):
            triggered_command = gesture
            self._last_triggered = gesture
            self._cooldown_until = current_time + self.cooldown_seconds
            cooldown_remaining = self.cooldown_seconds
            # Reset stability buffer immediately after firing to prevent repeats.
            self._candidate_gesture = None
            self._consecutive_frames = 0

        return GestureStatus(
            current_gesture=gesture,
            stability_count=self._consecutive_frames,
            required_frames=self.required_frames,
            cooldown_remaining=cooldown_remaining,
            triggered_command=triggered_command,
            last_triggered=self._last_triggered,
        )


def draw_gesture_hud(
    frame_bgr,
    status: GestureStatus,
    panel_origin: tuple[int, int] = (15, 58),
    panel_size: tuple[int, int] = (340, 125),
    bg_alpha: float = 0.55,
) -> None:
    """Render current gesture, stability (0/5-5/5), and cooldown status on frame.

    Args:
        frame_bgr: Target BGR image modified in-place.
        status: Current `GestureStatus` from `GestureBuffer.update()`.
        panel_origin: Top-left `(x, y)` corner of the HUD panel (placed below
            the top-left FPS text).
        panel_size: `(width, height)` of the semi-transparent HUD backdrop.
        bg_alpha: Opacity [0.0, 1.0] of the dark HUD backdrop.
    """
    x, y = panel_origin
    width, height = panel_size
    frame_h, frame_w = frame_bgr.shape[:2]

    x2 = min(x + width, frame_w)
    y2 = min(y + height, frame_h)
    if x < x2 and y < y2:
        # Blend a dark rectangle with the frame region for clean text contrast.
        roi = frame_bgr[y:y2, x:x2]
        overlay = roi.copy()
        overlay[:] = (20, 20, 20)
        cv2.addWeighted(overlay, bg_alpha, roi, 1.0 - bg_alpha, 0.0, dst=roi)

    gesture_label = status.current_gesture or "NONE"
    gesture_color = (255, 255, 255) if status.current_gesture else (170, 170, 170)
    if status.current_gesture in ACTION_COMMANDS:
        gesture_color = (0, 255, 255)  # Yellow-cyan highlight for active commands

    if status.stability_count >= status.required_frames:
        stability_color = (0, 255, 0)
    elif status.stability_count > 0:
        stability_color = (0, 215, 255)
    else:
        stability_color = (170, 170, 170)

    if status.cooldown_remaining > 0.0:
        cooldown_text = f"Cooldown: {status.cooldown_remaining:.1f}s"
        cooldown_color = (0, 120, 255)  # Orange-red while cooling down
    else:
        cooldown_text = "Cooldown: READY"
        cooldown_color = (0, 255, 0)    # Green when ready to trigger

    cv2.putText(
        img=frame_bgr,
        text=f"Gesture: {gesture_label}",
        org=(x + 12, y + 30),
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=0.72,
        color=gesture_color,
        thickness=2,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        img=frame_bgr,
        text=f"Stability: {status.stability_count}/{status.required_frames}",
        org=(x + 12, y + 62),
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=0.72,
        color=stability_color,
        thickness=2,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        img=frame_bgr,
        text=cooldown_text,
        org=(x + 12, y + 94),
        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
        fontScale=0.72,
        color=cooldown_color,
        thickness=2,
        lineType=cv2.LINE_AA,
    )

    if status.last_triggered:
        cv2.putText(
            img=frame_bgr,
            text=f"Last Trigger: {status.last_triggered}",
            org=(x + 12, y + 118),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.52,
            color=(200, 200, 200),
            thickness=1,
            lineType=cv2.LINE_AA,
        )


def run(
    camera_index: int | None = None,
    window_title: str = "Stage 2 - Gesture Recognition",
) -> None:
    """Run the webcam loop with landmark detection, gesture classification, and HUD."""
    cap = open_webcam(camera_index=camera_index)
    gesture_buffer = GestureBuffer(
        required_frames=STABILITY_FRAMES,
        cooldown_seconds=COOLDOWN_SECONDS,
    )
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

                # Mirror horizontally so left/right hand movements match the screen.
                mirrored_frame = cv2.flip(frame, flipCode=1)

                curr_time = time.perf_counter()
                timestamp_ms = max(prev_timestamp_ms + 1, int(curr_time * 1000))
                prev_timestamp_ms = timestamp_ms

                annotated_frame, hand_landmarks_list = detect_and_draw_landmarks(
                    mirrored_frame, detector, timestamp_ms
                )

                # Extract finger states and classify when a hand is visible.
                raw_gesture: str | None = None
                if hand_landmarks_list:
                    finger_states = get_finger_states(hand_landmarks_list[0])
                    raw_gesture = classify_gesture(finger_states)

                status = gesture_buffer.update(raw_gesture, now=curr_time)
                if status.triggered_command:
                    print(f"[TRIGGER] {status.triggered_command}")

                smoothed_fps = update_fps(prev_time, curr_time, smoothed_fps)
                prev_time = curr_time

                draw_fps(annotated_frame, smoothed_fps)
                draw_gesture_hud(annotated_frame, status)

                cv2.imshow(window_title, annotated_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                # Also exit cleanly if the user clicks the window's 'X' close button.
                if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2: Hand Gesture Recognition")
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Explicit camera index (default: auto-select PC webcam, skipping virtual/mobile cameras).",
    )
    args = parser.parse_args()
    run(camera_index=args.camera)
