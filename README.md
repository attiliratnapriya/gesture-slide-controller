# gesture-slide-controller

Control PowerPoint, Google Slides, or PDF presentations hands-free using real-time webcam hand-landmark tracking with **OpenCV**, **MediaPipe HandLandmarker**, and **PyAutoGUI**.

The project is organized in three progressive stages—from raw 21-landmark detection (`stage1_landmarks.py`), to static rule-based gesture debouncing (`stage2_gestures.py`), to the production directional-swipe slide controller (`main.py`).

---

## Project Structure

```text
gesture-slide-controller/
├── stage1_landmarks.py   # Stage 1: Webcam capture, mirroring, 21 hand landmarks, FPS
├── stage2_gestures.py    # Stage 2: Finger-state classifier, 5-frame stability & 1.2s cooldown HUD
├── main.py               # Stage 3 (Production): Directional swipe slide control via PyAutoGUI
├── requirements.txt      # Python dependencies (opencv-python, mediapipe, pyautogui)
├── .gitignore            # Excludes __pycache__, virtual envs, and auto-downloaded model file
└── README.md
```

> **Note:** On first run, `stage1_landmarks.py` automatically downloads `hand_landmarker.task` (MediaPipe's HandLandmarker model bundle) into the project directory if it is not already present.

---

## Features

- **Physical PC Camera Auto-Selection**: Uses OpenCV's device registry (`cv2.videoio_registry.enumerateDevices`) to select your PC's built-in webcam and skip virtual/mobile cameras (such as Phone Link / OBS virtual devices).
- **21-Point Single-Hand Tracking**: Runs MediaPipe `HandLandmarker` in `VIDEO` mode (`num_hands=1`) on horizontally mirrored webcam frames.
- **False-Trigger-Resistant Gesture Logic (`main.py`)**:
  - Combines finger pose with an **anchor-point horizontal swipe tracker** (`dx = landmark[8].x - start_x`) so natural hand movements during speaking or Q&A do not flip slides accidentally.
  - Includes a **4-frame grace counter** to survive brief motion-blur dropouts during fast swipes.
  - Enforces a **1.2-second cooldown** after every triggered slide action.
- **Discreet Always-on-Top Corner HUD (`main.py`)**:
  - Compact `480x360` window pinned on top (`cv2.WND_PROP_TOPMOST`) so it stays visible over full-screen slide decks.
  - Displays live FPS, fingertip swipe trail with threshold marker, `MODE` guide, `STATUS: ACTIVE / PAUSED`, live `dx` displacement, `LAST ACTION`, and a visual cooldown progress bar.
- **Safety Controls**:
  - Press **`p`** to toggle `ACTIVE` / `PAUSED` mode during Q&A.
  - `pyautogui.FAILSAFE = True` (moving the mouse cursor to a screen corner aborts PyAutoGUI).
  - Press **`q`**, **`Esc`**, or click the window **`X`** button to exit cleanly and release the webcam.

---

## Gesture Controls (`main.py`)

| Gesture | Finger Pose (`index, middle, ring, pinky`) | Motion Requirement | Action | Keystroke |
| :--- | :--- | :--- | :--- | :--- |
| **2-Finger Swipe Left** | `True, True, False, False` | Right-to-Left (`dx < -0.09`) | `NEXT_SLIDE` | `Right Arrow` |
| **3-Finger Swipe Right** | `True, True, True, False` | Left-to-Right (`dx > +0.09`) | `PREV_SLIDE` | `Left Arrow` |
| **Any Other Pose / Hold** | Closed fist, open palm, 1 finger, or stationary | — | `NEUTRAL` | *(none)* |

*(Stage 2 prototype [`stage2_gestures.py`](stage2_gestures.py) demonstrates static 5-frame pose classification for `NEXT_SLIDE`, `PREV_SLIDE`, `BLANK_SCREEN`, and `NEUTRAL` without sending OS keystrokes.)*

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd gesture-slide-controller
   ```

2. **Create and activate a virtual environment (recommended):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

---

## Usage

Close any other app or script using the webcam before starting (Windows allows one process at a time to read from the camera).

### Run the Production Slide Controller (`main.py`)
```powershell
python main.py
```
1. Position the compact `480x360` preview window in a corner of your screen.
2. Open PowerPoint, Google Slides, or a PDF viewer in full-screen presentation mode and make sure the slide window has focus.
3. Swipe with **2 fingers** (Right → Left) for the next slide, or **3 fingers** (Left → Right) for the previous slide.

#### Optional CLI Flags
- `--camera <index>` — Explicitly select a camera device index (e.g., `python main.py --camera 0`).
- `--no-topmost` — Disable pinning the preview window on top of other windows (`main.py` only).

### Run Individual Learning/Debug Stages
- **Stage 1 (Landmarks & FPS only):**
  ```powershell
  python stage1_landmarks.py
  ```
- **Stage 2 (Static Pose Recognition, Stability & Cooldown HUD):**
  ```powershell
  python stage2_gestures.py
  ```

---

## Keyboard Hotkeys (Preview Window)

| Key | Action |
| :--- | :--- |
| **`p`** | Toggle `ACTIVE` / `PAUSED` mode (`main.py`) |
| **`q`** / **`Esc`** / **`X`** | Quit cleanly and release webcam |

---

## Tech Stack

- [OpenCV (`opencv-python`)](https://opencv.org/) — Webcam capture, mirroring, HUD rendering, and window management
- [MediaPipe (`mediapipe`)](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) — 21-point 3D hand landmark detection (`HandLandmarker`)
- [PyAutoGUI (`pyautogui`)](https://pyautogui.readthedocs.io/) — Cross-platform keyboard automation
