# Universal Speed Camera

A two-stage vehicle speed estimation system designed to work universally across any camera angle, road layout, and direction of travel. Features automated video stabilization to compensate for handheld camera shake, an interactive browser-based calibration tool, and automated image pair verification for measured vehicles.

---

## Features

- **Handheld Video Stabilization:** Automatically cancels camera shake relative to the reference frame using feature tracking and affine motion estimation.
- **Two-Stage Workflow:**
  - **Stage 1 (Calibration):** Automatically extracts a reference frame and generates a standalone, interactive HTML calibration page.
  - **Stage 2 (Analysis):** Tracks moving vehicles, calculates speeds based on line crossing times, and saves annotated verification images.
- **Browser-Based Calibration Tool:** Draw reference lines directly on the extracted frame in any browser and download the `.txt` calibration file.
- **Bidirectional Detection:** Accurately measures vehicles traveling in either direction (Line 1 &rarr; Line 2 or Line 2 &rarr; Line 1).
- **Sequential Identification & Standardized Naming:** Vehicles are numbered sequentially (`#0001`, `#0002`, ...), and output image filenames follow a fixed-width naming convention with timestamps and speed measurements formatted to 3 decimal places.
- **Visual Verification Images:** Outputs annotated frame captures with the calibration lines, vehicle bounding boxes, sequential IDs, and speed overlays.

---

## Dependencies & Installation

### Python Requirements
- **Python 3.10+**
- **OpenCV (`opencv-python-headless`)**: Headless video I/O, image processing, stabilization, and rendering (no GUI/X11 or display server dependencies needed).
- **NumPy (`numpy`)**: Geometric computations and coordinate array handling.
- **pytest (`pytest`)** *(optional, for running tests)*: Test runner and assertions.

---

### Method 1: Python Virtual Environment (`venv` + `pip`)

The recommended method to isolate dependencies:

```bash
# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Install dependencies (headless OpenCV without GUI dependencies)
pip install opencv-python-headless numpy pytest
```

---

### Method 2: System Package Managers

> **Note:** Only openSUSE provides an official dedicated headless (`opencv-nogui`) package in its distribution repositories. Debian, Ubuntu, Fedora, and Arch only package OpenCV with GUI dependencies (GTK/Qt/X11); on those distributions, **Method 1 (`pip install opencv-python-headless`)** is the recommended way to avoid GUI/X11 libraries.

#### **openSUSE / SUSE** (native headless build available)
```bash
sudo zypper install opencv-nogui python3-opencv python3-numpy python3-pytest
```

#### **Debian / Ubuntu**
```bash
sudo apt update
# Use --no-install-recommends to avoid optional desktop dependencies:
sudo apt install --no-install-recommends python3-opencv python3-numpy python3-pytest
```
*(For a fully headless installation without X11/GUI libraries, use Method 1)*

#### **Fedora / RHEL**
```bash
sudo dnf install python3-opencv python3-numpy python3-pytest
```
*(For a fully headless installation without GUI libraries, use Method 1)*

#### **Arch Linux**
```bash
sudo pacman -S python-opencv python-numpy python-pytest
```
*(For a fully headless installation, use Method 1)*

---

## Usage Guide

The pipeline operates in two distinct stages:

```
[ Input Video ] ──(Stage 1)──> [ <video>.jpg & <video>.html ]
                                         │
                                   Browser Setup
                                         │
                                         ▼
                                   [ <video>.txt ]
                                         │
[ Input Video ] ──(Stage 2)──> [ Output Images & Speeds ]
```

### Stage 1: Calibration Setup

When run against a video file without a calibration file, `speedcam.py` automatically initiates Stage 1:

```bash
python3 speedcam.py path/to/video.mp4
```

1. The script extracts frame 0 as `path/to/video.jpg` and generates `path/to/video.html`.
2. Open `path/to/video.html` in any web browser.
3. Click 2 points to draw **Line 1** (first reference line across the road), and 2 points to draw **Line 2** (second reference line).
4. Enter the real-world distance between the two lines in meters.
5. Click **Done & Download TXT** to save `<video>.txt`.
6. Save or copy `<video>.txt` into the same directory as the video file.

#### Calibration File Format (`<video>.txt`)

The calibration file is a simple key-value text file:

```text
LINE1=x1,y1,x2,y2
LINE2=x1,y1,x2,y2

DISTANCE=14.3
```

- `LINE1`: Coordinates of line 1 endpoints `(x1, y1)` and `(x2, y2)` in pixel space.
- `LINE2`: Coordinates of line 2 endpoints `(x1, y1)` and `(x2, y2)` in pixel space.
- `DISTANCE`: Real-world distance between the two lines in meters.

You can also create or edit this file manually with any text editor.

---

### Stage 2: Video Analysis & Speed Estimation

Once `<video>.txt` is present in the video directory, running the same command executes Stage 2:

```bash
python3 speedcam.py path/to/video.mp4
```

During execution:
- Video frames are stabilized against frame 0 to eliminate handheld camera shake.
- Vehicle centroids are tracked across frames.
- Line crossings are detected in either direction and speed is calculated:
  $$\text{speed (km/h)} = \left(\frac{\text{distance (meters)}}{\Delta t \text{ (seconds)}}\right) \times 3.6$$
- Progress is printed in 5% increments (`5%`, `10%`, ..., `100%`).
- For each completed vehicle event, two annotated verification images are saved (one at Line 1 crossing, one at Line 2 crossing).

---

## Command-Line Options

```
usage: speedcam.py [-h] [--debug] [--output-dir OUTPUT_DIR] [--no-stabilize]
                   [--min-area MIN_AREA] [--max-distance MAX_DISTANCE]
                   video
```

| Option | Default | Description |
|---|---|---|
| `video` | *required* | Path to input video file (`.mp4`, `.avi`, `.mkv`, etc.). |
| `--output-dir <path>` | Video directory | Directory where output verification images are saved. |
| `--debug` | `False` | Enable debug mode to save single-line crossings marked as `failed` (e.g. if tracking was lost). |
| `--no-stabilize` | `False` | Disable video stabilization (use raw video frames). |
| `--min-area <int>` | *auto* | Minimum contour area in pixels (default: automatically computed proportional to line length squared, e.g. ~3000 px² at 1080p). |
| `--max-distance <float>` | `200.0` | Maximum pixel distance to associate a vehicle centroid between consecutive frames. |

### Example Commands

- **Run with custom output directory and sensitive detection:**
  ```bash
  python3 speedcam.py input.mp4 --output-dir ./results --min-area 1500
  ```

- **Run in debug mode (records partial crossings):**
  ```bash
  python3 speedcam.py input.mp4 --debug
  ```

- **Disable stabilization for tripod-mounted cameras:**
  ```bash
  python3 speedcam.py input.mp4 --no-stabilize
  ```

---

## Output Naming Convention

Output verification images are saved with standardized fixed-width filenames:

```
<video_stem>-<vehicle_seq:04d>-<timestamp:08.3f>-<speed_kmh:08.3f>.jpg
```

For example:
- `VID_20261130_090912-0001-0001.200-0045.300.jpg`
  - Vehicle sequence: `#0001`
  - Timestamp: `0001.200` seconds
  - Measured speed: `0045.300` km/h

If a vehicle crosses only one line and `--debug` is active, the file is tagged with `-failed`:
- `VID_20261130_090912-0002-0002.400-failed.jpg`

---

## Running Tests

Run the automated test suite using `pytest`:

```bash
pytest
# Or using the virtual environment:
# .venv/bin/pytest
```
