# Interactive Face Filter

A real-time face filter and sticker application powered by your webcam. Apply fun distortion effects and overlay stickers on your face using MediaPipe face landmark detection.

Built with Python, OpenCV, and MediaPipe.

---

## Features

### Face Filters
Press a number key to toggle a filter on/off. Press the same key again to turn it off.

| Key | Filter | Description |
|-----|--------|-------------|
| `1` | Big Face | Magnifies the entire face |
| `2` | Big Eyes | Enlarges both eyes |
| `3` | Big Mouth | Widens the mouth region |
| `4` | Big Nose | Enlarges the nose |
| `5` | Rainbow Face | Applies a rainbow color gradient over the face |
| `6` | Cartoon Colors | Posterizes and boosts saturation for a cartoon look |
| `7` | Alien Eyes | Big glowing green eyes |

### Stickers
Press a letter key to toggle a sticker on/off. Stickers can be combined with filters.

| Key | Sticker |
|-----|---------|
| `S` | Sunglasses |
| `H` | Hat |
| `M` | Mustache |
| `N` | Clown nose |
| `E` | Bunny ears |
| `B` | Blush |

### Other Controls

| Key | Action |
|-----|--------|
| `SPACE` | Save a photo to the project directory |
| `Q` | Quit the application |

---

## Requirements

- Python 3.8 or higher
- A webcam

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/FaceFilter.git
   cd FaceFilter
   ```

2. **(Recommended) Create a virtual environment:**
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

```bash
python main.py
```

The application opens your webcam in a resizable window. The control panel at the bottom of the window shows all available keys and the currently active filter/stickers.

Saved photos are written to the project directory as `filtered_photo_<timestamp>.jpg`.

---

## Custom Sticker Images

Place PNG images with transparency (RGBA) in the `stickers/` folder to replace the built-in digital stickers:

| Filename | Replaces |
|----------|----------|
| `sunglasses.png` | Sunglasses sticker |
| `hat.png` | Hat sticker |
| `mustache.png` | Mustache sticker |
| `nose.png` | Clown nose sticker |
| `crown.png` | Fallback for hat |
| `glasses.png` | Fallback for sunglasses |

If an image file is not found, a digital fallback is rendered automatically.

---

## Project Structure

```
FaceFilter/
├── main.py               # Entry point — run this to start the app
├── face_filters_2.py     # Core application (filters, stickers, main loop)
├── face_filters_demo.py  # Prototype / experimental version
├── stickers/             # Optional PNG sticker assets (place images here)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Troubleshooting

**Camera does not open:**
- Make sure no other application is using the webcam.
- If you have multiple cameras, edit `face_filters_2.py` line 733 and change `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`.

**Face is not detected:**
- Ensure good, even lighting on your face.
- Face the camera directly.
- Verify MediaPipe installed correctly: `pip install mediapipe`.

**Filters feel slow / low FPS:**
- Close other applications to free up CPU.
- The Big Face and Big Eyes filters are the most compute-intensive.

**Sticker images not loading:**
- Make sure the files are in the `stickers/` folder (not a subfolder).
- Images must be PNG format with an alpha channel (RGBA).

---

## License

MIT License — see [LICENSE](LICENSE) for details.
