# Interactive Face Filter

A fun, real-time face filter application that uses your webcam to apply various visual effects and stickers to your face. Built with Python, OpenCV, and MediaPipe.

## Features

### Face Filters
- Big Face
- Big Eyes
- Big Mouth
- Big Nose
- Rainbow Face
- Cartoon Colors
- Alien Eyes

### Stickers
- Sunglasses
- Hat
- Mustache
- Nose
- Ears
- Blush

## How to Run (Docker)

Build and start the app (proxy + backend):

```bash
docker compose up --build -d

# then open http://localhost:8000
```

Development notes:
- Frontend: `frontend/`
- Stickers: `frontend/stickers/` (SVG/PNG supported)
- Backend: `backend/` (FastAPI)

To build and push the image:

```bash
./build-and-publish.sh <your-repo>:tag
```
