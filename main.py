"""
Interactive Face Filter — Entry point.

Run this file to start the application:
    python main.py
"""

from face_filters_2 import InteractiveFaceFilter


if __name__ == "__main__":
    print("=" * 60)
    print("  INTERACTIVE FACE FILTER & STICKERS")
    print("=" * 60)
    app = InteractiveFaceFilter()
    app.run()
