"""
face_filters_demo.py
Live webcam face filters using MediaPipe Face Mesh + OpenCV.
Press:
  q   -> quit
  1   -> toggle enlarge eyes
  2   -> toggle enlarge mouth
  3   -> toggle big face (scale face)
  4   -> toggle color tint
  5   -> toggle landmark overlay
"""

import cv2
import mediapipe as mp
import numpy as np
import time

mp_face = mp.solutions.face_mesh

# Useful landmark indices from the MediaPipe FaceMesh:
# eyes (left/right): use clusters around eye landmarks
LEFT_EYE_IDX = [33, 246, 161, 160, 159, 158, 157, 173]
RIGHT_EYE_IDX = [362, 398, 384, 385, 386, 387, 388, 466]
# mouth cluster
MOUTH_IDX = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
# full face outline
FACE_OVAL_IDX = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172]

# ----- utility helpers -----
def landmarks_to_np(landmarks, shape):
    """Convert normalized landmarks to pixel coordinates"""
    h, w = shape[:2]
    pts = []
    for lm in landmarks:
        pts.append((int(lm.x * w), int(lm.y * h)))
    return np.array(pts, dtype=np.int32)

def bounding_rect_of_idxs(pts, idxs, padding=10):
    sel = pts[idxs]
    x, y, w, h = cv2.boundingRect(sel)
    x = max(0, x - padding); y = max(0, y - padding)
    return x, y, w + 2*padding, h + 2*padding

def apply_enlarge_region(frame, region_rect, scale=1.4):
    """
    Take region rect (x,y,w,h), scale it by scale factor, and blend back.
    This is a simple resize + alpha blend approach.
    """
    x, y, w, h = region_rect
    if w <= 0 or h <= 0:
        return frame
    roi = frame[y:y+h, x:x+w].copy()
    # Resize (enlarge) ROI
    new_w, new_h = int(w * scale), int(h * scale)
    enlarged = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # compute center to paste
    cx = x + w//2
    cy = y + h//2
    px = max(0, cx - new_w//2)
    py = max(0, cy - new_h//2)
    # clip to frame
    px2 = min(frame.shape[1], px + new_w)
    py2 = min(frame.shape[0], py + new_h)
    ex = px2 - px
    ey = py2 - py
    if ex <= 0 or ey <= 0:
        return frame

    # Create mask from enlarged region (simple rectangle mask with feather)
    mask = 255 * np.ones((ey, ex), dtype=np.uint8)
    # feather edges
    mask = cv2.GaussianBlur(mask, (21, 21), 0)

    # Blend
    enlarged_crop = enlarged[0:ey, 0:ex]
    roi_target = frame[py:py2, px:px2]
    alpha = (mask.astype(float) / 255.0)[:, :, None]
    blended = (alpha * enlarged_crop + (1 - alpha) * roi_target).astype(np.uint8)
    frame[py:py2, px:px2] = blended
    return frame

# New: polygon-based enlarge for more natural shapes (eyes, mouth, face)
def apply_enlarge_polygon(frame, poly_pts, scale=1.4, feather=21):
    """Enlarge the region defined by polygon points and blend it back smoothly."""
    poly = np.array(poly_pts, dtype=np.int32)
    x, y, w, h = cv2.boundingRect(poly)
    if w <= 0 or h <= 0:
        return frame
    roi = frame[y:y+h, x:x+w].copy()
    poly_local = poly - [x, y]

    # create mask for polygon
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly_local], 255)

    # crop tight bbox of mask to reduce work
    sx, sy, sw, sh = cv2.boundingRect(poly_local)
    if sw == 0 or sh == 0:
        return frame
    sub_roi = roi[sy:sy+sh, sx:sx+sw]
    sub_mask = mask[sy:sy+sh, sx:sx+sw]

    # enlarge sub region
    new_w, new_h = int(sw * scale), int(sh * scale)
    enlarged = cv2.resize(sub_roi, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    enlarged_mask = cv2.resize(sub_mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # determine paste location centered on original sub region
    cx = x + sx + sw//2
    cy = y + sy + sh//2
    px = max(0, cx - new_w//2)
    py = max(0, cy - new_h//2)
    px2 = min(frame.shape[1], px + new_w)
    py2 = min(frame.shape[0], py + new_h)
    ex = px2 - px
    ey = py2 - py
    if ex <= 0 or ey <= 0:
        return frame

    enlarged_crop = enlarged[0:ey, 0:ex]
    enlarged_mask_crop = enlarged_mask[0:ey, 0:ex]
    # smooth mask
    alpha = (enlarged_mask_crop.astype(float) / 255.0)
    alpha = cv2.GaussianBlur(alpha, (feather|1, feather|1), 0)
    alpha = alpha[:, :, None]

    target = frame[py:py2, px:px2]
    blended = (alpha * enlarged_crop + (1 - alpha) * target).astype(np.uint8)
    frame[py:py2, px:px2] = blended
    return frame

# New: ellipse-based enlarge for nose
def apply_enlarge_ellipse(frame, center, size, scale=1.3, feather=21):
    """Enlarge an elliptical region centered at `center` with `size`=(w,h)."""
    cx, cy = int(center[0]), int(center[1])
    w, h = int(size[0]//2), int(size[1]//2)
    x = max(0, cx - w); y = max(0, cy - h)
    x2 = min(frame.shape[1], cx + w); y2 = min(frame.shape[0], cy + h)
    if x >= x2 or y >= y2:
        return frame
    roi = frame[y:y2, x:x2].copy()
    rw, rh = roi.shape[1], roi.shape[0]

    # mask ellipse in local coords
    mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.ellipse(mask, (rw//2, rh//2), (rw//2, rh//2), 0, 0, 360, 255, -1)

    # crop tight bbox of mask
    sx, sy, sw, sh = cv2.boundingRect(mask)
    sub_roi = roi[sy:sy+sh, sx:sx+sw]
    sub_mask = mask[sy:sy+sh, sx:sx+sw]

    # enlarge
    new_w, new_h = int(sw * scale), int(sh * scale)
    enlarged = cv2.resize(sub_roi, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    enlarged_mask = cv2.resize(sub_mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # paste
    px = max(0, cx - new_w//2)
    py = max(0, cy - new_h//2)
    px2 = min(frame.shape[1], px + new_w)
    py2 = min(frame.shape[0], py + new_h)
    ex = px2 - px; ey = py2 - py
    if ex <= 0 or ey <= 0:
        return frame

    enlarged_crop = enlarged[0:ey, 0:ex]
    enlarged_mask_crop = enlarged_mask[0:ey, 0:ex]
    alpha = (enlarged_mask_crop.astype(float) / 255.0)
    alpha = cv2.GaussianBlur(alpha, (feather|1, feather|1), 0)
    alpha = alpha[:, :, None]

    target = frame[py:py2, px:px2]
    blended = (alpha * enlarged_crop + (1 - alpha) * target).astype(np.uint8)
    frame[py:py2, px:px2] = blended
    return frame

# New: tint using polygon (face oval) rather than rectangle
def apply_color_tint_polygon(frame, poly_pts, tint_bgr=(0, 100, 200), alpha=0.25):
    poly = np.array(poly_pts, dtype=np.int32)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [poly], tint_bgr)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame

# New: simple skin smoothing within face polygon
def apply_skin_smooth(frame, poly_pts, ksize=15, sigma_color=75, sigma_space=75):
    poly = np.array(poly_pts, dtype=np.int32)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    smoothed = cv2.bilateralFilter(frame, ksize, sigma_color, sigma_space)
    alpha = (mask.astype(float) / 255.0)[:, :, None]
    frame = (alpha * smoothed + (1 - alpha) * frame).astype(np.uint8)
    return frame

# ----- main -----
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    # Toggle flags for each filter
    do_eyes = True
    do_mouth = True
    do_bigface = False
    do_tint = False
    show_landmarks = True

    with mp_face.FaceMesh(static_image_mode=False,
                          max_num_faces=1,
                          refine_landmarks=True,
                          min_detection_confidence=0.5,
                          min_tracking_confidence=0.5) as face_mesh:

        prev_time = time.time()
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)  # mirror for nicer demo
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = face_mesh.process(rgb)

            if res.multi_face_landmarks:
                face_landmarks = res.multi_face_landmarks[0].landmark
                pts = landmarks_to_np(face_landmarks, frame.shape)

                # ------------- FILTER APPLICATION POINTS -------------
                # 1) Enlarge eyes filter -> WHERE: apply_enlarge_region() for each eye
                if do_eyes:
                    # left eye rect
                    left_rect = bounding_rect_of_idxs(pts, LEFT_EYE_IDX, padding=8)
                    right_rect = bounding_rect_of_idxs(pts, RIGHT_EYE_IDX, padding=8)
                    # apply enlargement (tweak scale for fun)
                    frame = apply_enlarge_region(frame, left_rect, scale=1.5)
                    frame = apply_enlarge_region(frame, right_rect, scale=1.5)

                # 2) Enlarge mouth filter -> WHERE: apply_enlarge_region() on mouth rect
                if do_mouth:
                    mouth_rect = bounding_rect_of_idxs(pts, MOUTH_IDX, padding=10)
                    frame = apply_enlarge_region(frame, mouth_rect, scale=1.6)

                # 3) Big face filter -> WHERE: same function on face oval
                if do_bigface:
                    face_rect = bounding_rect_of_idxs(pts, FACE_OVAL_IDX, padding=20)
                    frame = apply_enlarge_region(frame, face_rect, scale=1.2)

                # 4) Color tint -> WHERE: apply_color_tint() on face rect
                if do_tint:
                    face_poly = pts[FACE_OVAL_IDX]
                    frame = apply_color_tint_polygon(frame, face_poly, tint_bgr=(50, 0, 200), alpha=0.20)

                # Draw landmarks / guides so kids see where things are applied
                if show_landmarks:
                    # draw dots for selected landmarks
                    for idx in LEFT_EYE_IDX + RIGHT_EYE_IDX + MOUTH_IDX:
                        (x, y) = tuple(pts[idx])
                        cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

                    # draw bounding boxes for the regions (for clarity)
                    l = bounding_rect_of_idxs(pts, LEFT_EYE_IDX, padding=8)
                    r = bounding_rect_of_idxs(pts, RIGHT_EYE_IDX, padding=8)
                    m = bounding_rect_of_idxs(pts, MOUTH_IDX, padding=10)
                    f = bounding_rect_of_idxs(pts, FACE_OVAL_IDX, padding=20)
                    cv2.rectangle(frame, (l[0], l[1]), (l[0]+l[2], l[1]+l[3]), (0,255,0), 1)
                    cv2.rectangle(frame, (r[0], r[1]), (r[0]+r[2], r[1]+r[3]), (0,255,0), 1)
                    cv2.rectangle(frame, (m[0], m[1]), (m[0]+m[2], m[1]+m[3]), (255,0,0), 1)
                    cv2.rectangle(frame, (f[0], f[1]), (f[0]+f[2], f[1]+f[3]), (0,0,255), 1)

            # show FPS
            now = time.time()
            fps = 1.0 / (now - prev_time) if now != prev_time else 0
            prev_time = now
            cv2.putText(frame, f'FPS: {int(fps)}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240,240,240), 2)

            # show controls overlay
            ctrl_text = "[1]Eyes [2]Mouth [3]BigFace [4]Tint [5]Landmarks  q:quit"
            cv2.putText(frame, ctrl_text, (10, frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

            cv2.imshow("Face Filters Demo", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('1'):
                do_eyes = not do_eyes
            elif key == ord('2'):
                do_mouth = not do_mouth
            elif key == ord('3'):
                do_bigface = not do_bigface
            elif key == ord('4'):
                do_tint = not do_tint
            elif key == ord('5'):
                show_landmarks = not show_landmarks

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
