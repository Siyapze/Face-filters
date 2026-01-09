import cv2
import mediapipe as mp
import numpy as np
import os
import time


class InteractiveFaceFilter:
    def __init__(self):
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # =====================================================
        # STICKER TOGGLES - Kids can turn these ON/OFF!
        # =====================================================
        self.stickers_active = {
            'sunglasses': False,  # Press 'S' to toggle
            'hat': False,  # Press 'H' to toggle
            'mustache': False,  # Press 'M' to toggle
            'nose': False,  # Press 'N' to toggle
            'ears': False,  # Press 'E' to toggle
            'blush': False,  # Press 'B' to toggle
        }

        self.filter_mode = 0
        self.filter_names = {
            0: 'None',
            1: 'Big Face',
            2: 'Big Eyes',
            3: 'Big Mouth',
            4: 'Big Nose',
            5: 'Rainbow Face',
            6: 'Cartoon Colors',
            7: 'Alien Eyes'
        }
        self.sticker_images = {}
        # Load any available sticker image files from the `stickers/` folder.
        # Files expected (from user): crown.png, glasses.png, hat.png, mustache.png, nose.png, sunglasses.png
        self.load_stickers()

    def load_stickers(self):
        """Load sticker images from the `stickers` folder into `self.sticker_images`.

        The user provided these images: `crown.png`, `glasses.png`, `hat.png`,
        `mustache.png`, `nose.png`, `sunglasses.png`. We attempt to load them
        and keep the app's existing digital fallbacks if any are missing.
        """
        sticker_folder = "stickers"
        mapping = {
            'sunglasses': 'sunglasses.png',
            'hat': 'hat.png',
            'mustache': 'mustache.png',
            'nose': 'nose.png',
            'crown': 'crown.png',
            'glasses': 'glasses.png'
        }

        for key, filename in mapping.items():
            filepath = os.path.join(sticker_folder, filename)
            if os.path.exists(filepath):
                img = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
                if img is not None:
                    self.sticker_images[key] = img
                    print(f"✅ Loaded sticker: {key} ({filename})")
                else:
                    print(f"⚠️  Found {filename} but failed to read it as an image.")
            else:
                print(f"⚠️  Sticker not found: {filename}")

    def apply_nose_sticker(self, frame, landmarks, img_height, img_width):
        """
        🔴 STICKER #4: Funny nose (clown nose, pig nose, etc.)
        How it works: Places sticker on nose tip
        """
        if 'nose' in self.sticker_images:
            sticker = self.sticker_images['nose']

            # Get nose tip
            nose_tip = landmarks[4]
            nose_x = int(nose_tip.x * img_width)
            nose_y = int(nose_tip.y * img_height)

            # Size based on face - CHANGE THIS for nose size!
            sticker_size = int(img_width * 0.08)

            sticker_resized = cv2.resize(sticker, (sticker_size, sticker_size))

            frame = self.overlay_transparent(frame, sticker_resized, nose_x, nose_y)
        else:
            # Create digital clown nose
            frame = self.create_digital_nose(frame, landmarks, img_height, img_width)

        return frame

    def apply_ears_sticker(self, frame, landmarks, img_height, img_width):
        """
        🐰 STICKER #5: Bunny/animal ears on sides
        How it works: Places ears on both sides of head
        """
        if 'ears' in self.sticker_images:
            sticker = self.sticker_images['ears']

            # Get head side positions
            left_head = landmarks[234]
            right_head = landmarks[454]
            top_head = landmarks[10]

            left_x = int(left_head.x * img_width)
            left_y = int(top_head.y * img_height)
            right_x = int(right_head.x * img_width)
            right_y = int(top_head.y * img_height)

            # Calculate ear size - CHANGE THIS!
            ear_height = int(img_height * 0.25)
            ear_width = int(ear_height * 0.5)

            sticker_resized = cv2.resize(sticker, (ear_width, ear_height))

            # Apply to both sides
            frame = self.overlay_transparent(frame, sticker_resized, left_x - ear_width // 2, left_y)
            frame = self.overlay_transparent(frame, cv2.flip(sticker_resized, 1),
                                             right_x - ear_width // 2, right_y)
        else:
            # Create digital bunny ears
            frame = self.create_digital_ears(frame, landmarks, img_height, img_width)

        return frame

    def apply_blush_sticker(self, frame, landmarks, img_height, img_width):
        """
        😊 STICKER #6: Cute blush on cheeks
        How it works: Adds pink circles on cheeks
        """
        # Get cheek positions
        left_cheek = landmarks[205]
        right_cheek = landmarks[425]

        left_x = int(left_cheek.x * img_width)
        left_y = int(left_cheek.y * img_height)
        right_x = int(right_cheek.x * img_width)
        right_y = int(right_cheek.y * img_height)

        # Create blush overlay
        overlay = frame.copy()
        blush_color = (180, 100, 225)  # Pink color (B, G, R) - CHANGE THIS!
        blush_radius = int(img_width * 0.04)  # CHANGE THIS for blush size!

        # Draw semi-transparent circles
        cv2.circle(overlay, (left_x, left_y), blush_radius, blush_color, -1)
        cv2.circle(overlay, (right_x, right_y), blush_radius, blush_color, -1)

        # Blend with original (transparency effect)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.25, 0)  # CHANGE 0.3 for more/less blush!

        return frame

    def apply_sunglasses_sticker(self, frame, landmarks, img_height, img_width):
        # Prefer `sunglasses`, fallback to `glasses` if present
        sticker = None
        if 'sunglasses' in self.sticker_images:
            sticker = self.sticker_images['sunglasses']
        elif 'glasses' in self.sticker_images:
            sticker = self.sticker_images['glasses']

        if sticker is not None:
            left_eye = landmarks[33]
            right_eye = landmarks[263]
            left_x = int(left_eye.x * img_width)
            right_x = int(right_eye.x * img_width)
            center_x = (left_x + right_x) // 2
            center_y = int((left_eye.y + right_eye.y) / 2 * img_height)
            eye_width = abs(right_x - left_x)
            sticker_width = int(eye_width * 1.5)
            sticker_height = int(sticker_width * 0.4)
            sticker_resized = cv2.resize(sticker, (sticker_width, sticker_height))
            frame = self.overlay_transparent(frame, sticker_resized, center_x, center_y)
        else:
            frame = self.create_digital_sunglasses(frame, landmarks, img_height, img_width)
        return frame

    def apply_hat_sticker(self, frame, landmarks, img_height, img_width):
        # Prefer `hat`, fallback to `crown` if present
        sticker = None
        if 'hat' in self.sticker_images:
            sticker = self.sticker_images['hat']
        elif 'crown' in self.sticker_images:
            sticker = self.sticker_images['crown']

        if sticker is not None:
            forehead = landmarks[10]
            forehead_x = int(forehead.x * img_width)
            forehead_y = int(forehead.y * img_height)
            face_width = int(abs(landmarks[454].x - landmarks[234].x) * img_width)
            sticker_width = int(face_width * 1.2)
            sticker_height = int(sticker_width * 0.8)
            sticker_resized = cv2.resize(sticker, (sticker_width, sticker_height))
            hat_x = forehead_x
            hat_y = forehead_y - sticker_height // 2
            frame = self.overlay_transparent(frame, sticker_resized, hat_x, hat_y)
        else:
            frame = self.create_digital_hat(frame, landmarks, img_height, img_width)
        return frame

    def apply_mustache_sticker(self, frame, landmarks, img_height, img_width):
        if 'mustache' in self.sticker_images:
            sticker = self.sticker_images['mustache']
            nose_bottom = landmarks[2]
            mustache_x = int(nose_bottom.x * img_width)
            mustache_y = int(nose_bottom.y * img_height) + 10
            mouth_left = landmarks[61]
            mouth_right = landmarks[291]
            mouth_width = int(abs(mouth_right.x - mouth_left.x) * img_width)
            sticker_width = int(mouth_width * 1.8)
            sticker_height = int(sticker_width * 0.4)
            sticker_resized = cv2.resize(sticker, (sticker_width, sticker_height))
            frame = self.overlay_transparent(frame, sticker_resized, mustache_x, mustache_y)
        else:
            frame = self.create_digital_mustache(frame, landmarks, img_height, img_width)
        return frame

    # =====================================================
    # DIGITAL STICKER CREATORS (if no image files)
    # =====================================================

    def create_digital_sunglasses(self, frame, landmarks, img_height, img_width):
        """Creates simple digital sunglasses using shapes"""
        left_eye = landmarks[33]
        right_eye = landmarks[263]

        left_x = int(left_eye.x * img_width)
        left_y = int(left_eye.y * img_height)
        right_x = int(right_eye.x * img_width)
        right_y = int(right_eye.y * img_height)

        overlay = frame.copy()

        # Draw dark lens ovals
        lens_width = int(abs(right_x - left_x) * 0.6)
        lens_height = int(lens_width * 0.6)

        cv2.ellipse(overlay, (left_x, left_y), (lens_width, lens_height),
                    0, 0, 360, (20, 20, 20), -1)
        cv2.ellipse(overlay, (right_x, right_y), (lens_width, lens_height),
                    0, 0, 360, (20, 20, 20), -1)

        # Draw bridge
        cv2.line(overlay, (left_x + lens_width // 2, left_y),
                 (right_x - lens_width // 2, right_y), (20, 20, 20), 8)

        # Draw frames
        cv2.ellipse(overlay, (left_x, left_y), (lens_width, lens_height),
                    0, 0, 360, (0, 0, 0), 3)
        cv2.ellipse(overlay, (right_x, right_y), (lens_width, lens_height),
                    0, 0, 360, (0, 0, 0), 3)

        frame = cv2.addWeighted(frame, 0.3, overlay, 0.7, 0)
        return frame

    def create_digital_hat(self, frame, landmarks, img_height, img_width):
        """Creates simple digital top hat"""
        forehead = landmarks[10]
        left_face = landmarks[234]
        right_face = landmarks[454]

        forehead_x = int(forehead.x * img_width)
        forehead_y = int(forehead.y * img_height)
        face_width = int(abs(right_face.x - left_face.x) * img_width)

        # Hat dimensions
        hat_width = int(face_width * 1.2)
        hat_height = int(hat_width * 0.8)
        brim_height = int(hat_height * 0.2)

        overlay = frame.copy()
        hat_color = (50, 50, 50)  # Dark gray

        # Draw hat crown (rectangle)
        crown_top = forehead_y - hat_height
        crown_bottom = forehead_y - brim_height
        crown_left = forehead_x - hat_width // 3
        crown_right = forehead_x + hat_width // 3
        cv2.rectangle(overlay, (crown_left, crown_top), (crown_right, crown_bottom),
                      hat_color, -1)

        # Draw brim (ellipse)
        brim_center_y = crown_bottom
        cv2.ellipse(overlay, (forehead_x, brim_center_y),
                    (hat_width // 2, brim_height), 0, 0, 360, hat_color, -1)

        # Add shine/highlight
        cv2.ellipse(overlay, (forehead_x, crown_top + hat_height // 4),
                    (hat_width // 6, hat_height // 8), 0, 0, 360, (100, 100, 100), -1)

        frame = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)
        return frame

    def create_digital_mustache(self, frame, landmarks, img_height, img_width):
        """Creates simple digital mustache"""
        nose_bottom = landmarks[2]
        mouth_left = landmarks[61]
        mouth_right = landmarks[291]

        center_x = int(nose_bottom.x * img_width)
        center_y = int(nose_bottom.y * img_height) + 15
        width = int(abs(mouth_right.x - mouth_left.x) * img_width * 0.9)

        overlay = frame.copy()
        mustache_color = (20, 20, 20)  # Dark color

        # Draw two curved parts of mustache
        # Left side
        left_points = np.array([
            [center_x, center_y],
            [center_x - width // 4, center_y + 10],
            [center_x - width // 2, center_y + 5],
            [center_x - width // 2 - 10, center_y - 5]
        ], np.int32)

        # Right side
        right_points = np.array([
            [center_x, center_y],
            [center_x + width // 4, center_y + 10],
            [center_x + width // 2, center_y + 5],
            [center_x + width // 2 + 10, center_y - 5]
        ], np.int32)

        cv2.fillPoly(overlay, [left_points], mustache_color)
        cv2.fillPoly(overlay, [right_points], mustache_color)

        frame = cv2.addWeighted(frame, 0.5, overlay, 0.5, 0)
        return frame

    def create_digital_nose(self, frame, landmarks, img_height, img_width):
        """Creates digital clown nose"""
        nose_tip = landmarks[4]
        nose_x = int(nose_tip.x * img_width)
        nose_y = int(nose_tip.y * img_height)

        overlay = frame.copy()
        nose_radius = int(img_width * 0.04)
        nose_color = (0, 0, 255)  # Red

        # Draw red circle
        cv2.circle(overlay, (nose_x, nose_y), nose_radius, nose_color, -1)

        # Add shine
        shine_x = nose_x - nose_radius // 3
        shine_y = nose_y - nose_radius // 3
        cv2.circle(overlay, (shine_x, shine_y), nose_radius // 3, (100, 100, 255), -1)

        frame = cv2.addWeighted(frame, 0.4, overlay, 0.6, 0)
        return frame

    def create_digital_ears(self, frame, landmarks, img_height, img_width):
        """Creates digital bunny ears"""
        left_head = landmarks[234]
        right_head = landmarks[454]
        top_head = landmarks[10]

        left_x = int(left_head.x * img_width)
        right_x = int(right_head.x * img_width)
        top_y = int(top_head.y * img_height)

        overlay = frame.copy()
        ear_color = (200, 150, 255)  # Pink
        ear_inner_color = (255, 200, 255)  # Lighter pink

        ear_height = int(img_height * 0.2)
        ear_width = int(ear_height * 0.4)

        # Left ear
        left_ear_points = np.array([
            [left_x, top_y],
            [left_x - ear_width // 2, top_y - ear_height // 2],
            [left_x, top_y - ear_height],
            [left_x + ear_width // 2, top_y - ear_height // 2]
        ], np.int32)

        # Right ear
        right_ear_points = np.array([
            [right_x, top_y],
            [right_x - ear_width // 2, top_y - ear_height // 2],
            [right_x, top_y - ear_height],
            [right_x + ear_width // 2, top_y - ear_height // 2]
        ], np.int32)

        # Draw ears
        cv2.fillPoly(overlay, [left_ear_points], ear_color)
        cv2.fillPoly(overlay, [right_ear_points], ear_color)

        # Inner ear details
        left_inner = np.array([
            [left_x, top_y - ear_height // 4],
            [left_x - ear_width // 4, top_y - ear_height // 2],
            [left_x, top_y - ear_height * 3 // 4],
            [left_x + ear_width // 4, top_y - ear_height // 2]
        ], np.int32)

        right_inner = np.array([
            [right_x, top_y - ear_height // 4],
            [right_x - ear_width // 4, top_y - ear_height // 2],
            [right_x, top_y - ear_height * 3 // 4],
            [right_x + ear_width // 4, top_y - ear_height // 2]
        ], np.int32)

        cv2.fillPoly(overlay, [left_inner], ear_inner_color)
        cv2.fillPoly(overlay, [right_inner], ear_inner_color)

        frame = cv2.addWeighted(frame, 0.5, overlay, 0.5, 0)
        return frame

    # =====================================================
    # HELPER FUNCTIONS
    # =====================================================

    def overlay_transparent(self, background, overlay, x, y):
        """Overlay a transparent PNG image onto background"""
        # Calculate overlay position
        x = x - overlay.shape[1] // 2
        y = y - overlay.shape[0] // 2

        h, w = overlay.shape[:2]

        # Check boundaries
        if x >= background.shape[1] or y >= background.shape[0] or x + w < 0 or y + h < 0:
            return background

        # Crop overlay if it goes outside background
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(background.shape[1], x + w)
        y2 = min(background.shape[0], y + h)

        overlay_x1 = max(0, -x)
        overlay_y1 = max(0, -y)
        overlay_x2 = overlay_x1 + (x2 - x1)
        overlay_y2 = overlay_y1 + (y2 - y1)

        if overlay.shape[2] == 4:  # Has alpha channel
            overlay_crop = overlay[overlay_y1:overlay_y2, overlay_x1:overlay_x2]
            background_crop = background[y1:y2, x1:x2]

            alpha = overlay_crop[:, :, 3] / 255.0
            alpha = np.dstack([alpha] * 3)

            blended = (overlay_crop[:, :, :3] * alpha +
                       background_crop * (1 - alpha)).astype(np.uint8)

            background[y1:y2, x1:x2] = blended
        else:
            background[y1:y2, x1:x2] = overlay[overlay_y1:overlay_y2, overlay_x1:overlay_x2]

        return background

    def rotate_image(self, image, angle):
        """Rotate image by given angle"""
        h, w = image.shape[:2]
        center = (w // 2, h // 2)

        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        cos = np.abs(rotation_matrix[0, 0])
        sin = np.abs(rotation_matrix[0, 1])

        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))

        rotation_matrix[0, 2] += (new_w / 2) - center[0]
        rotation_matrix[1, 2] += (new_h / 2) - center[1]

        if image.shape[2] == 4:
            rotated = cv2.warpAffine(image, rotation_matrix, (new_w, new_h),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(0, 0, 0, 0))
        else:
            rotated = cv2.warpAffine(image, rotation_matrix, (new_w, new_h))

        return rotated

    # =====================================================
    # FACE FILTER FUNCTIONS (from previous code)
    # =====================================================

    def get_face_oval_points(self, landmarks, img_width, img_height):
        """Get points that outline the face"""
        face_oval_indices = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
        points = []
        for idx in face_oval_indices:
            x = int(landmarks[idx].x * img_width)
            y = int(landmarks[idx].y * img_height)
            points.append([x, y])
        return np.array(points, dtype=np.int32)

    def apply_bulge_effect(self, frame, center_x, center_y, radius, strength, mask=None):
        """Helper function: Creates a bulge/magnification effect"""
        h, w = frame.shape[:2]
        result = frame.copy()

        y_coords, x_coords = np.mgrid[0:h, 0:w]

        dx = x_coords - center_x
        dy = y_coords - center_y
        distance = np.sqrt(dx ** 2 + dy ** 2)

        affected = distance < radius

        factor = 1.0 - (distance[affected] / radius) ** 2
        displacement = strength * radius * factor

        angle = np.arctan2(dy[affected], dx[affected])
        new_distance = distance[affected] - displacement

        new_x = (center_x + new_distance * np.cos(angle)).astype(np.int32)
        new_y = (center_y + new_distance * np.sin(angle)).astype(np.int32)

        valid = (new_x >= 0) & (new_x < w) & (new_y >= 0) & (new_y < h)

        affected_indices = np.where(affected)
        valid_indices = np.where(valid)[0]

        y_old = affected_indices[0][valid_indices]
        x_old = affected_indices[1][valid_indices]
        y_new = new_y[valid_indices]
        x_new = new_x[valid_indices]

        if mask is not None:
            mask_valid = mask[y_old, x_old] > 0
            y_old = y_old[mask_valid]
            x_old = x_old[mask_valid]
            y_new = y_new[mask_valid]
            x_new = x_new[mask_valid]

        result[y_old, x_old] = frame[y_new, x_new]

        return result

    def apply_big_face_filter(self, frame, landmarks, img_height, img_width):
        """Makes the whole face bigger"""
        face_points = self.get_face_oval_points(landmarks, img_width, img_height)
        center_x = np.mean(face_points[:, 0])
        center_y = np.mean(face_points[:, 1])

        mask = np.zeros((img_height, img_width), dtype=np.uint8)
        cv2.fillPoly(mask, [face_points], 255)

        strength = 0.5
        radius = int(max(img_width, img_height) * 0.4)

        result = self.apply_bulge_effect(frame, int(center_x), int(center_y), radius, strength, mask)
        return result

    def apply_big_eyes_filter(self, frame, landmarks, img_height, img_width):
        """Makes eyes HUGE"""
        left_eye_x = int(landmarks[468].x * img_width)
        left_eye_y = int(landmarks[468].y * img_height)
        right_eye_x = int(landmarks[473].x * img_width)
        right_eye_y = int(landmarks[473].y * img_height)

        eye_radius = 50
        strength = 0.6

        frame = self.apply_bulge_effect(frame, left_eye_x, left_eye_y, eye_radius, strength)
        frame = self.apply_bulge_effect(frame, right_eye_x, right_eye_y, eye_radius, strength)

        return frame

    def apply_big_mouth_filter(self, frame, landmarks, img_height, img_width):
        """Makes mouth super wide"""
        mouth_top = landmarks[13]
        mouth_bottom = landmarks[14]
        mouth_left = landmarks[61]
        mouth_right = landmarks[291]

        mouth_x = int((mouth_left.x + mouth_right.x) / 2 * img_width)
        mouth_y = int((mouth_top.y + mouth_bottom.y) / 2 * img_height)

        radius = 80
        strength = 0.55

        frame = self.apply_bulge_effect(frame, mouth_x, mouth_y, radius, strength)

        return frame

    def apply_big_nose_filter(self, frame, landmarks, img_height, img_width):
        """Makes nose big like Pinocchio"""
        nose_x = int(landmarks[4].x * img_width)
        nose_y = int(landmarks[4].y * img_height)

        radius = 40
        strength = 0.5

        frame = self.apply_bulge_effect(frame, nose_x, nose_y, radius, strength)

        return frame

    def apply_rainbow_face_filter(self, frame, landmarks, img_height, img_width):
        """Rainbow colored face"""
        face_points = self.get_face_oval_points(landmarks, img_width, img_height)

        mask = np.zeros((img_height, img_width), dtype=np.uint8)
        cv2.fillPoly(mask, [face_points], 255)

        rainbow = np.zeros_like(frame)
        for i in range(img_height):
            hue = int((i / img_height) * 180)
            color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
            rainbow[i, :] = color

        face_only = cv2.bitwise_and(rainbow, rainbow, mask=mask)
        frame_masked = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
        result = cv2.addWeighted(frame_masked, 1.0, face_only, 0.4, 0)

        return result

    def apply_cartoon_colors_filter(self, frame, landmarks, img_height, img_width):
        """Cartoon-style bright colors"""
        face_points = self.get_face_oval_points(landmarks, img_width, img_height)
        mask = np.zeros((img_height, img_width), dtype=np.uint8)
        cv2.fillPoly(mask, [face_points], 255)

        color_levels = 8
        cartoon_face = (frame // (256 // color_levels)) * (256 // color_levels)

        hsv = cv2.cvtColor(cartoon_face, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.5, 0, 255)
        cartoon_face = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        face_only = cv2.bitwise_and(cartoon_face, cartoon_face, mask=mask)
        frame_masked = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
        result = cv2.add(frame_masked, face_only)

        return result

    def apply_alien_eyes_filter(self, frame, landmarks, img_height, img_width):
        """Alien eyes (green and glowing)"""
        frame = self.apply_big_eyes_filter(frame, landmarks, img_height, img_width)

        left_eye_x = int(landmarks[468].x * img_width)
        left_eye_y = int(landmarks[468].y * img_height)
        right_eye_x = int(landmarks[473].x * img_width)
        right_eye_y = int(landmarks[473].y * img_height)

        overlay = frame.copy()
        glow_color = (0, 255, 0)
        glow_radius = 45

        cv2.circle(overlay, (left_eye_x, left_eye_y), glow_radius, glow_color, -1)
        cv2.circle(overlay, (right_eye_x, right_eye_y), glow_radius, glow_color, -1)

        frame = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)

        return frame

    # =====================================================
    # MAIN PROGRAM LOOP
    # =====================================================

    def draw_controls(self, frame):
        h, w = frame.shape[:2]
        panel_height = max(140, int(h * 0.25))
        panel_top = h - panel_height
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, panel_top), (w, h), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.75, overlay, 0.25, 0)
        font = cv2.FONT_HERSHEY_SIMPLEX
        title_scale = max(0.5, h / 720 * 0.7)
        small_scale = max(0.35, h / 720 * 0.4)
        title_thick = 2 if h > 600 else 1
        small_thick = 1
        margin_x = int(w * 0.02)

        # Title
        title_y = panel_top + int(panel_height * 0.08)
        cv2.putText(frame, "!!FACE FILTER FUN!!", (margin_x, title_y), cv2.FONT_HERSHEY_DUPLEX, title_scale, (0, 255, 255), title_thick)

        # Current filter
        current_text = f"Filter: {self.filter_names[self.filter_mode]}"
        cv2.putText(frame, current_text, (margin_x + 250, title_y), font, small_scale, (255, 255, 255), small_thick)

        # Active stickers
        sticker_y = panel_top + int(panel_height * 0.15)
        cv2.putText(frame, "Active Stickers:", (margin_x, sticker_y), font, small_scale, (100, 255, 100), small_thick)
        sticker_status = []
        if self.stickers_active.get('sunglasses'):
            sticker_status.append("S")
        if self.stickers_active.get('hat'):
            sticker_status.append("H")
        if self.stickers_active.get('mustache'):
            sticker_status.append("M")
        if self.stickers_active.get('nose'):
            sticker_status.append("N")
        if self.stickers_active.get('ears'):
            sticker_status.append("E")
        if self.stickers_active.get('blush'):
            sticker_status.append("B")
        sticker_str = ", ".join(sticker_status) if sticker_status else "None"
        cv2.putText(frame, sticker_str, (margin_x + 120, sticker_y), font, small_scale, (200, 200, 200), small_thick)

        # Row 1: Filters
        filters_y = panel_top + int(panel_height * 0.3)
        cv2.putText(frame, "Filters:", (margin_x, filters_y), font, small_scale, (255, 255, 255), small_thick)
        x = margin_x + 80
        for i in range(1, 8):
            label = f"{i}: {self.filter_names[i][:8]}"  # shorten names
            color = (0, 220, 120) if self.filter_mode == i else (255, 255, 255)
            thick = title_thick if self.filter_mode == i else small_thick
            cv2.putText(frame, label, (x, filters_y), font, small_scale, color, thick)
            x += 110  # spacing

        # Row 2: Stickers
        stickers_y = panel_top + int(panel_height * 0.55)
        cv2.putText(frame, "Stickers:", (margin_x, stickers_y), font, small_scale, (100, 255, 100), small_thick)
        stickers_text = "S: Sunglasses H: Hat M: Mustache N: Nose E: Ears B: Blush"
        cv2.putText(frame, stickers_text, (margin_x + 80, stickers_y), font, small_scale, (100, 255, 100), small_thick)

        # Row 3: Actions
        actions_y = panel_top + int(panel_height * 0.8)
        actions_text = "SPACE: Save Q: Quit"
        cv2.putText(frame, actions_text, (margin_x, actions_y), font, small_scale, (100, 200, 255), small_thick)
        return frame

    def run(self):
        """Main function: Runs the camera with filters and stickers"""
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("❌ Error: Cannot open camera!")
            return

        print("🎥 Interactive Face Filter Started!")
        print("=" * 60)
        print("📸 FILTERS: Press 1-7 to change face filters")
        print("🎭 STICKERS: Toggle stickers ON/OFF:")
        print("   S = Sunglasses  |  H = Hat        |  M = Mustache")
        print("   N = Nose        |  E = Ears       |  B = Blush")
        print("💾 SPACE = Save Photo")
        print("❌ Q = Quit")
        print("=" * 60)

        # Make a resizable window so users can stretch/resize the preview
        window_name = 'Interactive Face Filter'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        # optional: start with a reasonable size
        try:
            cv2.resizeWindow(window_name, 960, 720)
        except Exception:
            pass

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Detect face
            results = self.face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                h, w = frame.shape[:2]

                # =====================================================
                # APPLY FACE FILTER FIRST
                # =====================================================
                if self.filter_mode == 1:
                    frame = self.apply_big_face_filter(frame, landmarks, h, w)
                elif self.filter_mode == 2:
                    frame = self.apply_big_eyes_filter(frame, landmarks, h, w)
                elif self.filter_mode == 3:
                    frame = self.apply_big_mouth_filter(frame, landmarks, h, w)
                elif self.filter_mode == 4:
                    frame = self.apply_big_nose_filter(frame, landmarks, h, w)
                elif self.filter_mode == 5:
                    frame = self.apply_rainbow_face_filter(frame, landmarks, h, w)
                elif self.filter_mode == 6:
                    frame = self.apply_cartoon_colors_filter(frame, landmarks, h, w)
                elif self.filter_mode == 7:
                    frame = self.apply_alien_eyes_filter(frame, landmarks, h, w)

                # =====================================================
                # APPLY ACTIVE STICKERS ON TOP
                # =====================================================
                if self.stickers_active['hat']:
                    frame = self.apply_hat_sticker(frame, landmarks, h, w)

                if self.stickers_active['ears']:
                    frame = self.apply_ears_sticker(frame, landmarks, h, w)

                if self.stickers_active['sunglasses']:
                    frame = self.apply_sunglasses_sticker(frame, landmarks, h, w)

                if self.stickers_active['nose']:
                    frame = self.apply_nose_sticker(frame, landmarks, h, w)

                if self.stickers_active['mustache']:
                    frame = self.apply_mustache_sticker(frame, landmarks, h, w)

                if self.stickers_active['blush']:
                    frame = self.apply_blush_sticker(frame, landmarks, h, w)

            # Draw control panel
            # Before drawing UI, fit the frame into the current window size so UI stays responsive
            display_w = frame.shape[1]
            display_h = frame.shape[0]
            try:
                # getWindowImageRect returns (x, y, w, h) for the window content area
                _, _, win_w, win_h = cv2.getWindowImageRect(window_name)
                if win_w > 0 and win_h > 0:
                    display_w, display_h = win_w, win_h
            except Exception:
                # older OpenCV builds may not have getWindowImageRect; fall back to frame size
                pass

            # Resize frame to fit window while maintaining aspect ratio and pad with black bars
            src_h, src_w = frame.shape[:2]
            scale = min(display_w / src_w, display_h / src_h)
            new_w = max(1, int(src_w * scale))
            new_h = max(1, int(src_h * scale))
            frame_resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            canvas = np.zeros((display_h, display_w, 3), dtype=np.uint8)
            off_x = (display_w - new_w) // 2
            off_y = (display_h - new_h) // 2
            canvas[off_y:off_y + new_h, off_x:off_x + new_w] = frame_resized

            # Draw controls on the canvas (anchored to bottom)
            canvas = self.draw_controls(canvas)

            # Show the result
            cv2.imshow(window_name, canvas)

            # =====================================================
            # HANDLE KEYBOARD INPUT - Normalize key to lowercase char
            # =====================================================
            key = cv2.waitKey(1) & 0xFF

            ch = None
            if 0 <= key <= 255:
                try:
                    ch = chr(key).lower()
                except Exception:
                    ch = None

            # Quit
            if ch == 'q':
                print("👋 Goodbye!")
                break

            # Save photo (space has no lowercase representation)
            if key == ord(' '):
                filename = f"filtered_photo_{int(time.time())}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📸 Photo saved as: {filename}")

            # Toggle filters (1-7)
            if ch and ch in '1234567':
                num = int(ch)
                if self.filter_mode == num:
                    self.filter_mode = 0
                    print(f"🧹 Filter {num} ({self.filter_names[num]}) turned OFF")
                else:
                    self.filter_mode = num
                    print(f"✨ Filter {num} ({self.filter_names[num]}) turned ON")

            # Toggle stickers by normalized char (avoid accidental quit)
            if ch == 's':
                self.stickers_active['sunglasses'] = not self.stickers_active['sunglasses']
                status = "ON" if self.stickers_active['sunglasses'] else "OFF"
                print(f"🕶️  Sunglasses: {status}")

            if ch == 'h':
                self.stickers_active['hat'] = not self.stickers_active['hat']
                status = "ON" if self.stickers_active['hat'] else "OFF"
                print(f"🎩 Hat: {status}")

            if ch == 'm':
                self.stickers_active['mustache'] = not self.stickers_active['mustache']
                status = "ON" if self.stickers_active['mustache'] else "OFF"
                print(f"🥸 Mustache: {status}")

            if ch == 'n':
                self.stickers_active['nose'] = not self.stickers_active['nose']
                status = "ON" if self.stickers_active['nose'] else "OFF"
                print(f"🔴 Nose: {status}")

            if ch == 'e':
                self.stickers_active['ears'] = not self.stickers_active['ears']
                status = "ON" if self.stickers_active['ears'] else "OFF"
                print(f"🐰 Ears: {status}")

            if ch == 'b':
                self.stickers_active['blush'] = not self.stickers_active['blush']
                status = "ON" if self.stickers_active['blush'] else "OFF"
                print(f"😊 Blush: {status}")
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()


# =====================================================
# START THE PROGRAM HERE!
# =====================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🎭 INTERACTIVE FACE FILTER & STICKERS")
    print("=" * 60)
    app = InteractiveFaceFilter()
    app.run()