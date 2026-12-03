import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from huggingface_hub import hf_hub_download
import math

model_path = hf_hub_download(
    repo_id='litert-community/MediaPipe-HandLandmarker-Full',
    filename='hand_landmarker.task',
)

mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(base_options=base_options,
                                       num_hands=2)
detector = vision.HandLandmarker.create_from_options(options)

i = 0
flip = 0

def draw_landmarks_on_image(rgb_image, detection_result):
    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness
    annotated_image = np.copy(rgb_image)
    index_list = []
    thumb_list = []
    mid_list = []
    ring_list = []

  # Loop through the detected hands to visualize.
    for idx in range(len(hand_landmarks_list)):
        hand_landmarks = hand_landmarks_list[idx]
        handedness = handedness_list[idx]

        # Draw the hand landmarks.
        mp_drawing.draw_landmarks(
        annotated_image,
        hand_landmarks,
        mp_hands.HAND_CONNECTIONS,
        mp_drawing_styles.get_default_hand_landmarks_style(),
        mp_drawing_styles.get_default_hand_connections_style())

        # Get the top left corner of the detected hand's bounding box.
        height, width, _ = annotated_image.shape
        x_coordinates = [int(landmark.x * width) for landmark in hand_landmarks]
        y_coordinates = [int(landmark.y * height) for landmark in hand_landmarks]

        index_list.append([x_coordinates[8], y_coordinates[8]])
        thumb_list.append([x_coordinates[4], y_coordinates[4]])
        mid_list.append([x_coordinates[12], y_coordinates[12]])
        ring_list.append([x_coordinates[16], y_coordinates[16]])
        
        cv2.circle(annotated_image, (x_coordinates[8], y_coordinates[8]), 50, (88, 205, 54), 5)

    if len(index_list) >= 2 :
        filter1 = cv2.bitwise_not(annotated_image)

        edge = cv2.Canny(annotated_image, 100, 200)
        filter2 = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)
        copied_image = np.copy(annotated_image)

        sepia_kernel = np.array([
            [0.45, 0.85, 0.20],  # Red channel
            [0.38, 0.72, 0.16],  # Green channel
            [0.20, 0.40, 0.08]   # Blue channel 
        ], dtype=np.float32)
        sepia = cv2.transform(annotated_image, sepia_kernel)
        filter3 = np.clip(sepia, 0, 255).astype(np.uint8)

        pts1 = np.array([index_list[0], thumb_list[0], thumb_list[1], index_list[1]])
        pts2 = np.array([mid_list[0], index_list[0], index_list[1], mid_list[1]])
        pts3 = np.array([ring_list[0], mid_list[0], mid_list[1], ring_list[1]])

        mask1 = np.zeros(copied_image.shape[:2], dtype=np.uint8)
        mask2 = np.zeros(copied_image.shape[:2], dtype=np.uint8)
        mask3 = np.zeros(copied_image.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask1, [pts1], 255)
        cv2.fillPoly(mask2, [pts2], 255)
        cv2.fillPoly(mask3, [pts3], 255)

        mask1_3ch = cv2.merge([mask1, mask1, mask1])
        mask2_3ch = cv2.merge([mask2, mask2, mask2])
        mask3_3ch = cv2.merge([mask3, mask3, mask3])

        temp1 = np.where(mask1_3ch == 255, filter1, copied_image)
        temp2 = np.where(mask3_3ch == 255, filter3, temp1)
        annotated_image = np.where(mask2_3ch == 255, filter2, temp2)
    

    return annotated_image

capture = cv2.VideoCapture(1)

while capture.isOpened():
    ret, frame = capture.read()

    resized = cv2.resize(frame, (3840, 2160))
    rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector.detect(mp_image)

    annotated_image = draw_landmarks_on_image(mp_image.numpy_view(), detection_result)
    
    final = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)

    cv2.imshow("Feed", cv2.flip(final, 1))

    # Enter key 'q' to break the loop
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()