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

        index_list.append((x_coordinates[8], y_coordinates[8]))
        thumb_list.append((x_coordinates[4], y_coordinates[4]))
        
        cv2.circle(annotated_image, (x_coordinates[8], y_coordinates[8]), 50, (88, 205, 54), 5)

    if len(index_list) >= 2 :
        cv2.rectangle(annotated_image, index_list[0], index_list[1], (0, 255, 0), 3)

        x1 = max(0, int(min(index_list[0][0], index_list[1][0])))
        y1 = max(0, int(min(index_list[0][1], index_list[1][1])))
        x2 = min(width, int(max(index_list[0][0], index_list[1][0])))
        y2 = min(height, int(max(index_list[0][1], index_list[1][1])))

        if x2 > x1 and y2 > y1:
            global flip, i
            if ((index_list[0][0] < index_list[1][0] and index_list[0][1] > index_list[1][1]) or (index_list[1][0] < index_list[0][0] and index_list[1][1] > index_list[0][1])) and flip == 1 :
                flip = 0
                i += 1
            elif ((index_list[0][0] < index_list[1][0] and index_list[0][1] < index_list[1][1]) or (index_list[1][0] < index_list[0][0] and index_list[1][1] < index_list[0][1])) and flip == 0 :
                flip = 1
                i += 1

            rect = annotated_image[y1:y2, x1:x2]

            if i == 8:
                i = 0

            if i == 0:
                filtered = cv2.GaussianBlur(rect, (101, 101), 50)

            if i == 1:
                filtered = rect
                filtered[:, :, 0] = 0
                filtered[:, :, 1] = 0

            if i == 2:
                filtered = rect
                filtered[:, :, 0] = 0
                filtered[:, :, 2] = 0

            if i == 3:
                filtered = rect
                filtered[:, :, 1] = 0
                filtered[:, :, 2] = 0

            if i == 4:
                h, w = rect.shape[:2]
                temp = cv2.resize(rect, (32, 32), interpolation=cv2.INTER_LINEAR)
                filtered = cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)

            if i == 5:
                gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
                filtered = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

            if i == 6:
                filtered = cv2.bitwise_not(rect)

            if i == 7:
                edge = cv2.Canny(rect, 100, 200)
                filtered = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)


            annotated_image[y1:y2, x1:x2] = filtered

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