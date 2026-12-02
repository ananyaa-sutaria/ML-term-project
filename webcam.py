import cv2
import mediapipe as mp
from ultralytics import YOLO

#load trained yolo model
model = YOLO("yolo_original_best.pt")

#setup mediapipe hand detector
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3
)

hand_detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

#open usb webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("could not open webcam")
    hand_detector.close()
    exit()

print("webcam started! press q to quit")

try:
    while True:
        success, frame = camera.read()

        if not success:
            break

        #flip camera like a mirror
        frame = cv2.flip(frame, 1)

        height, width = frame.shape[:2]

        #create larger square in center
        size = int(min(width, height) * 0.8)
        x1 = (width - size) // 2
        y1 = (height - size) // 2
        x2 = x1 + size
        y2 = y1 + size

        #get image inside square for yolo
        hand_image = frame[y1:y2, x1:x2]

        #convert entire frame for mediapipe
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image
        )

        #check if hand is present anywhere in frame
        hand_result = hand_detector.detect(mp_image)
        hand_found = len(hand_result.hand_landmarks) > 0

        if hand_found:
            #predict asl letter
            results = model.predict(
                source=hand_image,
                imgsz=224,
                verbose=False
            )

            prediction = results[0]
            scores = prediction.probs.data.clone()

            #exclude moving letters
            for class_id, class_name in prediction.names.items():
                if class_name.lower() in ["j", "z"]:
                    scores[class_id] = -1

            #get highest remaining prediction
            best_id = int(scores.argmax())
            letter = prediction.names[best_id]
            confidence = scores[best_id].item()

            display_text = f"ASL: {letter.upper()} ({confidence:.0%})"
            color = (0, 255, 0)

        else:
            display_text = "No hand detected"
            color = (0, 0, 255)

        #draw hand area
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        #display result
        cv2.putText(
            frame,
            display_text,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

        cv2.imshow("ASL YOLO Webcam", frame)

        #press q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    hand_detector.close()
    cv2.destroyAllWindows()