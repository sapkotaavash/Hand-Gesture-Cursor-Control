import cv2
import mediapipe as mp
import pyautogui

capture_hands= mp.solutions.hands.Hands()
drawing_options= mp.solutions.drawing_utils
camera = cv2.VideoCapture(0)

while True:
    _,image=camera.read()
    image=cv2.flip(image, 1)
    rgb_image=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    output_hands=capture_hands.process(rgb_image)
    all_hands= output_hands.multi_hand_landmarks
    if all_hands:
        for hand in all_hands:
            drawing_options.draw_landmarks(image,hand)
            one_hand_landmarks = hand.landmark
            for id, lm in enumerate(one_hand_landmarks):
                print(lm.x, lm.y)
                

    cv2.imshow("Hand Tracking", image)
    
    key= cv2.waitKey(100) 
    
    if key == 27:
        break
camera.release()
cv2.destroyAllWindows()

