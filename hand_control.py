import cv2
import mediapipe as mp
import pyautogui
import time

capture_hands= mp.solutions.hands.Hands()
drawing_options= mp.solutions.drawing_utils

screen_width, screen_height= pyautogui.size()
smoothening = 4
prev_mouse_x = 0
prev_mouse_y = 0

control_margin_x = 100
control_margin_y = 80


camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
x1=y1=x2=y2=0
index_was_curled = False
fist_was_closed = False
scroll_mode = False
scroll_toggle_was_pinched = False
scroll_reference_y = None
scroll_dead_zone = 12
scroll_interval = 0.10
next_scroll_time = 0


while True:
    _,image=camera.read()
    image_height, image_width, _=image.shape

    left = control_margin_x
    right = image_width - control_margin_x
    top = control_margin_y
    bottom = image_height - control_margin_y

    image=cv2.flip(image, 1)                                                     #1=flip vertically, 0=horizontally, -1= both
    cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
    rgb_image=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    output_hands=capture_hands.process(rgb_image)
    all_hands= output_hands.multi_hand_landmarks
    index_curled = False
    if all_hands:
        fist_detected = False
        thumb_x = thumb_y = None
        middle_x = middle_y = None
        for hand in all_hands:
            drawing_options.draw_landmarks(image,hand)
            one_hand_landmarks = hand.landmark

            # A fist is detected when all four fingertips curl below their middle joints.
            fist_detected = all(
                one_hand_landmarks[tip_id].y > one_hand_landmarks[joint_id].y
                for tip_id, joint_id in ((8, 6), (12, 10), (16, 14), (20, 18))
            )
            # Index finger curl triggers a single click; the full fist remains a double-click.
            index_curled = one_hand_landmarks[8].y > one_hand_landmarks[6].y
            for id, lm in enumerate(one_hand_landmarks):
                x=int(lm.x * image_width)
                y= int(lm.y* image_height)
                #print(x,y)
                if id==8:
                    x1=x
                    y1=y
                if id==4:
                    x2=x
                    y2=y
                    thumb_x = x
                    thumb_y = y
                    cv2.circle(image,(x,y), 10,(0,255,255))
                if id==12:
                    middle_x=x
                    middle_y=y

        # Pinch the thumb and middle finger to toggle scroll mode.
        scroll_pinch_detected = (
            middle_x is not None
            and ((x2 - middle_x) ** 2 + (y2 - middle_y) ** 2) ** 0.5 < 30
        )
        if scroll_pinch_detected and not scroll_toggle_was_pinched:
            scroll_mode = not scroll_mode
            scroll_reference_y = thumb_y if scroll_mode else None
        scroll_toggle_was_pinched = scroll_pinch_detected

        if fist_detected and not fist_was_closed and not scroll_mode:
            pyautogui.doubleClick()
        elif index_curled and not index_was_curled and not fist_detected and not scroll_mode:
            pyautogui.click()

        # In scroll mode, keep scrolling while the thumb stays above/below its entry point.
        if scroll_mode and thumb_y is not None:
            if scroll_reference_y is None:
                scroll_reference_y = thumb_y
            scroll_delta = scroll_reference_y - thumb_y
            if abs(scroll_delta) >= scroll_dead_zone:
                current_time = time.monotonic()
                if current_time >= next_scroll_time:
                    pyautogui.scroll(30 if scroll_delta > 0 else -30)
                    next_scroll_time = current_time + scroll_interval
        else:
            scroll_reference_y = None

        # Keep the cursor still during click gestures and while scroll mode is active.
        if not fist_detected and not index_curled and not scroll_mode and thumb_x is not None:
            x = max(left, min(thumb_x, right))
            y = max(top, min(thumb_y, bottom))
            mouse_x = int((x - left) / (right - left) * screen_width)
            mouse_y = int((y - top) / (bottom - top) * screen_height)
            safe_margin = 10
            mouse_x = max(safe_margin, min(mouse_x, screen_width - safe_margin - 1))
            mouse_y = max(safe_margin, min(mouse_y, screen_height - safe_margin - 1))

            if prev_mouse_x == 0 and prev_mouse_y == 0:
                prev_mouse_x = mouse_x
                prev_mouse_y = mouse_y
            mouse_x = prev_mouse_x + (mouse_x - prev_mouse_x) / smoothening
            mouse_y = prev_mouse_y + (mouse_y - prev_mouse_y) / smoothening
            pyautogui.moveTo(int(mouse_x), int(mouse_y), _pause=False)
            prev_mouse_x = mouse_x
            prev_mouse_y = mouse_y

        fist_was_closed = fist_detected
        index_was_curled = index_curled
        if scroll_mode:
            cv2.putText(image, "SCROLL MODE (thumb-middle pinch to exit)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        index_was_curled = False
        fist_was_closed = False
        scroll_toggle_was_pinched = False
        scroll_reference_y = None
        

    cv2.imshow("Hand Tracking", image)
    
    key= cv2.waitKey(1) 
    
    if key == 27:
        break
camera.release()
cv2.destroyAllWindows()


