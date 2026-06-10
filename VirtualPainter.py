import cv2
import numpy as np
import HandTrackingModule as htm
import time
from collections import deque

# =====================
# CAMERA
# =====================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not detected")
    exit()

cap.set(3, 1280)
cap.set(4, 720)

detector = htm.handDetector(detectionCon=0.85, maxHands=1)

# =====================
# VARIABLES
# =====================
xp, yp = 0, 0
drawColor = (0, 0, 255)

brushThickness = 10
eraserThickness = 40
eraserMode = False

imgCanvas = np.zeros((720, 1280, 3), np.uint8)

undoStack = deque(maxlen=20)
lastClearTime = 0

# =====================
# MAIN LOOP
# =====================
while True:
    success, img = cap.read()

    if not success or img is None:
        print("⚠️ Camera frame not received")
        continue

    img = cv2.flip(img, 1)

    img = detector.findHands(img)
    lmList = detector.findPosition(img, draw=False)

    if len(lmList) != 0:
        x1, y1 = lmList[8][1], lmList[8][2]
        fingers = detector.fingersUp()

        # =====================
        # 🧼 CLEAR (All fingers)
        # =====================
        if fingers == [1,1,1,1,1]:
            if time.time() - lastClearTime > 1:
                undoStack.append(imgCanvas.copy())
                imgCanvas = np.zeros((720, 1280, 3), np.uint8)
                xp, yp = 0, 0
                lastClearTime = time.time()

        # =====================
        # 🔙 UNDO (Thumb + Pinky)
        # =====================
        elif fingers == [1,0,0,0,1]:
            if undoStack:
                imgCanvas = undoStack.pop()
                time.sleep(0.3)

        # =====================
        # 🧽 ERASER MODE (Index + Pinky)
        # =====================
        elif fingers == [0,1,0,0,1]:
            eraserMode = True
            xp, yp = 0, 0

        # =====================
        # 🎨 COLOR SELECT (Index + Middle)
        # =====================
        elif fingers[1] == 1 and fingers[2] == 1:
            eraserMode = False
            xp, yp = 0, 0

            if y1 < 120:
                undoStack.append(imgCanvas.copy())

                if x1 < 426:
                    drawColor = (0, 0, 255)   # RED
                elif x1 < 852:
                    drawColor = (0, 255, 0)   # GREEN
                else:
                    drawColor = (255, 0, 0)   # BLUE

        # =====================
        # ✏️ DRAW / ERASE
        # =====================
        elif fingers[1] == 1 and fingers[2] == 0:

            if xp == 0 and yp == 0:
                xp, yp = x1, y1

            # smooth drawing
            alpha = 0.5
            xSmooth = int(xp * (1 - alpha) + x1 * alpha)
            ySmooth = int(yp * (1 - alpha) + y1 * alpha)

            if eraserMode:
                cv2.line(imgCanvas, (xp, yp), (xSmooth, ySmooth),
                         (0, 0, 0), eraserThickness)
            else:
                cv2.line(imgCanvas, (xp, yp), (xSmooth, ySmooth),
                         drawColor, brushThickness)

            xp, yp = xSmooth, ySmooth

        else:
            xp, yp = 0, 0

    # =====================
    # MERGE CANVAS
    # =====================
    imgGray = cv2.cvtColor(imgCanvas, cv2.COLOR_BGR2GRAY)
    _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV)
    imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)

    img = cv2.bitwise_and(img, imgInv)
    img = cv2.bitwise_or(img, imgCanvas)

    # =====================
    # UI
    # =====================
    cv2.rectangle(img, (0, 0), (1280, 120), (50, 50, 50), -1)

    cv2.rectangle(img, (0, 0), (426, 120), (0, 0, 255), -1)
    cv2.rectangle(img, (426, 0), (852, 120), (0, 255, 0), -1)
    cv2.rectangle(img, (852, 0), (1280, 120), (255, 0, 0), -1)

    cv2.putText(img, "AI WHITEBOARD", (420, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 3)

    # show eraser mode
    if eraserMode:
        cv2.putText(img, "ERASER MODE", (50, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 3)

    # =====================
    # SHOW
    # =====================
    cv2.imshow("Whiteboard", img)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        cv2.imwrite("drawing.png", imgCanvas)
        print("Saved!")

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()