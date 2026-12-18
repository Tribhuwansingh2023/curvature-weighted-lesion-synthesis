"""Blinded manual tracing. Usage: python src/trace.py reports/manual_trace/<run_folder>
Left click: add a point | Enter: save and next | R: redo | Q: quit.  Never opens the key file."""
import sys
from pathlib import Path
import cv2
import numpy as np

SCALE = 6
folder = Path(sys.argv[1]); out = folder / "traced"; out.mkdir(exist_ok=True)
points = []

def click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))

cv2.namedWindow("trace"); cv2.setMouseCallback("trace", click)
for path in sorted(folder.glob("img_*.png")):
    if (out / path.name).exists():
        continue
    image = cv2.imread(str(path))
    big = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    points.clear()
    while True:
        view = big.copy()
        if points:
            cv2.polylines(view, [np.array(points)], False, (0, 255, 255), 1)
        cv2.imshow("trace", view)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            sys.exit()
        if key == ord("r"):
            points.clear()
        if key == 13 and len(points) >= 3:
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.fillPoly(mask, [(np.array(points) / SCALE).round().astype(np.int32)], 255)
            cv2.imwrite(str(out / path.name), mask)
            break
cv2.destroyAllWindows()
