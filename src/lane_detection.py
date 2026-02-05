import cv2
import numpy as np

# For temporal smoothing (reduce flicker)
prev_left = None
prev_right = None

def average_lines(lines, img_shape):
    left, right = [], []

    if lines is None:
        return None, None

    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1 + 1e-6)
        intercept = y1 - slope * x1

        if slope < -0.5:
            left.append((slope, intercept))
        elif slope > 0.5:
            right.append((slope, intercept))

    def make_line(params):
        if len(params) == 0:
            return None
        slope, intercept = np.mean(params, axis=0)
        h = img_shape[0]
        y1 = h
        y2 = int(h * 0.45)
        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)
        return np.array([x1, y1, x2, y2])

    return make_line(left), make_line(right)

def smooth(prev, curr, alpha=0.8):
    if prev is None:
        return curr
    return (alpha * prev + (1 - alpha) * curr).astype(int)

def process_frame(frame):
    global prev_left, prev_right

    h, w = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    # Region of Interest
    mask = np.zeros_like(edges)
    roi = np.array([[
        (0, h),
        (w, h),
        (int(0.6 * w), int(0.6 * h)),
        (int(0.4 * w), int(0.6 * h))
    ]], np.int32)
    cv2.fillPoly(mask, roi, 255)
    masked = cv2.bitwise_and(edges, mask)

    # Hough Lines
    lines = cv2.HoughLinesP(masked, 2, np.pi / 180, 80,
                            minLineLength=50, maxLineGap=150)

    left, right = average_lines(lines, frame.shape)

    # Temporal smoothing
    if left is not None:
        prev_left = smooth(prev_left, left)
    if right is not None:
        prev_right = smooth(prev_right, right)

    overlay = frame.copy()

    # Draw dark blue boundary lines
    if prev_left is not None:
        cv2.line(overlay, tuple(prev_left[:2]), tuple(prev_left[2:]), (160, 0, 0), 8)
    if prev_right is not None:
        cv2.line(overlay, tuple(prev_right[:2]), tuple(prev_right[2:]), (160, 0, 0), 8)

    # Draw red direction arrows
    if prev_left is not None and prev_right is not None:
        for y in range(int(0.5 * h), h, 35):
            # Compute mid-point between left and right lines (approximate)
            xl = prev_left[0] + (y - prev_left[1]) * (prev_left[2] - prev_left[0]) / (prev_left[3] - prev_left[1] + 1e-6)
            xr = prev_right[0] + (y - prev_right[1]) * (prev_right[2] - prev_right[0]) / (prev_right[3] - prev_right[1] + 1e-6)
            mid = int((xl + xr) / 2)

            cv2.arrowedLine(overlay,
                            (mid, y),
                            (mid, y - 20),
                            (0, 0, 255),
                            5,
                            tipLength=0.6)

    # Strong overlay blending for visibility
    result = cv2.addWeighted(frame, 0.6, overlay, 0.9, 0)
    return result

def main():
    cap = cv2.VideoCapture("data/videos/test2.mp4")

    if not cap.isOpened():
        print("❌ Error: Could not open video file.")
        return

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        output = process_frame(frame)
        cv2.imshow("Lane Boundary + Direction Arrows (Classical CV)", output)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
