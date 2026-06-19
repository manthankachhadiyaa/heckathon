import os
import cv2
import numpy as np

def generate_images():
    img_dir = "/Users/kachhadiyamanthanhareshbhai/Downloads/heckathon/data/images"
    os.makedirs(img_dir, exist_ok=True)
    
    # 1. Good car bumper image (normal brightness, high detail)
    car_bumper = np.ones((300, 300, 3), dtype=np.uint8) * 128
    cv2.circle(car_bumper, (150, 150), 50, (255, 255, 255), -1)
    cv2.rectangle(car_bumper, (20, 20), (280, 280), (0, 0, 255), 3)
    cv2.line(car_bumper, (150, 0), (150, 300), (0, 255, 0), 2)
    # Draw some "damage" lines
    cv2.line(car_bumper, (130, 130), (170, 170), (0, 0, 0), 2)
    cv2.imwrite(os.path.join(img_dir, "car_bumper.jpg"), car_bumper)
    
    # 2. Car scratch image (with linear scratches)
    car_scratch = np.ones((300, 300, 3), dtype=np.uint8) * 128
    cv2.line(car_scratch, (50, 50), (250, 250), (0, 0, 0), 2)
    cv2.line(car_scratch, (60, 50), (260, 250), (0, 0, 0), 2)
    cv2.imwrite(os.path.join(img_dir, "car_scratch.jpg"), car_scratch)
    
    # 3. Roof leak (wet / stained look)
    roof_leak = np.ones((300, 300, 3), dtype=np.uint8) * 140
    # Draw an anomaly blob
    cv2.circle(roof_leak, (100, 100), 40, (100, 100, 100), -1)
    cv2.circle(roof_leak, (110, 110), 30, (80, 80, 80), -1)
    cv2.imwrite(os.path.join(img_dir, "roof_leak.jpg"), roof_leak)
    
    # 4. Windshield (shattered look)
    windshield = np.ones((300, 300, 3), dtype=np.uint8) * 200
    for i in range(0, 300, 30):
        cv2.line(windshield, (i, 0), (300-i, 300), (50, 50, 50), 1)
        cv2.line(windshield, (0, i), (300, 300-i), (50, 50, 50), 1)
    cv2.imwrite(os.path.join(img_dir, "windshield.jpg"), windshield)
    
    # 5. Broken window
    broken_window = np.ones((300, 300, 3), dtype=np.uint8) * 180
    cv2.rectangle(broken_window, (50, 50), (250, 250), (0, 0, 0), 2)
    cv2.line(broken_window, (50, 50), (250, 250), (0, 0, 0), 2)
    cv2.imwrite(os.path.join(img_dir, "broken_window.jpg"), broken_window)
    
    # 6. Car crash (severe damage)
    car_crash = np.ones((300, 300, 3), dtype=np.uint8) * 128
    for _ in range(20):
        pt1 = tuple(np.random.randint(0, 300, size=2))
        pt2 = tuple(np.random.randint(0, 300, size=2))
        cv2.line(car_crash, pt1, pt2, (0, 0, 0), 3)
    cv2.imwrite(os.path.join(img_dir, "car_crash.jpg"), car_crash)
    
    # 7. Engine bay
    engine_bay = np.ones((300, 300, 3), dtype=np.uint8) * 100
    cv2.circle(engine_bay, (150, 150), 80, (50, 50, 50), -1)
    cv2.imwrite(os.path.join(img_dir, "engine_bay.jpg"), engine_bay)
    
    print(f"Generated {len(os.listdir(img_dir))} mock images successfully.")

if __name__ == "__main__":
    generate_images()
