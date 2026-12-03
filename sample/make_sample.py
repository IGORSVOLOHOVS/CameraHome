"""Generates sample/plant.jpg: a fully synthetic potted-plant picture for demo mode.

No real photos are used; the image is drawn with OpenCV primitives from a fixed seed,
so the output is reproducible. Run: python sample/make_sample.py
"""
import os
import numpy as np
import cv2

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plant.jpg")


def make_sample(path=OUT, seed=0, n_leaves=40, pots=(300, 660), leaf_len=240, spread=1.2):
    rng = np.random.default_rng(seed)
    h, w = 720, 960
    # Light wall with a subtle vertical gradient, wooden table at the bottom
    img = np.zeros((h, w, 3), np.uint8)
    for y in range(h):
        img[y, :] = (225 - y // 12, 230 - y // 12, 235 - y // 14)
    cv2.rectangle(img, (0, 560), (w, h), (70, 110, 150), -1)

    for cx in pots:
        # Terracotta pot with a shaded side, rim and shadow
        pot = np.array([[cx - 80, 440], [cx + 80, 440], [cx + 60, 600], [cx - 60, 600]], np.int32)
        cv2.fillPoly(img, [pot], (50, 90, 190))
        shade = np.array([[cx + 20, 440], [cx + 80, 440], [cx + 60, 600], [cx + 15, 600]], np.int32)
        overlay = img.copy()
        cv2.fillPoly(overlay, [shade], (30, 60, 140))
        img = cv2.addWeighted(overlay, 0.5, img, 0.5, 0)
        cv2.rectangle(img, (cx - 90, 420), (cx + 90, 448), (40, 75, 170), -1)
        cv2.ellipse(img, (cx, 600), (60, 8), 0, 0, 360, (40, 70, 110), -1)
        # Stems and leaves in several shades of green
        for _ in range(n_leaves):
            ang = rng.uniform(-1.3, 1.3)
            length = rng.uniform(leaf_len * 0.4, leaf_len)
            x2 = int(cx + np.sin(ang) * length * spread)
            y2 = int(425 - np.cos(ang) * length)
            cv2.line(img, (cx, 425), (x2, y2), (30, 100, 30), 4)
            g = int(rng.uniform(90, 200))
            axes = (int(rng.uniform(28, 50)), int(rng.uniform(12, 22)))
            cv2.ellipse(img, (x2, y2), axes, np.degrees(ang) - 90, 0, 360, (30, g, 40), -1)
            cv2.ellipse(img, (x2, y2), axes, np.degrees(ang) - 90, 0, 360, (20, g - 50, 25), 2)
            dx, dy = int(np.sin(ang) * axes[0]), int(-np.cos(ang) * axes[0])
            cv2.line(img, (x2 - dx, y2 - dy), (x2 + dx, y2 + dy), (60, min(255, g + 40), 80), 1)

    img = np.clip(img.astype(np.float32) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path


if __name__ == "__main__":
    print(f"Wrote {make_sample()}")
