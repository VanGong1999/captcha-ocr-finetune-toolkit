"""Conservative HSV baseline; a missing mask means needs_review, never empty truth."""
import cv2
import numpy as np

THRESHOLDS = {'red': 'H<=12 or H>=165, S>=65,V>=45',
              'blue': '90<=H<=135,S>=65,V>=45',
              'yellow': '15<=H<=40,S>=65,V>=60', 'black': 'V<=100,S<=110'}


def filter_color(image, color):
    if color == 'all':
        return image.copy(), True
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = [hsv[:, :, i] for i in range(3)]
    if color == 'red':
        mask = ((h <= 12) | (h >= 165)) & (s >= 65) & (v >= 45)
    elif color == 'blue':
        mask = (h >= 90) & (h <= 135) & (s >= 65) & (v >= 45)
    elif color == 'yellow':
        mask = (h >= 15) & (h <= 40) & (s >= 65) & (v >= 60)
    elif color == 'black':
        mask = (v <= 100) & (s <= 110)
    else:
        raise ValueError('unsupported color')
    result = np.full_like(image, 255)
    result[mask] = image[mask]
    return result, bool(mask.any())
