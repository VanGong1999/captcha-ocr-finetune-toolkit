import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
try:
    from colors import filter_color
except ImportError:
    filter_color = None


class ColorTests(unittest.TestCase):
    def test_masks_keep_requested_color_without_claiming_empty_truth(self):
        self.assertTrue(callable(filter_color), 'color preprocessing missing')
        # BGR pixels: red, blue, yellow, black and white.
        image = np.array([[[0, 0, 220], [220, 0, 0], [0, 220, 220], [20, 20, 20], [255, 255, 255]]], dtype=np.uint8)
        for index, color in enumerate(['red', 'blue', 'yellow', 'black']):
            result, present = filter_color(image, color)
            self.assertTrue(present)
            self.assertTrue(np.array_equal(result[0, index], image[0, index]))
            self.assertTrue(np.all(result[0, [i for i in range(5) if i != index]] == 255))
        _, present = filter_color(np.full((5, 5, 3), 255, dtype=np.uint8), 'red')
        self.assertFalse(present)
        with self.assertRaises(ValueError):
            filter_color(image, 'green')
