import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'))
from foreground import clean_foreground

class ForegroundTests(unittest.TestCase):
    def test_known_ink_colors_kept_bright_background_removed_no_mutation(self):
        image=np.array([[[0,0,0],[0,0,255],[255,0,0],[0,255,255],[0,255,0],[220,210,230],[5,50,25]]],dtype=np.uint8)
        before=image.copy();out=clean_foreground(image)
        np.testing.assert_array_equal(out[0,[0,1,2,3,6]],image[0,[0,1,2,3,6]])
        np.testing.assert_array_equal(out[0,[4,5]],np.full((2,3),255,dtype=np.uint8))
        np.testing.assert_array_equal(before,image);self.assertIsNot(out,image)
    def test_wrong_layout_or_dtype_refused(self):
        for x in [np.zeros((2,2),dtype=np.uint8),np.zeros((2,2,3),dtype=float)]:
            with self.assertRaises(ValueError):clean_foreground(x)

if __name__=='__main__':unittest.main()
