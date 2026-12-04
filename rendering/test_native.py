import unittest

import numpy as np
from PIL import Image

from rendering.native import SIZE, Draw4K, coordinates, thicken_masks


class NativeRasterTests(unittest.TestCase):
    def test_coordinates_are_scaled_before_drawing(self):
        self.assertEqual(coordinates([(3, 4), (8, 9)]), ((6., 8.), (16., 18.)))
        image = Image.new('RGB', SIZE)
        Draw4K(image).rectangle((3, 4, 8, 9), fill='white')
        self.assertEqual(image.getbbox(), (6, 8, 17, 19))

    def test_no_1080p_frame_can_be_passed_to_native_draw(self):
        with self.assertRaises(AssertionError):
            Draw4K(Image.new('RGB', (1920, 1080)))

    def test_three_pixel_mask_stroke_does_not_wrap(self):
        masks = np.zeros((3, 8, 8), dtype=np.uint8)
        masks[0, 3, 3] = 177
        masks[1, 0, 0] = 99
        grown = thicken_masks(masks)
        self.assertEqual(np.count_nonzero(grown[0]), 5)
        self.assertEqual(np.count_nonzero(grown[1]), 3)
        self.assertEqual(grown[1, -1, -1], 0)
        self.assertEqual(masks[0, 3, 4], 0)
        self.assertEqual(grown[0, 3, 4], 177)


if __name__ == '__main__':
    unittest.main()
