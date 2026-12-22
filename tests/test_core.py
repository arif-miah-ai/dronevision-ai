import unittest
from io import BytesIO
from PIL import Image
from src.preprocessing import decode_image, InvalidImage
from src.counting import summarize
from src.visualization import annotate, jpeg_base64

class CoreTests(unittest.TestCase):
    def test_counts(self):
        r=summarize([{"class_name":"car"},{"class_name":"pedestrian"},{"class_name":"car"}])
        self.assertEqual((r["total_objects"],r["total_vehicles"],r["total_people"]),(3,2,1))
    def test_empty(self):
        self.assertEqual(summarize([])["total_objects"],0)
    def test_decode_and_annotate(self):
        buffer=BytesIO()
        Image.new("RGB",(80,60)).save(buffer,format="PNG")
        image=decode_image(buffer.getvalue())
        self.assertEqual(image.size,(80,60))
        d={"class_name":"car","bbox":[2,3,30,40],"confidence":.8}
        self.assertTrue(jpeg_base64(annotate(image,[d])).startswith("/9j/"))
    def test_invalid(self):
        with self.assertRaises(InvalidImage): decode_image(b"not an image")
