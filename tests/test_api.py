import unittest
from unittest.mock import patch
from io import BytesIO
from PIL import Image
from fastapi.testclient import TestClient
from api.main import app

class FakeDetector:
    def predict(self,*args):
        return [{"class_id":3,"class_name":"car","confidence":.89,"bbox":[2,3,30,40]}],4.0

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)
        b=BytesIO()
        Image.new("RGB",(80,60)).save(b,format="PNG")
        self.image=b.getvalue()
    def test_metadata(self):
        self.assertEqual(self.client.get("/health").status_code,200)
        self.assertEqual(self.client.get("/classes").json()["classes"]["3"],"car")
        self.assertEqual(self.client.get("/model-info").status_code,200)
    @patch("api.main.get_detector",return_value=FakeDetector())
    def test_prediction(self,_):
        r=self.client.post("/predict",files={"file":("x.png",self.image,"image/png")})
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()["total_vehicles"],1)
        self.assertTrue(r.json()["annotated_image_base64"])
    @patch("api.main.get_detector",return_value=FakeDetector())
    def test_count(self,_):
        r=self.client.post("/count",files={"file":("x.png",self.image,"image/png")})
        self.assertEqual(r.status_code,200)
        self.assertIsNone(r.json()["annotated_image_base64"])
    def test_invalid_image(self):
        r=self.client.post("/predict",files={"file":("x.png",b"bad","image/png")})
        self.assertEqual(r.status_code,400)
    def test_invalid_confidence(self):
        r=self.client.post("/predict",files={"file":("x.png",self.image,"image/png")},data={"confidence":1.5})
        self.assertEqual(r.status_code,422)
    @patch("api.dependencies.API_KEY","my-test-key")
    def test_auth(self):
        r=self.client.post("/predict",files={"file":("x.png",self.image,"image/png")})
        self.assertEqual(r.status_code,401)
