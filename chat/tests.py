from django.test import TestCase
from rest_framework.test import APIClient


class ChatEndpointTests(TestCase):
    def setUp(self):
        self.client = APIClient()

    def test_rag_generate_structure(self):
        response = self.client.post(
            "/chat/rag_generate/", {"message": "When is HackUTA?"}, format="json"
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("reply", data)
        self.assertIsInstance(data["reply"], str)
