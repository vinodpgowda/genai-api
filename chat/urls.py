from django.urls import path
from .views import echo, generate, rag_generate

urlpatterns = [
    path('echo/', echo),
    path('generate/', generate),
    path('rag-generate/', rag_generate),
]
