
from django.urls import path

from analyzer import views

app_name = 'analyzer'

urlpatterns = [
    path('', views.index, name='index'),
    path('scam-detector/', views.scam_detector, name='scam_detector'),
    path('sentiment-analyzer/', views.sentiment_analyzer, name='sentiment_analyzer'),
    path('emotion-detector/', views.emotion_detector, name='emotion_detector'),
]
