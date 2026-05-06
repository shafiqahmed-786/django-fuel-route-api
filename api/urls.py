from django.urls import path
from .views import APIIndexView, RouteView

urlpatterns = [
    path('', APIIndexView.as_view()),
    path('route/', RouteView.as_view()),
]