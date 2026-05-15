from django.urls import path
from . import views

urlpatterns = [
    path('', views.home_view, name='home'),
    path('create/', views.create_disease_view, name='create_disease'),
    path('disease/<str:slug>/', views.disease_detail_view, name='disease_detail'),
    path('disease/<str:slug>/train/', views.start_training_view, name='start_training'),
    path('disease/<str:slug>/status/', views.training_status_view, name='training_status'),
    path('disease/<str:slug>/label/', views.labeling_view, name='labeling'),
    path('disease/<str:slug>/save-labels/', views.save_labels_view, name='save_labels'),
    path('disease/<str:slug>/upload/', views.upload_data_view, name='upload_data'),
    path('disease/<str:slug>/delete/', views.delete_disease_view, name='delete_disease'),
    path('disease/<str:slug>/patient-predict/', views.patient_predict_view, name='patient_predict'),
    path('disease/<str:slug>/patient-save/', views.patient_save_view, name='patient_save'),
    path('disease/<str:slug>/patient-list/', views.patient_list_view, name='patient_list'),
]
