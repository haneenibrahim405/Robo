import os
import cv2
import numpy as np
import django
from django.conf import settings
from django.urls import path
from django.http import JsonResponse, HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
import logging
import uuid


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if not settings.configured:
    settings.configure(
        DEBUG=False,
        SECRET_KEY="ziggy-secret-key-change-this-in-production", 
        ROOT_URLCONF=__name__,
        ALLOWED_HOSTS=["*"], 
        INSTALLED_APPS=[
            "django.contrib.contenttypes",
        ],
        MIDDLEWARE=[
            'django.middleware.common.CommonMiddleware',
            'django.middleware.csrf.CsrfViewMiddleware',
            'django.middleware.clickjacking.XFrameOptionsMiddleware',
        ],
        MEDIA_URL="/media/",
        MEDIA_ROOT=os.path.join(BASE_DIR, "media"),
        STATIC_URL="/static/",
    )

django.setup()


def process_image(file_path, paper_w_mm=210, paper_h_mm=297):
    try:
        img = cv2.imread(file_path)
        if img is None:
            logger.error(f"Failed to read image: {file_path}")
            return []

        h_px, w_px = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, 50, 150)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        processed_strokes = []
        for cnt in contours:
            if cv2.contourArea(cnt) < 10:
                continue

            stroke = []
            for p in cnt:
                x_px, y_px = p[0]
                X_mm = (x_px / w_px) * paper_w_mm
                Y_mm = (y_px / h_px) * paper_h_mm
                stroke.append([round(X_mm, 2), round(Y_mm, 2)])

            if len(stroke) >= 3:
                processed_strokes.append(stroke)

        return processed_strokes
    except Exception as e:
        logger.error(f"Error processing image '{file_path}': {str(e)}", exc_info=True)
        return []


@csrf_exempt
def upload_image(request):
    if request.method == "GET":
        return HttpResponse("<h1>Ziggy Bot Upload API is running!</h1>")

    elif request.method == "POST":
        if not request.FILES.get("image"):
            return JsonResponse({"error": "No image file provided."}, status=400)
            
        try:
            file_obj = request.FILES["image"]
            ext = os.path.splitext(file_obj.name)[1]
            unique_filename = f"{uuid.uuid4()}{ext}"

            upload_dir = os.path.join(settings.MEDIA_ROOT, "uploads")
            os.makedirs(upload_dir, exist_ok=True)

            file_path_relative = f"uploads/{unique_filename}"
            abs_path = default_storage.save(file_path_relative, ContentFile(file_obj.read()))
            full_abs_path = os.path.join(settings.MEDIA_ROOT, abs_path)

            strokes = process_image(full_abs_path)

            try:
                os.remove(full_abs_path)
            except OSError:
                pass

            return JsonResponse({
                "message": "Image processed successfully", 
                "strokes": strokes,
                "stroke_count": len(strokes)
            }) 
            
        except Exception as e:
            return JsonResponse({"error": f"Internal server error: {str(e)}"}, status=500)

    return JsonResponse({"error": f"HTTP method '{request.method}' not allowed."}, status=405)


urlpatterns = [
    path("upload/", upload_image),
]


from django.core.wsgi import get_wsgi_application
application = get_wsgi_application()
