import os
import cv2
import numpy as np
import django
from django.conf import settings
from django.core.management import execute_from_command_line
from django.urls import path
from django.http import JsonResponse, HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
import logging
import json

# إعدادات التسجيل
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- إعدادات Django ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if not settings.configured:
    settings.configure(
        DEBUG=True,
        SECRET_KEY="ziggy-secret-key",
        ROOT_URLCONF=__name__,
        ALLOWED_HOSTS=["*"],
        INSTALLED_APPS=[
            "django.contrib.contenttypes",
        ],
        MIDDLEWARE=[
            'django.middleware.common.CommonMiddleware',
        ],
        CORS_ALLOW_ALL_ORIGINS=True,  # السماح لجميع المصادر (لتطوير فقط)
        MEDIA_URL="/media/",
        MEDIA_ROOT=os.path.join(BASE_DIR, "media"),
        STATIC_URL="/static/",
    )

django.setup()

# --- دالة لمعالجة الصورة وتحويلها لإحداثيات ---
def process_image(file_path, paper_w=210, paper_h=297):
    try:
        img = cv2.imread(file_path)
        if img is None:
            logger.error(f"Failed to read image: {file_path}")
            return []

        h, w = img.shape[:2]
        logger.info(f"Image dimensions: {w}x{h}")

        # تحويل لصورة رمادية + استخراج الحواف
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # تحسين الصورة قبل استخراج الحواف
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        edges = cv2.Canny(gray, 50, 150)

        # استخراج الكونتورز
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        logger.info(f"Found {len(contours)} contours")

        strokes = []
        for i, cnt in enumerate(contours):
            if cv2.contourArea(cnt) < 10:  # تجاهل الكونتورز الصغيرة
                continue
                
            stroke = []
            for p in cnt:
                x, y = p[0]
                X = (x / w) * paper_w  # مابينج على عرض الورقة
                Y = (y / h) * paper_h  # مابينج على طول الورقة
                stroke.append([round(X, 2), round(Y, 2)])
            
            if len(stroke) > 2:  # تجاهل الكونتورز القليلة النقاط
                strokes.append(stroke)

        logger.info(f"Processed {len(strokes)} strokes")
        return strokes
        
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        return []

# --- API لرفع الصور ---
@csrf_exempt
def upload_image(request):
    if request.method == "GET":
        # عرض صفحة توضيحية لطلبات GET
        html_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Ziggy Bot Upload API</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; }
                .container { max-width: 800px; margin: 0 auto; }
                .code { background: #f4f4f4; padding: 10px; border-radius: 5px; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Ziggy Bot Upload API</h1>
                <p>This endpoint accepts POST requests with image files for processing.</p>
                
                <h2>Usage:</h2>
                <div class="code">
                    POST /upload/<br>
                    Content-Type: multipart/form-data<br>
                    Body: image file (form field name: "image")
                </div>
                
                <h2>Response:</h2>
                <div class="code">
                    {<br>
                    &nbsp;&nbsp;"message": "Image processed successfully",<br>
                    &nbsp;&nbsp;"strokes": [[[x1, y1], [x2, y2], ...], ...],<br>
                    &nbsp;&nbsp;"stroke_count": 5<br>
                    }
                </div>
                
                <p>For testing, you can use tools like Postman or curl to send POST requests.</p>
            </div>
        </body>
        </html>
        """
        return HttpResponse(html_content)
    
    elif request.method == "POST":
        if not request.FILES.get("image"):
            return JsonResponse({"error": "No image file provided"}, status=400)
            
        try:
            file_obj = request.FILES["image"]
            logger.info(f"Received file: {file_obj.name}")

            # إنشاء مجلد التحميلات إذا لم يكن موجوداً
            upload_dir = os.path.join(settings.MEDIA_ROOT, "uploads")
            os.makedirs(upload_dir, exist_ok=True)
            
            # حفظ الصورة
            file_path = default_storage.save(f"uploads/{file_obj.name}", ContentFile(file_obj.read()))
            abs_path = os.path.join(settings.MEDIA_ROOT, file_path)
            
            logger.info(f"Image saved: {abs_path}")

            # معالجة الصورة
            strokes = process_image(abs_path)

            return JsonResponse({
                "message": "Image processed successfully", 
                "strokes": strokes,
                "stroke_count": len(strokes)
            }, safe=False)
            
        except Exception as e:
            logger.error(f"Error in upload_image: {str(e)}")
            return JsonResponse({"error": f"Server error: {str(e)}"}, status=500)
    
    else:
        return JsonResponse({"error": "Method not allowed"}, status=405)

# --- URLS ---
urlpatterns = [
    path("upload/", upload_image),
]

# --- Runserver ---
if __name__ == "__main__":
    os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
    os.makedirs(os.path.join(settings.MEDIA_ROOT, "uploads"), exist_ok=True)
    
    print("Starting server on http://0.0.0.0:8000")
    print("Upload endpoint: http://0.0.0.0:8000/upload/")
    print("Open the above URL in a browser to see API documentation")
    
    execute_from_command_line(["manage.py", "runserver", "0.0.0.0:8000"])