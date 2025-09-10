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
import uuid 


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if not settings.configured:
    settings.configure(
        DEBUG=True,
        SECRET_KEY="ziggy-secret-key-change-this-in-production",
        ROOT_URLCONF=__name__,
        ALLOWED_HOSTS=["*", "127.0.0.1", "localhost"],
        INSTALLED_APPS=[
            "django.contrib.contenttypes",
        ],
        MIDDLEWARE=[
            "django.middleware.common.CommonMiddleware",
            "django.middleware.csrf.CsrfViewMiddleware",
            "django.middleware.clickjacking.XFrameOptionsMiddleware",
        ],
        CORS_ALLOW_ALL_ORIGINS=True,
        CORS_ALLOW_METHODS=["POST"],
        MEDIA_URL="/media/",
        MEDIA_ROOT=os.path.join(BASE_DIR, "media"),
        STATIC_URL="/static/",
    )

django.setup()


def process_image(file_path, paper_w_mm=210, paper_h_mm=297, debug=False):
    """
    Process image into fine, clean strokes scaled to paper dimensions.
    If debug=True, saves intermediate images (gray, thresh, edges, contours).
    """
    try:
        img = cv2.imread(file_path)
        if img is None:
            logger.error(f"Failed to read image: {file_path}")
            return []

        h_px, w_px = img.shape[:2]
        logger.info(f"Image dimensions (pixels): {w_px}x{h_px}")

        # --- Preprocessing ---
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Histogram equalization (better contrast)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # Noise reduction
        gray = cv2.bilateralFilter(gray, 9, 75, 75)

        # Adaptive threshold
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 9
        )


        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Edge detection
        edges = cv2.Canny(thresh, 50, 150)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        logger.info(f"Found {len(contours)} raw contours.")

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

            if len(stroke) >= 2:
                processed_strokes.append(stroke)


        logger.info(f"Extracted {len(processed_strokes)} refined strokes.")

            

        # --- Debug Visualization ---
        if debug:
            debug_dir = os.path.join(settings.MEDIA_ROOT, "debug")
            os.makedirs(debug_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(file_path))[0]

            cv2.imwrite(os.path.join(debug_dir, f"{base_name}_gray.jpg"), gray)
            cv2.imwrite(os.path.join(debug_dir, f"{base_name}_thresh.jpg"), thresh)
            cv2.imwrite(os.path.join(debug_dir, f"{base_name}_edges.jpg"), edges)

            debug_contours = img.copy()
            cv2.drawContours(debug_contours, contours, -1, (0, 255, 0), 2)
            cv2.imwrite(os.path.join(debug_dir, f"{base_name}_contours.jpg"), debug_contours)

            logger.info(f"Debug images saved to {debug_dir}")

        return processed_strokes

    except Exception as e:
        logger.error(f"Error processing image '{file_path}': {str(e)}", exc_info=True)
        return []


@csrf_exempt
def upload_image(request):
    """
    API endpoint to upload an image, process it, and return coordinate data.
    """
    if request.method == "GET":
        html_content = """
        <!DOCTYPE html>
        <html>
        <head><title>Ziggy Bot Upload API</title></head>
        <body>
            <h1>Ziggy Bot Upload API</h1>
            <p>Send a POST request with 'image' file to process it.</p>
            <p>Example: <code>curl -X POST -F "image=@/path/to/image.jpg" http://127.0.0.1:8000/upload/</code></p>
        </body>
        </html>
        """
        return HttpResponse(html_content)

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

            logger.info(f"Image saved temporarily at: {full_abs_path}")


            strokes = process_image(full_abs_path, debug=True)

            # --- Clean up temp file ---
            try:
                os.remove(full_abs_path)
            except OSError:
                pass

            if not strokes:
                return JsonResponse(
                    {
                        "message": "Image processed, but no valid strokes found.",
                        "strokes": [],
                        "stroke_count": 0,
                    }
                )

            return JsonResponse(
                {"message": "Image processed successfully", "strokes": strokes, "stroke_count": len(strokes)},
                safe=False,
            )

        except Exception as e:
            logger.error(f"Error in upload_image: {str(e)}", exc_info=True)
            return JsonResponse({"error": f"Internal server error: {str(e)}"}, status=500)

    else:
        return JsonResponse({"error": f"HTTP method '{request.method}' not allowed."}, status=405)


# --- URLS ---
urlpatterns = [
    path("upload/", upload_image),
]

if __name__ == "__main__":
    os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
    os.makedirs(os.path.join(settings.MEDIA_ROOT, "uploads"), exist_ok=True)

    print("=" * 70)
    print("🚀 Ziggy Bot Server Starting...")
    print("=" * 70)

    try:
        import socket

        hostname = socket.gethostname()
        local_ip = socket.gethostbyname(hostname)
        print(f"    - http://{local_ip}:8000/upload/")
    except Exception:
        print("Could not determine local IP.")

    try:
        execute_from_command_line(["manage.py", "runserver", "0.0.0.0:8000"])
    except KeyboardInterrupt:
        print("\nServer stopped by user.")
