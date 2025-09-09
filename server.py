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
import uuid 


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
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
            'django.middleware.common.CommonMiddleware',
            'django.middleware.csrf.CsrfViewMiddleware',
            'django.middleware.clickjacking.XFrameOptionsMiddleware',
        
        ],

        CORS_ALLOW_ALL_ORIGINS=True, 
        CORS_ALLOW_METHODS=['POST'], 
        MEDIA_URL="/media/",
        MEDIA_ROOT=os.path.join(BASE_DIR, "media"),
        STATIC_URL="/static/",
    )

django.setup()

def process_image(file_path, paper_w_mm=210, paper_h_mm=297):
    """
    Processes an image to extract contours and scale them to paper dimensions.

    Args:
        file_path (str): The absolute path to the image file.
        paper_w_mm (int): The target width of the paper in millimeters (default A4 width).
        paper_h_mm (int): The target height of the paper in millimeters (default A4 height).

    Returns:
        list: A list of strokes, where each stroke is a list of [x, y] coordinate pairs.
              Returns an empty list if an error occurs.
    """
    try:
        img = cv2.imread(file_path)
        if img is None:
            logger.error(f"Failed to read image: {file_path}")
            return []

        h_px, w_px = img.shape[:2]
        logger.info(f"Image dimensions (pixels): {w_px}x{h_px}")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, 50, 150)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        logger.info(f"Found {len(contours)} raw contours.")

        processed_strokes = []
        for i, cnt in enumerate(contours):

            min_contour_area = 10 
            if cv2.contourArea(cnt) < min_contour_area:
                continue

            
            stroke = []
            for p in cnt:
                x_px, y_px = p[0]
           
                X_mm = (x_px / w_px) * paper_w_mm
                Y_mm = (y_px / h_px) * paper_h_mm
                stroke.append([round(X_mm, 2), round(Y_mm, 2)])

            
            min_stroke_points = 3 
            if len(stroke) >= min_stroke_points:
                processed_strokes.append(stroke)

        logger.info(f"Extracted {len(processed_strokes)} valid strokes.")
        return processed_strokes

    except Exception as e:
        logger.error(f"Error processing image '{file_path}': {str(e)}", exc_info=True) # Log traceback
        return []


@csrf_exempt
def upload_image(request):
    """
    API endpoint to upload an image, process it, and return coordinate data.
    Accepts POST requests with a multipart/form-data payload containing an 'image' field.
    """
    if request.method == "GET":

        html_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Ziggy Bot Upload API</title>
            <style>
                body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 40px; line-height: 1.6; color: #333; background-color: #f4f7f6; }
                .container { max-width: 800px; margin: 20px auto; padding: 30px; background-color: #fff; border-radius: 8px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); }
                h1 { color: #2c3e50; text-align: center; margin-bottom: 30px; }
                h2 { color: #34495e; border-bottom: 2px solid #ecf0f1; padding-bottom: 5px; margin-top: 25px; }
                .code { background: #e8f6f3; padding: 15px; border-radius: 5px; font-family: 'Consolas', 'Monaco', monospace; font-size: 0.9em; overflow-x: auto; }
                .code span { display: block; margin-bottom: 5px; }
                .response-example { background: #fdf9e7; padding: 15px; border-radius: 5px; font-family: 'Consolas', 'Monaco', monospace; font-size: 0.9em; margin-top: 15px;}
                .response-example strong { color: #c0392b;}
                p { margin-bottom: 15px; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Ziggy Bot Upload API</h1>
                <p>This API processes uploaded images by detecting edges and converting them into scalable coordinate data, simulating strokes on a virtual paper.</p>
                
                <h2>How to Use</h2>
                <p>Send a <strong>POST</strong> request to this endpoint with your image file:</p>
                <div class="code">
                    <span>POST /upload/</span>
                    <span>Content-Type: multipart/form-data</span>
                    <span>Body: image file (form field name: <strong>"image"</strong>)</span>
                </div>
                
                <h2>Example using <code>curl</code>:</h2>
                <div class="code">
                    curl -X POST -F "image=@/path/to/your/image.jpg" http://your-server-ip:8000/upload/
                </div>

                <h2>Successful Response Format:</h2>
                <div class="response-example">
                    {<br>
                    &nbsp;&nbsp;"message": "Image processed successfully",<br>
                    &nbsp;&nbsp;"strokes": [<br>
                    &nbsp;&nbsp;&nbsp;&nbsp;[[x1_mm, y1_mm], [x2_mm, y2_mm], ...], <em>// Stroke 1 coordinates</em><br>
                    &nbsp;&nbsp;&nbsp;&nbsp;[...], <em>// Stroke 2 coordinates</em><br>
                    &nbsp;&nbsp;],<br>
                    &nbsp;&nbsp;"stroke_count": 5 <em>// Total number of strokes found</em><br>
                    }
                </div>
                <p>Error responses will be in JSON format with an <code>"error"</code> key.</p>
                <p><strong>Note:</strong> For development purposes, CORS is set to allow all origins. Adjust for production environments.</p>
            </div>
        </body>
        </html>
        """
        return HttpResponse(html_content)
    
    elif request.method == "POST":
        if not request.FILES.get("image"):
            logger.warning("POST request received without an 'image' file.")
            return JsonResponse({"error": "No image file provided in the request. Please use 'multipart/form-data' and a field named 'image'."}, status=400)
            
        try:
            file_obj = request.FILES["image"]
            logger.info(f"Received file: '{file_obj.name}' ({file_obj.size} bytes)")

            ext = os.path.splitext(file_obj.name)[1]
            unique_filename = f"{uuid.uuid4()}{ext}"
            
        
            upload_dir = os.path.join(settings.MEDIA_ROOT, "uploads")
            os.makedirs(upload_dir, exist_ok=True)
            
           
            file_path_relative = f"uploads/{unique_filename}"
            abs_path = default_storage.save(file_path_relative, ContentFile(file_obj.read()))
            full_abs_path = os.path.join(settings.MEDIA_ROOT, abs_path)
            
            logger.info(f"Image saved temporarily at: {full_abs_path}")


            strokes = process_image(full_abs_path)

            try:
                os.remove(full_abs_path)
                logger.info(f"Removed temporary image file: {full_abs_path}")
            except OSError as e:
                logger.error(f"Error removing temporary file {full_abs_path}: {e}")

            if not strokes:
                logger.warning(f"No strokes were extracted from image: {file_obj.name}")
                return JsonResponse({
                    "message": "Image processed, but no valid strokes found.",
                    "strokes": [],
                    "stroke_count": 0
                })

            return JsonResponse({
                "message": "Image processed successfully", 
                "strokes": strokes,
                "stroke_count": len(strokes)
            }, safe=False) 
            
        except Exception as e:
            logger.error(f"An unexpected error occurred in upload_image: {str(e)}", exc_info=True)
            return JsonResponse({"error": f"Internal server error during image processing: {str(e)}"}, status=500)
    
    else:
       
        return JsonResponse({"error": f"HTTP method '{request.method}' not allowed for this endpoint."}, status=405)


urlpatterns = [
    path("upload/", upload_image),
]


if __name__ == "__main__":
   
    os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
    os.makedirs(os.path.join(settings.MEDIA_ROOT, "uploads"), exist_ok=True)
    
    print("=" * 70)
    print("Ziggy Bot Server Starting")
    print("=" * 70)
    
    print("Access the API from your browser or tools like Postman/curl:")
    print("  - For documentation (GET):")
    print("    - http://localhost:8000/upload/")
    print("    - http://127.0.0.1:8000/upload/")
    
    try:
        import socket
        hostname = socket.gethostname()
        local_ip = socket.gethostbyname(hostname)
        if local_ip != '127.0.0.1':
            print(f"    - http://{local_ip}:8000/upload/ (on your local network)")
    except Exception as e:
        logger.warning(f"Could not determine local IP: {e}")
        print("    - Could not automatically determine local network IP address.")

    print("\n  - For uploading images (POST):")
    print("    - Send POST requests to:")
    print("      - http://localhost:8000/upload/")
    print("      - http://127.0.0.1:8000/upload/")
    print(f"      - http://{local_ip}:8000/upload/ (if IP detected)")
    print("\nImportant:")
    print("  - Ensure your device and the client making requests are on the same network.")
    print("  - You might need to configure your firewall to allow incoming connections on port 8000.")
    print("=" * 70)
    

    try:
        execute_from_command_line(["manage.py", "runserver", "0.0.0.0:8000"])
    except KeyboardInterrupt:
        print("\nServer stopped by user.")
    except Exception as e:
        logger.critical(f"Failed to start Django development server: {e}", exc_info=True)