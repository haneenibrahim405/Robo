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
import base64
from skimage.morphology import skeletonize
from skimage.measure import find_contours # Import find_contours

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if not settings.configured:
    settings.configure(
        DEBUG=True,
        SECRET_KEY="spidy-secret-key-change-this-in-production",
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


def normalize_map(m):
    m = m - m.min()
    if m.max() > 0:
        m = m / m.max()
    return np.square(m)


def compute_saliency_itti(bgr_img, n_levels=6):
    img = bgr_img.astype(np.float32) / 255.0
    B, G, R = cv2.split(img)
    I = (R + G + B) / 3.0

    pyr_I = [I]
    pyr_R = [R]
    pyr_G = [G]
    pyr_B = [B]
    for i in range(1, n_levels):
        pyr_I.append(cv2.pyrDown(pyr_I[i-1]))
        pyr_R.append(cv2.pyrDown(pyr_R[i-1]))
        pyr_G.append(cv2.pyrDown(pyr_G[i-1]))
        pyr_B.append(cv2.pyrDown(pyr_B[i-1]))

    intensity_maps = []
    for c in range(2, 5):
        s = c + 3
        if s < len(pyr_I):
            c_img = pyr_I[c]
            s_img = cv2.resize(pyr_I[s], (c_img.shape[1], c_img.shape[0]), interpolation=cv2.INTER_LINEAR)
            diff = cv2.absdiff(c_img, s_img)
            diff = cv2.resize(diff, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
            intensity_maps.append(normalize_map(diff))

    color_maps = []
    for c in range(2, 5):
        s = c + 3
        if s < len(pyr_R):
            R_c = pyr_R[c]
            G_c = pyr_G[c]
            B_c = pyr_B[c]
            RG = R_c - G_c
            BY = B_c - (R_c + G_c) / 2.0
            RG = cv2.resize(RG, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
            BY = cv2.resize(BY, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
            color_maps.append(normalize_map(np.abs(RG)))
            color_maps.append(normalize_map(np.abs(BY)))

    orientations = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    orient_maps = []
    I_blur = cv2.GaussianBlur((I*255).astype(np.uint8), (5,5), 0).astype(np.float32)/255.0
    for theta in orientations:
        kernel = cv2.getGaborKernel(ksize=(11,11), sigma=2.0, theta=theta, lambd=10.0, gamma=0.5, psi=0)
        filt = cv2.filter2D(I_blur, cv2.CV_32F, kernel)
        filt = np.abs(filt)
        filt = normalize_map(filt)
        orient_maps.append(filt)

    I_map = np.mean(intensity_maps, axis=0) if intensity_maps else np.zeros_like(I)
    C_map = np.mean(color_maps, axis=0) if color_maps else np.zeros_like(I)
    O_map = np.mean(orient_maps, axis=0) if orient_maps else np.zeros_like(I)

    I_map = normalize_map(I_map)
    C_map = normalize_map(C_map)
    O_map = normalize_map(O_map)

    saliency = 0.4 * I_map + 0.3 * C_map + 0.3 * O_map
    saliency = normalize_map(saliency)
    return saliency.astype(np.float32)


def process_image(file_path, paper_w_mm=210, paper_h_mm=297, debug=False):
    try:
        img = cv2.imread(file_path)
        if img is None:
            logger.error(f"Failed to read image: {file_path}")
            return [], None

        h_px, w_px = img.shape[:2]
        logger.info(f"Image dimensions (pixels): {w_px}x{h_px}")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        gray = cv2.bilateralFilter(gray, 9, 75, 75)

        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 9
        )

        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

        # --- Saliency integration ---
        sal = compute_saliency_itti(img)
        thresh_f = (thresh.astype(np.float32) / 255.0)
        enhanced = (thresh_f * (0.5 + sal))
        _, enhanced_bin = cv2.threshold((enhanced*255).astype(np.uint8), 50, 255, cv2.THRESH_BINARY)

        # --- Skeletonization ---
        # Ensure input to skeletonize is boolean
        skeleton = skeletonize(enhanced_bin > 0).astype(np.uint8) * 255

        # Extract and group strokes directly from skeleton pixels
        # Using find_contours to get continuous lines
        strokes_mm = []
        # find_contours returns (row, col) which corresponds to (y, x)
        contours = find_contours(skeleton, 0.5) 
        
        for contour in contours:
            stroke = []
            # Contour points are (row, col) so map to (x, y)
            for y_px, x_px in contour:
                X_mm = (x_px / w_px) * paper_w_mm
                Y_mm = (y_px / h_px) * paper_h_mm
                stroke.append([round(X_mm, 2), round(Y_mm, 2)])
            
            if stroke:
                strokes_mm.append(stroke)

        logger.info(f"Extracted {len(strokes_mm)} strokes from skeleton.")

        # Create the final processed image (skeleton in white on black)
        final_image = cv2.cvtColor(skeleton, cv2.COLOR_GRAY2BGR)
        final_image = cv2.bitwise_not(final_image) # Invert for white lines on black background

        _, buffer = cv2.imencode('.png', final_image)
        processed_image_base64 = base64.b64encode(buffer).decode('utf-8')

        if debug:
            debug_dir = os.path.join(settings.MEDIA_ROOT, "debug")
            os.makedirs(debug_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            cv2.imwrite(os.path.join(debug_dir, f"{base_name}_gray.jpg"), gray)
            cv2.imwrite(os.path.join(debug_dir, f"{base_name}_thresh.jpg"), thresh)
            cv2.imwrite(os.path.join(debug_dir, f"{base_name}_saliency.jpg"), (sal*255).astype(np.uint8))
            cv2.imwrite(os.path.join(debug_dir, f"{base_name}_enhanced.jpg"), enhanced_bin)
            cv2.imwrite(os.path.join(debug_dir, f"{base_name}_skeleton.jpg"), skeleton)
            cv2.imwrite(os.path.join(debug_dir, f"{base_name}_final.jpg"), final_image)
            logger.info(f"Debug images saved to {debug_dir}")

        return strokes_mm, processed_image_base64

    except Exception as e:
        logger.error(f"Error processing image '{file_path}': {str(e)}", exc_info=True)
        return [], None


@csrf_exempt
def upload_image(request):
    if request.method == "GET":
        html_content = """
    <!DOCTYPE html>
    <html>
    <head>
    <title>Ziggy Bot Drawing Test</title>
    <style>
        body {
        font-family: Arial, sans-serif;
        background: #f4f4f9;
        padding: 20px;
        }
        .card {
        background: #fff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
        }
        canvas {
        border: 1px solid #333;
        margin-top: 15px;
        }
        pre {
        background: #272822;
        color: #f8f8f2;
        padding: 10px;
        border-radius: 6px;
        overflow-x: auto;
        }
    </style>
    </head>
    <body>
    <h1>Ziggy Bot Drawing Test</h1>
    <div class="card">
        <form id="uploadForm" enctype="multipart/form-data">
        <input type="file" name="image" accept="image/*" required>
        <button type="submit">Upload & Process</button>
        </form>
    </div>
    
    <div class="card" id="result" style="display:none;">
        <h2>Processed Image</h2>
        <img id="processedImg" src="" alt="Processed Image" style="max-width:300px;">
        
        <h2>Robot Strokes Preview</h2>
        <canvas id="canvas" width="400" height="600"></canvas>
        
        <h2>JSON Response</h2>
        <pre id="jsonOutput"></pre>
    </div>
    
        <script>
            const form = document.getElementById("uploadForm");
            const resultDiv = document.getElementById("result");
            const jsonOutput = document.getElementById("jsonOutput");
            const processedImg = document.getElementById("processedImg");
            const canvas = document.getElementById("canvas");
            const ctx = canvas.getContext("2d");

            form.addEventListener("submit", async (e) => {
                e.preventDefault();
                const formData = new FormData(form);
                const response = await fetch("/upload/", {
                    method: "POST",
                    body: formData
                });
                const data = await response.json();

                resultDiv.style.display = "block";
                jsonOutput.textContent = JSON.stringify(data, null, 2);

                if (data.processed_image) {
                    processedImg.src = "data:image/png;base64," + data.processed_image;
                }

                ctx.clearRect(0, 0, canvas.width, canvas.height);
                ctx.strokeStyle = "blue";
                ctx.lineWidth = 1;
                ctx.lineCap = "round"; // Make line caps rounded for better appearance
                ctx.lineJoin = "round"; // Make line joins rounded

                
                if (data.all_strokes && data.all_strokes.length > 0) {
                    
                    let maxX_mm = 0, maxY_mm = 0;
                    data.all_strokes.forEach(stroke => {
                        stroke.forEach(point => {
                            if (point[0] > maxX_mm) maxX_mm = point[0];
                            if (point[1] > maxY_mm) maxY_mm = point[1];
                        });
                    });

                    // Calculate scale factors to fit drawing within canvas
                    // Add a small padding to prevent drawing exactly at the edge
                    const padding = 10; 
                    const scaleX = (canvas.width - 2 * padding) / maxX_mm;
                    const scaleY = (canvas.height - 2 * padding) / maxY_mm;
                    const scale = Math.min(scaleX, scaleY);

                    // Offset to center the drawing
                    const offsetX = (canvas.width - maxX_mm * scale) / 2;
                    const offsetY = (canvas.height - maxY_mm * scale) / 2;


                    data.all_strokes.forEach(stroke => {
                        if (stroke.length > 0) {
                            ctx.beginPath();
                            // Apply scaling and offset
                            const startX = stroke[0][0] * scale + offsetX;
                            const startY = stroke[0][1] * scale + offsetY;
                            ctx.moveTo(startX, startY);
                            
                            stroke.slice(1).forEach(point => {
                                const x = point[0] * scale + offsetX;
                                const y = point[1] * scale + offsetY;
                                ctx.lineTo(x, y);
                            });
                            ctx.stroke();
                        }
                    });
                } else if (data.strokes && data.strokes.length > 0) {
                    // Fallback for older data.strokes (flattened) if all_strokes is not present
                    // This will still draw as a single continuous line, but at least something will appear
                    let maxX_mm = 0, maxY_mm = 0;
                    data.strokes.forEach(point => {
                        if (point[0] > maxX_mm) maxX_mm = point[0];
                        if (point[1] > maxY_mm) maxY_mm = point[1];
                    });

                    const padding = 10;
                    const scaleX = (canvas.width - 2 * padding) / maxX_mm;
                    const scaleY = (canvas.height - 2 * padding) / maxY_mm;
                    const scale = Math.min(scaleX, scaleY);
                    const offsetX = (canvas.width - maxX_mm * scale) / 2;
                    const offsetY = (canvas.height - maxY_mm * scale) / 2;

                    ctx.beginPath();
                    data.strokes.forEach((point, i) => {
                        const x = point[0] * scale + offsetX;
                        const y = point[1] * scale + offsetY;
                        if (i === 0) {
                            ctx.moveTo(x, y);
                        } else {
                            ctx.lineTo(x, y);
                        }
                    });
                    ctx.stroke();
                }
                // --- End: Corrected Drawing Logic for individual strokes ---

            });
        </script>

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
            
            # Use the new process_image to get grouped strokes
            strokes, processed_image_base64 = process_image(full_abs_path, debug=True)
            
            try:
                os.remove(full_abs_path)
            except OSError:
                pass

            if not strokes:
                return JsonResponse(
                    {
                        "message": "Image processed, but no valid strokes found.",
                        "strokes": [], # Keep for backward compatibility
                        "all_strokes": [], # New field for grouped strokes
                        "stroke_count": 0,
                        "processed_image": processed_image_base64,
                    }
                )

            # Flatten the list of strokes for the original 'strokes' field if needed,
            # but 'all_strokes' will contain the properly grouped data.
            all_flat_strokes = [point for sublist in strokes for point in sublist]

            return JsonResponse(
                {
                    "message": "Image processed successfully",
                    "strokes": all_flat_strokes, # For backward compatibility
                    "all_strokes": strokes,  # This is the key field for the new drawing logic
                    "stroke_count": len(all_flat_strokes), # Total number of points
                    "processed_image": processed_image_base64,
                },
                safe=False,
            )
        except Exception as e:
            logger.error(f"Error in upload_image: {str(e)}", exc_info=True)
            return JsonResponse({"error": f"Internal server error: {str(e)}"}, status=500)
    else:
        return JsonResponse({"error": f"HTTP method '{request.method}' not allowed."}, status=405)


urlpatterns = [
    path("upload/", upload_image),
]

if __name__ == "__main__":
    os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
    os.makedirs(os.path.join(settings.MEDIA_ROOT, "uploads"), exist_ok=True)
    print("=" * 70)
    print("Ziggy Bot Server Starting...")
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