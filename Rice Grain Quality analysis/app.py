from flask import Flask, render_template, request
import cv2
import numpy as np
import base64
import matplotlib.pyplot as plt
import os

app = Flask(__name__)


# ---------------------------
# CLASSIFICATION FUNCTION
# ---------------------------
def get_classification(ratio):
    ratio = round(ratio, 1)

    if ratio >= 3:
        return "Slender"
    elif 2.1 <= ratio < 3:
        return "Medium"
    elif 1.1 <= ratio < 2.1:
        return "Bold"
    elif ratio <= 1:
        return "Round"


# ---------------------------
# DUST CALCULATION
# ---------------------------
def calculate_dust_percentage(img):
    _, binary_dust = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY)
    contours_dust, _ = cv2.findContours(binary_dust, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    total_pixels = img.size
    dust_pixels = sum(cv2.contourArea(cnt) for cnt in contours_dust)

    return (dust_pixels / total_pixels) * 100


# ---------------------------
# MAIN IMAGE PROCESSOR
# ---------------------------
def process_image(img):

    # Binary conversion
    _, binary = cv2.threshold(img, 160, 255, cv2.THRESH_BINARY)

    # Filters
    kernel = np.ones((5, 5), np.float32) / 9
    dst = cv2.filter2D(binary, -1, kernel)

    kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    erosion = cv2.erode(dst, kernel2, iterations=1)
    dilation = cv2.dilate(erosion, kernel2, iterations=1)
    edges = cv2.Canny(dilation, 100, 200)

    # Contours = grains
    contours, _ = cv2.findContours(erosion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    grain_info = []
    grain_counts = {}
    total_ar = 0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        ar = float(w) / h
        if ar < 1:
            ar = 1 / ar

        grain_type = get_classification(ar)
        grain_info.append((round(ar, 2), grain_type))

        grain_counts[grain_type] = grain_counts.get(grain_type, 0) + 1
        total_ar += ar

    avg_ar = round(total_ar / len(contours), 2)

    # Dust %
    dust_percentage = calculate_dust_percentage(img)
    rice_percentage = 100 - dust_percentage

    # ---------------------------
    # PIE CHART (STATIC FOLDER)
    # ---------------------------
    labels = ['Dust %', 'Rice Grain %']
    sizes = [dust_percentage, rice_percentage]

    fig, ax = plt.subplots()
    ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
    ax.axis('equal')

    if not os.path.exists("static"):
        os.makedirs("static")

    pie_path = "static/pie_chart.png"
    plt.savefig(pie_path)
    plt.close()

    # Convert image to Base64
    def to_b64(image):
        _, buffer = cv2.imencode('.jpg', image)
        return base64.b64encode(buffer).decode('utf-8')

    return (
        to_b64(img),
        to_b64(binary),
        to_b64(dst),
        to_b64(erosion),
        to_b64(dilation),
        to_b64(edges),
        grain_info,
        avg_ar,
        grain_counts,
        dust_percentage,
        rice_percentage,
        "pie_chart.png"  # return pie chart name
    )


# ---------------------------
# FLASK ROUTES
# ---------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        image = request.files["image"]
        if image:
            img = cv2.imdecode(np.frombuffer(image.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
            processed_image = process_image(img)

            return render_template("result.html",
                                   processed_image=processed_image,
                                   get_classification=get_classification)

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
