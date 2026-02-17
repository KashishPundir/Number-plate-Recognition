import cv2
import numpy as np
import pytesseract
import urllib.request
import os

print("OpenCV version:", cv2.__version__)

# -------------------------------
# 1. Download Haar Cascade if not present
# -------------------------------
xml_url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_russian_plate_number.xml"
xml_path = "haarcascade_russian_plate_number.xml"

if not os.path.exists(xml_path):
    print("Downloading Haar Cascade file...")
    urllib.request.urlretrieve(xml_url, xml_path)
    print("Download complete!")

# -------------------------------
# 2. Load Cascade
# -------------------------------
plate_cascade = cv2.CascadeClassifier(xml_path)

if plate_cascade.empty():
    print("❌ Error loading cascade")
    exit()

# -------------------------------
# 3. Setup Tesseract OCR
# -------------------------------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# -------------------------------
# 4. Load IMAGE
# -------------------------------
img = cv2.imread(r"C:/Users/Kashish Pundir/Downloads/Car plate 3.jpg")

if img is None:
    print("❌ Error loading image")
    exit()

# Resize image
img = cv2.resize(img, (900, 600))

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# -------------------------------
# 5. Detect plates
# -------------------------------
plates = plate_cascade.detectMultiScale(gray, 1.1, 4)

print("🔍 Plates detected:", len(plates))

detected_plates = []

def fix_indian_plate(text):
    text = text.upper()

    # Remove non-alphanumeric
    import re
    text = re.sub(r'[^A-Z0-9]', '', text)

    # Convert confusing characters
    replacements_digit = {
        'O': '0',
        'Q': '0',
        'D': '0',
        'I': '1',
        'L': '1',
        'Z': '2',
        'S': '9',
        'B': '8',
        'E': '6'
    }

    replacements_letter = {
        '0': 'O',
        '1': 'I',
        '2': 'Z',
        '5': 'S',
        '8': 'B',
        '6': 'G'
    }

    corrected = ""

    for i, ch in enumerate(text):
        # Position based correction
        if i in [0,1,4,5]:   # letter positions
            corrected += replacements_letter.get(ch, ch)
        elif i in [2,3,6,7,8,9]:   # digit positions
            corrected += replacements_digit.get(ch, ch)
        else:
            corrected += ch

    return corrected

for (x, y, w, h) in plates:
    plate_img = img[y:y+h, x:x+w]

    # ---- Improved preprocessing ----
    # Convert to grayscale
    plate_gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

    # Resize for better OCR
    plate_gray = cv2.resize(plate_gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # Bilateral filter to preserve edges
    plate_gray = cv2.bilateralFilter(plate_gray, 11, 17, 17)

    # Edge detection
    edges = cv2.Canny(plate_gray, 30, 200)

    # Threshold
    _, thresh = cv2.threshold(plate_gray, 120, 255, cv2.THRESH_BINARY)


    # ---- OCR configuration ----
    custom_config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'

    text = pytesseract.image_to_string(thresh, config=custom_config)
    text = text.strip()
    text = fix_indian_plate(text)

    print("📄 Detected text:", text)

    if len(text) >= 4:
        detected_plates.append(text)

    # Draw bounding box
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(img, text, (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# -------------------------------
# 6. Create side panel
# -------------------------------
panel = np.zeros((600, 300, 3), dtype=np.uint8)

cv2.putText(panel, "Detected Plates", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

y_offset = 80
for plate in detected_plates:
    cv2.putText(panel, plate, (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    y_offset += 30

# Combine image + panel
combined = np.hstack((img, panel))

# -------------------------------
# 7. Show output
# -------------------------------
cv2.imshow("ANPR Image Detection", combined)
cv2.waitKey(0)
cv2.destroyAllWindows()
