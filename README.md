# OCR Text Localization using Connected Component Analysis

A computer vision project that detects and localises text regions in images using **Connected Component Analysis (CCA)** with OpenCV — without relying on deep learning models.

---

## How It Works

The pipeline processes an input image through the following stages:

1. **Grayscale conversion** — simplifies the image for processing
2. **Gaussian blur** — reduces noise before thresholding
3. **Adaptive thresholding** — binarises the image, handling variable lighting conditions
4. **Morphological closing** — merges nearby letters into word-level regions using a horizontal kernel
5. **Connected Component Analysis** — labels all distinct regions in the binary image
6. **Geometric filtering** — keeps only components that match text-like properties (size, aspect ratio, pixel density)
7. **Bounding box drawing** — draws green rectangles around detected text regions

---

## Project Structure

```
ocr-text-localisation/
├── data/
│   └── sample_image.jpg        # Sample input image
├── output/
│   └── results/
│       └── result.jpg          # Output image with text boxes drawn
├── src/
│   └── cca_text_localization.py  # Core CCA logic
├── main.py                     # Entry point
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.x
- Tesseract OCR installed on your system
  - Windows: [Download here](https://github.com/UB-Mannheim/tesseract/wiki)
  - Linux: `sudo apt install tesseract-ocr`

### Installation

```bash
git clone https://github.com/Athish-05/ocr-text-localisation.git
cd ocr-text-localisation
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Run

```bash
python main.py
```

The result image with detected text regions highlighted will be saved to `output/results/result.jpg` and displayed in a window.

---

## Dependencies

```
opencv-python
numpy
matplotlib
pytesseract
```

---

## Filtering Criteria

Components are kept as text candidates if they satisfy all of the following:

| Property | Range |
|---|---|
| Width | 10 – 1000 px |
| Height | 10 – 300 px |
| Aspect ratio (w/h) | 0.2 – 10 |
| Pixel density | 0.1 – 0.9 |

---

## Sample Output

Input image is processed and text regions are highlighted with green bounding boxes, showing the localised text areas detected by the CCA pipeline.

---

## Skills Demonstrated

- Image preprocessing (blur, adaptive thresholding, morphological operations)
- Connected Component Analysis with OpenCV
- Geometric heuristics for text region filtering
- Python project structure and modular code design