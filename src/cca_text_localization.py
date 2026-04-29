import cv2
import numpy as np

def connected_component_analysis(image_path, output_path="output/result.jpg"):
    """
    Performs text localization using Connected Component Analysis (CCA).

    Args:
        image_path (str): Path to input image.
        output_path (str): Path to save output image with text boxes.

    Returns:
        None. Saves and shows image with text boxes.
    """
    # Step 1: Read the image
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Cannot open image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 2: Denoise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Step 3: Binarize (adaptive threshold works for various backgrounds)
    binary = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        25, 15
    )

    # Step 4: Morphological closing to merge nearby letters into words
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    morph = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Step 5: Connected Components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(morph, 8, cv2.CV_32S)
    print(f"[INFO] Total components detected: {num_labels - 1}")

    # Step 6: Filter components to keep likely text regions
    for i in range(1, num_labels):  # skip background
        x, y, w, h, area = stats[i]

        aspect_ratio = w / float(h)
        density = cv2.countNonZero((labels == i).astype("uint8")[y:y+h, x:x+w]) / (w * h)

        # Filter by geometric properties
        if (10 < w < 1000 and 10 < h < 300 and 0.2 < aspect_ratio < 10 and 0.1 < density < 0.9):
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Step 7: Save and show the result
    cv2.imwrite(output_path, image)
    cv2.imshow("Text Localization", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
