import os
from src.cca_text_localization import connected_component_analysis

# Step 1: Set paths
project_root = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(project_root, "data", "sample_image.jpg")
output_path = os.path.join(project_root, "output", "results", "result.jpg")

# Step 2: Check if image exists
if not os.path.exists(image_path):
    raise FileNotFoundError(f"Image not found: {image_path}")

# Step 3: Run connected component analysis for text localization
connected_component_analysis(image_path, output_path)

print(f"[INFO] Text localization complete! Result saved at: {output_path}")
