#!/usr/bin/env python3
"""
Simple visualization to check panel string orientation
"""
import cv2
import numpy as np

# Load the current panel_grid.png to analyze
img = cv2.imread('panel_grid.png')
if img is None:
    print("Could not load panel_grid.png")
    exit(1)

print("Current panel_grid.png analysis:")
print(f"Image dimensions: {img.shape}")

# Check for bright blue pixels (our new panel color)
blue_mask = cv2.inRange(img, (100, 0, 0), (255, 100, 100))  # Looking for bright blue
blue_pixels = np.sum(blue_mask > 0)
total_pixels = img.shape[0] * img.shape[1]
blue_ratio = blue_pixels / total_pixels

print(f"Bright blue pixels (solar panels): {blue_pixels} ({blue_ratio*100:.1f}% of image)")

if blue_pixels > 1000:
    print("✅ Solar panels are clearly visible!")
    
    # Find panel contours to analyze orientation
    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"Number of distinct panel shapes found: {len(contours)}")
    
    if contours:
        # Analyze first few panels
        for i, contour in enumerate(contours[:5]):
            rect = cv2.minAreaRect(contour)
            center, (width, height), angle = rect
            print(f"Panel {i}: center=({center[0]:.1f}, {center[1]:.1f}), size=({width:.1f}x{height:.1f}), angle={angle:.1f}°")
    
    # Save the blue mask for visualization
    cv2.imwrite('panel_mask.png', blue_mask)
    print("Panel mask saved as panel_mask.png")
    
else:
    print("❌ Few or no solar panels visible")
    print("The panel color might not be as expected, or panels weren't drawn correctly")

# Create a simple test to show the correct panel orientation concept
print("\nCreating concept diagram...")
concept_img = np.ones((200, 200, 3), dtype=np.uint8) * 50  # Dark background

# Draw concept: South-facing panels in east-west strings
# String 1 (top row)
cv2.rectangle(concept_img, (20, 20), (60, 40), (0, 50, 120), -1)  # Panel 1
cv2.rectangle(concept_img, (60, 20), (100, 40), (0, 50, 120), -1)  # Panel 2
cv2.rectangle(concept_img, (100, 20), (140, 40), (0, 50, 120), -1)  # Panel 3

# String 2 (middle row) - with spacing for shading
cv2.rectangle(concept_img, (20, 60), (60, 80), (0, 50, 120), -1)  # Panel 1
cv2.rectangle(concept_img, (60, 60), (100, 80), (0, 50, 120), -1)  # Panel 2
cv2.rectangle(concept_img, (100, 60), (140, 80), (0, 50, 120), -1)  # Panel 3

# String 3 (bottom row)
cv2.rectangle(concept_img, (20, 100), (60, 120), (0, 50, 120), -1)  # Panel 1
cv2.rectangle(concept_img, (60, 100), (100, 120), (0, 50, 120), -1)  # Panel 2

# Add labels
cv2.putText(concept_img, "East-West Strings", (20, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
cv2.putText(concept_img, "South-Facing Panels", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
cv2.putText(concept_img, "String 1", (150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
cv2.putText(concept_img, "String 2", (150, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
cv2.putText(concept_img, "String 3", (150, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

cv2.imwrite('panel_orientation_concept.png', concept_img)
print("Concept diagram saved as panel_orientation_concept.png")
print("This shows the correct layout: panels face south, strings run east-west")
