#!/usr/bin/env python3
import cv2
import numpy as np
import json
import sys
import os

# Add the app directory to the path
sys.path.insert(0, 'app')

from main import create_panel_grid_visualization

# Load the test image
img = cv2.imread('image/roof2.png')
if img is None:
    print("Could not load roof2.png")
    exit(1)

print(f"Original image dimensions: {img.shape}")

# Create a mock grid result with the same structure as the API response
mock_grid_result = {
    "mode": "landscape",
    "panel_count": 4,
    "panels": [
        {
            "corners": [[50, 50], [100, 50], [100, 80], [50, 80]],
            "center": [75, 65],
            "string_id": 1
        },
        {
            "corners": [[50, 90], [100, 90], [100, 120], [50, 120]],
            "center": [75, 105],
            "string_id": 1
        },
        {
            "corners": [[110, 50], [160, 50], [160, 80], [110, 80]],
            "center": [135, 65],
            "string_id": 2
        },
        {
            "corners": [[110, 90], [160, 90], [160, 120], [110, 120]],
            "center": [135, 105],
            "string_id": 2
        }
    ],
    "panel_strings": [
        {
            "string_id": 1,
            "panels": [
                {
                    "corners": [[50, 50], [100, 50], [100, 80], [50, 80]],
                    "center": [75, 65],
                    "string_id": 1
                },
                {
                    "corners": [[50, 90], [100, 90], [100, 120], [50, 120]],
                    "center": [75, 105],
                    "string_id": 1
                }
            ],
            "panel_count": 2,
            "total_power": 1100
        },
        {
            "string_id": 2,
            "panels": [
                {
                    "corners": [[110, 50], [160, 50], [160, 80], [110, 80]],
                    "center": [135, 65],
                    "string_id": 2
                },
                {
                    "corners": [[110, 90], [160, 90], [160, 120], [110, 120]],
                    "center": [135, 105],
                    "string_id": 2
                }
            ],
            "panel_count": 2,
            "total_power": 1100
        }
    ],
    "string_count": 2,
    "total_power": 2200
}

# Mock usable polygon
usable_poly = [[30, 30], [180, 30], [180, 140], [30, 140]]

print("Calling create_panel_grid_visualization...")
result_img = create_panel_grid_visualization(img, mock_grid_result, usable_poly, show_grid_lines=False)

# Save the result
cv2.imwrite('test_panel_grid.png', result_img)
print("Test panel grid saved as test_panel_grid.png")

# Check if panels were drawn
blue_mask = cv2.inRange(result_img, (35, 35, 70), (55, 55, 90))
blue_pixels = np.sum(blue_mask > 0)
total_pixels = result_img.shape[0] * result_img.shape[1]
blue_ratio = blue_pixels / total_pixels

print(f"Dark blue pixels in test image: {blue_pixels} ({blue_ratio*100:.1f}% of image)")

if blue_pixels > 100:
    print("✅ Solar panels successfully drawn!")
else:
    print("❌ Solar panels not visible - issue with visualization function")
