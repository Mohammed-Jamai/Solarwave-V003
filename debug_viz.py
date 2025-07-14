#!/usr/bin/env python3
import cv2
import numpy as np
from typing import Dict, List

def debug_panel_grid_visualization(img: np.ndarray, grid_result: Dict, usable_poly: List[List[int]], show_grid_lines: bool = True) -> np.ndarray:
    """Debug version of create_panel_grid_visualization."""
    
    print(f"Debug - Input image shape: {img.shape}")
    print(f"Debug - Grid result keys: {list(grid_result.keys()) if grid_result else 'None'}")
    print(f"Debug - Panel count: {grid_result.get('panel_count', 'N/A') if grid_result else 'N/A'}")
    
    if not grid_result:
        print("Debug - No grid_result provided, returning original image")
        return img.copy()
        
    panel_count = grid_result.get("panel_count", 0)
    if panel_count == 0:
        print("Debug - Panel count is 0, returning original image")
        return img.copy()
    
    print(f"Debug - Processing {panel_count} panels")
    
    vis_img = img.copy()
    
    # Define realistic solar panel colors
    panel_colors = [
        (45, 45, 80),    # Dark blue-gray (realistic solar panel color)
        (40, 40, 75),    # Slightly darker variation
        (50, 50, 85),    # Slightly lighter variation
    ]
    
    # Draw solar panel strings with realistic appearance
    panel_strings = grid_result.get("panel_strings", [])
    print(f"Debug - Panel strings: {len(panel_strings)}")
    
    if panel_strings:
        for string_idx, string_data in enumerate(panel_strings):
            print(f"Debug - Processing string {string_idx} with {len(string_data.get('panels', []))} panels")
            # Use consistent dark blue color for all panels (realistic)
            base_color = panel_colors[0]
            
            # Draw all panels in this string
            for panel_idx, panel in enumerate(string_data["panels"]):
                corners = np.array(panel["corners"], dtype=np.int32)
                print(f"Debug - Drawing panel {panel_idx} with corners: {corners}")
                
                # Create realistic solar panel appearance
                # 1. Fill with dark blue (solar cell color)
                cv2.fillPoly(vis_img, [corners], base_color)
                
                # 2. Add panel frame (dark gray border)
                cv2.polylines(vis_img, [corners], True, (30, 30, 30), 3)
    
    else:
        # Fallback: draw individual panels if string data not available
        base_color = panel_colors[0]
        panels = grid_result.get("panels", [])
        print(f"Debug - Fallback: drawing {len(panels)} individual panels")
        
        for i, panel in enumerate(panels):
            corners = np.array(panel["corners"], dtype=np.int32)
            print(f"Debug - Drawing individual panel {i} with corners: {corners}")
            
            # Create realistic solar panel appearance
            cv2.fillPoly(vis_img, [corners], base_color)
            cv2.polylines(vis_img, [corners], True, (30, 30, 30), 3)
    
    print("Debug - Panel drawing complete")
    return vis_img

# Test with roof2.png
img = cv2.imread('image/roof2.png')
if img is None:
    print("Could not load roof2.png")
    exit(1)

# Create a simple test case
test_grid = {
    "panel_count": 2,
    "panels": [
        {"corners": [[50, 50], [100, 50], [100, 80], [50, 80]]},
        {"corners": [[50, 90], [100, 90], [100, 120], [50, 120]]}
    ],
    "panel_strings": [
        {
            "panels": [
                {"corners": [[50, 50], [100, 50], [100, 80], [50, 80]]},
                {"corners": [[50, 90], [100, 90], [100, 120], [50, 120]]}
            ]
        }
    ]
}

result = debug_panel_grid_visualization(img, test_grid, [])
cv2.imwrite('debug_panel_grid.png', result)

# Check if panels were drawn
blue_mask = cv2.inRange(result, (35, 35, 70), (55, 55, 90))
blue_pixels = np.sum(blue_mask > 0)
print(f"Blue pixels found: {blue_pixels}")

if blue_pixels > 100:
    print("✅ Panels successfully drawn!")
else:
    print("❌ Panels not visible")
