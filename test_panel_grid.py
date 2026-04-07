#!/usr/bin/env python3
"""
Test script to generate clean panel grid visualization
"""
import cv2
import numpy as np
import json
import requests
import base64

def save_panel_grid_only():
    """Test the panel grid visualization by itself"""
    
    # Make API call
    API_URL = "http://localhost:8000/process-image"
    image_path = "image/roof2.png"
    
    files = {'image': open(image_path, 'rb')}
    data = {
        'roof_type': 'flat',
        'meters_per_pixel': '0.3'
    }
    
    # Add point prompts for roof2.png
    point_prompt_json = '''{
      "roof_point_prompt": [
        [100, 50]
      ],
      "roof_point_label": [1],
      "obstacle_point_prompt": [
        [55, 110]
      ],
      "obstacle_point_label": [1]
    }'''
    
    try:
        point_data = json.loads(point_prompt_json)
        for k, v in point_data.items():
            data[k] = json.dumps(v)
    except Exception as e:
        print("Warning: Could not parse point prompt JSON. Skipping.", e)

    print(f"Sending request to {API_URL} ...")
    response = requests.post(API_URL, files=files, data=data)
    files['image'].close()
    
    if response.status_code == 200:
        result = response.json()
        
        # Print detailed results
        print(f"Usable area: {result.get('usable_area', 0)}")
        print(f"Usable area m2: {result.get('usable_area_m2', 0)}")
        
        # Check solar panel grid results
        solar_grid = result.get('solar_panel_grid', {})
        best_config = solar_grid.get('best_configuration', {})
        print(f"Best config panel count: {best_config.get('panel_count', 0)}")
        print(f"Best config mode: {best_config.get('mode', 'none')}")
        
        # Print obstacles
        obstacles = result.get('obstacles', [])
        print(f"Number of obstacles: {len(obstacles)}")
        for i, obs in enumerate(obstacles):
            print(f"  Obstacle {i}: type={obs.get('type')}, area_ratio={obs.get('area_ratio', 0):.3f}")
        
        # Save ONLY the panel grid image
        if 'panel_grid_image' in result and result['panel_grid_image']:
            grid_image_data = base64.b64decode(result['panel_grid_image'])
            grid_image_path = 'clean_panel_grid.png'
            with open(grid_image_path, 'wb') as f:
                f.write(grid_image_data)
            print(f"Clean panel grid saved as {grid_image_path}")
            
            # Also save the original image for comparison
            original_img = cv2.imread(image_path)
            cv2.imwrite('original_roof2.png', original_img)
            print("Original image saved as original_roof2.png")
            
        else:
            print("No panel_grid_image in response")
    else:
        print(f"Error: {response.status_code}")
        print(response.text)

if __name__ == "__main__":
    save_panel_grid_only()
