"""
Test script for the /usable_area_detection endpoint
Tests Phases 1-7: preprocessing, roof/obstacle detection, usable area calculation
"""

import requests
import json
import base64
from pathlib import Path
import cv2
import numpy as np

# Configuration
BASE_URL = "http://localhost:8000"
ENDPOINT = "/usable_area_detection"
IMAGE_PATH = "../image/aui.png"  # Adjust path as needed

def encode_image_to_base64(image_path):
    """Convert image file to base64 string"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def test_usable_area_detection():
    """Test the /usable_area_detection endpoint"""
    
    # Check if image file exists
    if not Path(IMAGE_PATH).exists():
        print(f"Error: Image file not found at {IMAGE_PATH}")
        return None
    
    # Prepare the request with form data and file upload
    try:
        # Prepare form data (using actual endpoint parameters)
        form_data = {
            'meters_per_pixel': '0.1',  # Scale for area calculation
            'relaxed_filtering': 'False',
            'roof_type': 'flat',
            'disable_preprocessing': 'False'
        }
        
        # --- USER: Point prompt coordinates for roof and obstacle detection ---
        # Example coordinates for roof points (you can customize these)
        point_prompt_json = '''{
  "roof_point_prompt": [[220,87],[163,163],[110,247],[184,299],[240,230],[302,135]],
  "roof_point_label": [1,1,1,1,1,1],
  "obstacle_point_prompt": [[23,332],[77,374]], 
 "obstacle_point_label":[1,1] 
}'''
        
        # Parse and add point prompt data to form
        try:
            point_data = json.loads(point_prompt_json)
            # Convert lists to JSON strings for form fields
            for k, v in point_data.items():
                form_data[k] = json.dumps(v)
            print(f"Added point prompts: {list(point_data.keys())}")
        except Exception as e:
            print(f"Warning: Could not parse point prompt JSON. Skipping point prompts. Error: {e}")
        
        # Prepare file
        with open(IMAGE_PATH, 'rb') as image_file:
            files = {'image': ('image.png', image_file, 'image/png')}
            
            print("Sending request to /usable_area_detection endpoint...")
            print(f"Image file: {IMAGE_PATH}")
            print(f"Form data keys: {list(form_data.keys())}")
            
            # Send POST request with files and form data
            response = requests.post(f"{BASE_URL}{ENDPOINT}", data=form_data, files=files)
        
        # Check response status
        if response.status_code == 200:
            result = response.json()
            print("✅ Success! Usable area detection completed.")
            print("\n" + "="*50)
            print("RESPONSE SUMMARY:")
            print("="*50)
            
            # Print response structure
            print("\n📊 DETAILED RESPONSE:")
            for key, value in result.items():
                if key == "overlay_image":
                    print(f"�️  {key}: {len(value)} characters (base64 image)")
                elif key == "roof_mask_image":
                    print(f"🎭 {key}: {len(value)} characters (base64 roof mask)")
                elif key == "sam_masks":
                    print(f"🎯 {key}: {len(value)} SAM masks")
                elif isinstance(value, list) and len(value) > 0:
                    if key == "roof_polygon":
                        print(f"🏠 {key}: {len(value)} points")
                        if len(value) > 0:
                            print(f"    First point: {value[0]}")
                    elif key == "obstacles":
                        print(f"🚧 {key}: {len(value)} obstacles found")
                        for i, obs in enumerate(value):
                            print(f"    Obstacle {i+1}: {obs.get('type', 'unknown')} ({obs.get('area_ratio', 0)*100:.1f}% of roof)")
                    elif key == "usable_polygon":
                        print(f"☀️  {key}: {len(value)} points (usable area)")
                    else:
                        print(f"📋 {key}: {len(value)} items")
                elif isinstance(value, (int, float)):
                    if key == "usable_area":
                        print(f"📏 {key}: {value:.2f} pixels")
                    elif key == "usable_area_m2":
                        print(f"📐 {key}: {value:.2f} m²" if value else "None")
                    elif key == "facade_reduction_ratio":
                        print(f"🏗️  {key}: {value:.1%}")
                    else:
                        print(f"📊 {key}: {value}")
                else:
                    print(f"� {key}: {value}")
            
            # Additional analysis
            if result.get('roof_polygon') and result.get('usable_polygon'):
                roof_area = len(result['roof_polygon']) if result['roof_polygon'] else 0
                usable_area = result.get('usable_area', 0)
                if usable_area > 0:
                    efficiency = (usable_area / max(roof_area, 1)) * 100
                    print(f"\n⚡ USABILITY ANALYSIS:")
                    print(f"   Roof Detection: {'✅ Success' if roof_area > 0 else '❌ Failed'}")
                    print(f"   Obstacles Found: {len(result.get('obstacles', []))}")
                    print(f"   Usable Area Efficiency: {efficiency:.1f}%")
                    print(f"   Facade Filtering: {'Applied' if result.get('facade_filtering_applied') else 'Skipped'}")
                    if result.get('facade_reduction_ratio', 0) > 0:
                        print(f"   Facade Reduction: {result['facade_reduction_ratio']:.1%}")
            
            # Extract key values for manual transfer to solar_panel_placement
            print("\n" + "="*50)
            print("VALUES FOR /solar_panel_placement:")
            print("="*50)
            print("Copy these values to use in test_solar_placement.py:")
            print(f"roof_polygon = {json.dumps(result.get('roof_polygon', []))}")
            print(f"obstacles = {json.dumps(result.get('obstacles', []))}")
            print(f"usable_polygon = {json.dumps(result.get('usable_polygon', []))}")
            print(f"usable_area = {result.get('usable_area', 0)}")
            roof_area_calc = result.get('usable_area', 0) * 1.2  # Estimate roof area as 120% of usable area
            print(f"roof_area = {roof_area_calc}  # Estimated")
            
            # Save and display visualization image if available
            if "overlay_image" in result and result["overlay_image"]:
                try:
                    # Decode base64 image
                    image_data = base64.b64decode(result["overlay_image"])
                    
                    # Save image to file
                    output_path = "usable_area_result.png"
                    with open(output_path, "wb") as f:
                        f.write(image_data)
                    
                    print(f"\n🖼️  Visualization saved as: {output_path}")
                    
                    # Also try to display the image using cv2 if possible
                    try:
                        # Convert bytes to numpy array
                        nparr = np.frombuffer(image_data, np.uint8)
                        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                        
                        if img is not None:
                            print("🖼️  Displaying result image...")
                            cv2.imshow("Usable Area Detection Result", img)
                            cv2.waitKey(3000)  # Display for 3 seconds
                            cv2.destroyAllWindows()
                        else:
                            print("⚠️  Could not decode image for display")
                            
                    except Exception as display_error:
                        print(f"⚠️  Could not display image: {display_error}")
                        
                except Exception as save_error:
                    print(f"❌ Error saving visualization: {save_error}")
            else:
                print("⚠️  No overlay image in response")
            
            return result
            
        else:
            print(f"❌ Error: {response.status_code}")
            print(f"Response: {response.text}")
            return None
            
    except FileNotFoundError:
        print(f"❌ Error: Could not find image file at {IMAGE_PATH}")
        return None
    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to the server. Make sure FastAPI is running.")
        return None
    except Exception as e:
        print(f"❌ Unexpected error: {str(e)}")
        return None

def test_with_different_parameters():
    """Test the endpoint with different parameter configurations"""
    
    if not Path(IMAGE_PATH).exists():
        print(f"Error: Image file not found at {IMAGE_PATH}")
        return
    
    # Test configurations
    test_configs = [
        {
            "name": "Relaxed Filtering",
            "params": {
                "meters_per_pixel": "0.1",
                "relaxed_filtering": "True",
                "roof_type": "flat",
                "disable_preprocessing": "False",
                "roof_point_prompt": json.dumps([[50, 100], [150, 50], [150, 150]]),
                "roof_point_label": json.dumps([1, 1, 1])
            }
        },
        {
            "name": "Tilted Roof Type", 
            "params": {
                "meters_per_pixel": "0.15",
                "relaxed_filtering": "False",
                "roof_type": "tilted",
                "disable_preprocessing": "False",
                "roof_point_prompt": json.dumps([[75, 75], [125, 125]]),
                "roof_point_label": json.dumps([1, 1])
            }
        },
        {
            "name": "No Preprocessing + Obstacle Detection",
            "params": {
                "meters_per_pixel": "0.1",
                "relaxed_filtering": "False", 
                "roof_type": "flat",
                "disable_preprocessing": "True",
                "roof_point_prompt": json.dumps([[100, 100]]),
                "roof_point_label": json.dumps([1]),
                "obstacle_point_prompt": json.dumps([[120, 120], [80, 80]]),
                "obstacle_point_label": json.dumps([1, 1])
            }
        }
    ]
    
    for config in test_configs:
        print(f"\n{'='*60}")
        print(f"TESTING: {config['name']}")
        print(f"{'='*60}")
        
        try:
            with open(IMAGE_PATH, 'rb') as image_file:
                files = {'image': ('image.png', image_file, 'image/png')}
                response = requests.post(f"{BASE_URL}{ENDPOINT}", data=config["params"], files=files)
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ {config['name']} - Success!")
                print(f"   Configuration: {json.dumps(config['params'], indent=6)}")
                print(f"   Roof Area: {result.get('usable_area', 0) * 1.2:.2f} (estimated)")  # Estimate roof area
                print(f"   Usable Area: {result.get('usable_area', 0):.2f}")
                print(f"   Usable Area (m²): {result.get('usable_area_m2', 'N/A')}")
                print(f"   Obstacles Found: {len(result.get('obstacles', []))}")
                if result.get('usable_area', 0) > 0:
                    usable_percentage = (result.get('usable_area', 0) / max(result.get('usable_area', 1) * 1.2, 1)) * 100
                    print(f"   Usable Percentage: ~{usable_percentage:.1f}%")
                print(f"   Facade Filtering: {'Applied' if result.get('facade_filtering_applied') else 'Skipped'}")
                if result.get('facade_reduction_ratio'):
                    print(f"   Facade Reduction: {result.get('facade_reduction_ratio'):.1%}")
                print(f"   Roof Type: {result.get('roof_type', 'N/A')}")
                
                # Save test-specific visualization
                if result.get('overlay_image'):
                    test_image_path = f"usable_area_{config['name'].lower().replace(' ', '_')}.png"
                    try:
                        image_data = base64.b64decode(result['overlay_image'])
                        with open(test_image_path, "wb") as f:
                            f.write(image_data)
                        print(f"   💾 Saved visualization: {test_image_path}")
                    except Exception as save_error:
                        print(f"   ⚠️  Could not save test image: {save_error}")
            else:
                print(f"❌ {config['name']} - Failed: {response.status_code}")
                print(f"   Configuration: {json.dumps(config['params'], indent=6)}")
                try:
                    error_response = response.json()
                    print(f"   Error: {error_response}")
                except:
                    print(f"   Error: {response.text[:200]}...")
                
        except Exception as e:
            print(f"❌ {config['name']} - Error: {str(e)}")

if __name__ == "__main__":
    print("🚀 Testing /usable_area_detection endpoint")
    print("="*60)
    
    # Test basic functionality
    result = test_usable_area_detection()
    
    # Test with different parameters
    if result:
        print(f"\n{'='*60}")
        print("🔧 Testing with different parameter configurations...")
        test_with_different_parameters()
    
    print(f"\n{'='*60}")
    print("📝 Test completed!")
    print("Next: Use the extracted values in test_solar_placement.py")
