"""
Test script for the /usable_area_detection endpoint
Tests Phases 1-7: preprocessing, roof/obstacle detection, usable area calculation

Usage:
    python test_usable_area.py --roof-type flat --meters-per-pixel 0.1 --image ../image/good.png
    python test_usable_area.py --roof-type tilted --meters-per-pixel 0.15 --image ../image/aui.png

Parameters:
    --roof-type: 'flat' or 'tilted' (required)
    --meters-per-pixel: Scale for area calculation (required)
    --image: Path to input image (required)
"""

import requests
import json
import base64
import argparse
from pathlib import Path
import cv2
import numpy as np

# Configuration
BASE_URL = "http://localhost:8000"
ENDPOINT = "/usable_area_detection"

def encode_image_to_base64(image_path):
    """Convert image file to base64 string"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def test_usable_area_detection(image_path, roof_type, meters_per_pixel):
    """Test the /usable_area_detection endpoint with specified parameters"""
    
    # Check if image file exists
    if not Path(image_path).exists():
        print(f"❌ Error: Image file not found at {image_path}")
        return None
    
    print(f"🚀 Testing /usable_area_detection endpoint")
    print("="*60)
    print(f"📷 Image: {image_path}")
    print(f"🏠 Roof Type: {roof_type}")
    print(f"📏 Scale: {meters_per_pixel} meters/pixel")
    print("="*60)
    
    # Prepare the request with form data and file upload
    try:
        # Prepare form data (using actual endpoint parameters)
        form_data = {
            'meters_per_pixel': str(meters_per_pixel),
            'roof_type': roof_type
        }
        
        # --- Point prompt coordinates for roof and obstacle detection ---
        # Default coordinates for roof points (you can customize these)
        point_prompt_json = '''{
  "roof_point_prompt": [
    [
      162,
      51
    ],
    [
      65,
      47
    ],
    [
      56,
      162
    ],
    [
      97,
      159
    ],
    [
      142,
      98
    ]
  ],
  "roof_point_label": [
    1,
    1,
    1,
    1,
    1
  ],
  "obstacle_point_prompt": [
    [
      58,
      83
    ],
    [
      99,
      79
    ],
    [
      80,
      124
    ],
    [
      111,
      125
    ],
    [
      142,
      148
    ]
  ],
  "obstacle_point_label": [
    1,
    1,
    1,
    1,
    1
  ]
}'''
        
        # Parse and add point prompt data to form
        try:
            point_data = json.loads(point_prompt_json)
            # Convert lists to JSON strings for form fields
            for k, v in point_data.items():
                form_data[k] = json.dumps(v)
            print(f"✅ Added point prompts: {list(point_data.keys())}")
        except Exception as e:
            print(f"⚠️  Warning: Could not parse point prompt JSON. Skipping point prompts. Error: {e}")
        
        # Prepare file
        with open(image_path, 'rb') as image_file:
            files = {'image': ('image.png', image_file, 'image/png')}
            
            print(f"\n📤 Sending request...")
            print(f"   Form data keys: {list(form_data.keys())}")
            
            # Send POST request with files and form data
            response = requests.post(f"{BASE_URL}{ENDPOINT}", data=form_data, files=files)
        
        # Check response status
        if response.status_code == 200:
            result = response.json()
            print("✅ Success! Usable area detection completed.")
            print("\n" + "="*50)
            print("📊 DETAILED RESPONSE:")
            print("="*50)
            
            # Print response structure
            for key, value in result.items():
                if key == "overlay_image":
                    print(f"🖼️  {key}: {len(value)} characters (base64 image)")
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
                    print(f"📝 {key}: {value}")
            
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
                    output_path = f"usable_area_{roof_type}_result.png"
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
                print("⚠️  No visualization image in response")
            
            # Save and display individual SAM masks (0, 1, 2)
            if "sam_masks" in result and result["sam_masks"]:
                print(f"\n🎭 Processing {len(result['sam_masks'])} SAM masks...")
                
                for i, mask_b64 in enumerate(result["sam_masks"]):
                    try:
                        # Decode base64 mask
                        mask_data = base64.b64decode(mask_b64)
                        
                        # Save mask to file
                        mask_output_path = f"sam_mask_{i}_{roof_type}.png"
                        with open(mask_output_path, "wb") as f:
                            f.write(mask_data)
                        
                        print(f"   💾 SAM Mask {i} saved as: {mask_output_path}")
                        
                        # Display mask using cv2
                        try:
                            # Convert bytes to numpy array
                            nparr = np.frombuffer(mask_data, np.uint8)
                            mask_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                            
                            if mask_img is not None:
                                print(f"   🖼️  Displaying SAM Mask {i}...")
                                cv2.imshow(f"SAM Mask {i}", mask_img)
                                cv2.waitKey(2000)  # Display each mask for 2 seconds
                                cv2.destroyAllWindows()
                            else:
                                print(f"   ⚠️  Could not decode SAM mask {i} for display")
                                
                        except Exception as display_error:
                            print(f"   ⚠️  Could not display SAM mask {i}: {display_error}")
                            
                    except Exception as mask_error:
                        print(f"   ❌ Error processing SAM mask {i}: {mask_error}")
                
                # Show which mask was selected as the roof
                selected_mask_idx = result.get('roof_mask_index')
                if selected_mask_idx is not None:
                    print(f"\n✅ Selected roof mask: Mask {selected_mask_idx}")
                    print(f"   📁 File: sam_mask_{selected_mask_idx}_{roof_type}.png")
                else:
                    print(f"\n⚠️  No roof mask index specified")
            else:
                print("⚠️  No SAM masks in response")
            
            return result
            
        else:
            print(f"❌ Error: {response.status_code}")
            print(f"Response: {response.text}")
            return None
            
    except FileNotFoundError:
        print(f"❌ Error: Could not find image file at {image_path}")
        return None
    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to the server. Make sure FastAPI is running.")
        return None
    except Exception as e:
        print(f"❌ Unexpected error: {str(e)}")
        return None

def main():
    """Main function with command-line argument parsing"""
    parser = argparse.ArgumentParser(
        description="Test the /usable_area_detection API endpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python test_usable_area.py --roof-type flat --meters-per-pixel 0.1 --image ../image/good.png
  python test_usable_area.py --roof-type tilted --meters-per-pixel 0.15 --image ../image/aui.png
        """
    )
    
    parser.add_argument('--roof-type', 
                       choices=['flat', 'tilted'], 
                       required=True,
                       help='Roof type: flat or tilted')
    
    parser.add_argument('--meters-per-pixel', 
                       type=float, 
                       required=True,
                       help='Image scale: meters per pixel (e.g., 0.1)')
    
    parser.add_argument('--image', 
                       required=True,
                       help='Path to the input image file')
    
    args = parser.parse_args()
    
    # Validate meters_per_pixel
    if args.meters_per_pixel <= 0:
        print("❌ Error: meters-per-pixel must be positive")
        return
    
    # Run the test
    result = test_usable_area_detection(args.image, args.roof_type, args.meters_per_pixel)
    
    if result:
        print(f"\n{'='*60}")
        print("✅ Test completed successfully!")
        print("Next: Use the extracted values in test_solar_placement.py")
    else:
        print(f"\n{'='*60}")
        print("❌ Test failed!")

if __name__ == "__main__":
    main()
