"""
Test script for facade filtering functionality
"""

import cv2
import numpy as np
import sys
import os
from pathlib import Path

# Add the app directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'app'))

from facade_filter import FacadeFilter, apply_facade_filter_to_sam_mask


def test_facade_filter():
    """Test the facade filter on sample images"""
    
    # Initialize the facade filter
    facade_filter = FacadeFilter(
        pattern_threshold=0.6,
        min_roof_area=300,
        texture_window_size=24
    )
    
    # Test on sample images
    image_dir = Path(__file__).parent / "image"
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    
    sample_images = ["roof1.png", "good.png", "great.png", "nice.png"]
    
    for image_name in sample_images:
        image_path = image_dir / image_name
        
        if not image_path.exists():
            print(f"Image {image_name} not found, skipping...")
            continue
        
        print(f"\nProcessing {image_name}...")
        
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Could not load {image_name}")
            continue
        
        print(f"Image shape: {image.shape}")
        
        # Apply facade filtering
        roof_mask, analysis_info = facade_filter.filter_facades(image)
        
        # Print analysis results
        print(f"Analysis results for {image_name}:")
        print(f"  - Roof areas found: {analysis_info['roof_areas_count']}")
        print(f"  - Total roof area: {analysis_info['total_roof_area']} pixels")
        print(f"  - Roof coverage ratio: {analysis_info['roof_coverage_ratio']:.3f}")
        
        # Create visualization
        viz_image = facade_filter.visualize_analysis(image, roof_mask, analysis_info)
        
        # Save results
        base_name = image_path.stem
        
        # Save roof mask
        roof_mask_path = output_dir / f"{base_name}_roof_mask.png"
        cv2.imwrite(str(roof_mask_path), (roof_mask * 255).astype(np.uint8))
        
        # Save visualization
        viz_path = output_dir / f"{base_name}_analysis.png"
        cv2.imwrite(str(viz_path), cv2.cvtColor(viz_image, cv2.COLOR_RGB2BGR))
        
        # Create overlay image
        overlay = image.copy()
        overlay[roof_mask] = [0, 255, 0]  # Green for detected roofs
        overlay_path = output_dir / f"{base_name}_overlay.png"
        cv2.imwrite(str(overlay_path), overlay)
        
        print(f"  - Results saved to {output_dir}")


def test_with_sam_integration():
    """Test facade filter integration with SAM masks"""
    
    print("\nTesting SAM integration...")
    
    # Check if we have existing mask files
    mask_files = ["mask_0.png", "mask_1.png", "mask_2.png"]
    
    for mask_file in mask_files:
        mask_path = Path(__file__).parent / mask_file
        
        if not mask_path.exists():
            continue
        
        print(f"\nProcessing existing SAM mask: {mask_file}")
        
        # Load the SAM mask
        sam_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if sam_mask is None:
            continue
        
        # Convert to boolean mask
        sam_mask = sam_mask > 127
        
        # Load corresponding image (assuming we have one)
        # For this test, we'll use one of the sample images
        image_path = Path(__file__).parent / "image" / "roof1.png"
        if image_path.exists():
            image = cv2.imread(str(image_path))
            
            # Resize image to match mask if needed
            if image.shape[:2] != sam_mask.shape:
                image = cv2.resize(image, (sam_mask.shape[1], sam_mask.shape[0]))
            
            # Initialize facade filter
            facade_filter = FacadeFilter()
            
            # Apply facade filtering to SAM mask
            filtered_mask = apply_facade_filter_to_sam_mask(sam_mask, image, facade_filter)
            
            # Save results
            output_dir = Path(__file__).parent / "output"
            output_dir.mkdir(exist_ok=True)
            
            base_name = mask_path.stem
            filtered_path = output_dir / f"{base_name}_filtered.png"
            cv2.imwrite(str(filtered_path), (filtered_mask * 255).astype(np.uint8))
            
            # Create comparison image
            comparison = np.hstack([
                (sam_mask * 255).astype(np.uint8),
                (filtered_mask * 255).astype(np.uint8)
            ])
            comparison_path = output_dir / f"{base_name}_comparison.png"
            cv2.imwrite(str(comparison_path), comparison)
            
            print(f"  - Original mask area: {np.sum(sam_mask)} pixels")
            print(f"  - Filtered mask area: {np.sum(filtered_mask)} pixels")
            print(f"  - Reduction ratio: {1 - np.sum(filtered_mask)/np.sum(sam_mask):.3f}")


if __name__ == "__main__":
    print("Testing Facade Filter Module")
    print("=" * 40)
    
    try:
        test_facade_filter()
        test_with_sam_integration()
        print("\nTesting completed successfully!")
        print("Check the 'output' directory for results.")
        
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()
