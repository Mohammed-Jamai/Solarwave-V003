import numpy as np
import cv2
from typing import Tuple

def quick_facade_filter(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Lightweight facade filtering that removes obvious facade patterns.
    Much faster than the full facade filter.
    """
    if mask.sum() == 0:
        return mask
    
    # Extract masked region
    masked_img = cv2.bitwise_and(image, image, mask=mask.astype(np.uint8))
    gray = cv2.cvtColor(masked_img, cv2.COLOR_BGR2GRAY)
    
    # Quick pattern detection using gradient analysis
    # Facades have strong vertical/horizontal patterns
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    # Calculate pattern strength
    vertical_patterns = np.abs(grad_x) > np.abs(grad_y)
    horizontal_patterns = np.abs(grad_y) > np.abs(grad_x)
    
    # If too many regular patterns, it's likely a facade
    pattern_density = (vertical_patterns.sum() + horizontal_patterns.sum()) / mask.sum()
    
    if pattern_density > 0.3:  # High pattern density = facade
        # Erode the mask to remove facade edges
        kernel = np.ones((5,5), np.uint8)
        filtered_mask = cv2.erode(mask.astype(np.uint8), kernel, iterations=2)
        return filtered_mask.astype(bool)
    
    return mask

def remove_window_patterns(mask: np.ndarray, min_area: int = 100) -> np.ndarray:
    """Remove small repeated elements that look like windows"""
    # Find connected components
    num_labels, labels = cv2.connectedComponents(mask.astype(np.uint8))
    
    # Keep only large components (roofs are usually large, windows are small)
    filtered_mask = np.zeros_like(mask)
    for i in range(1, num_labels):
        component = labels == i
        if component.sum() >= min_area:
            filtered_mask[component] = 1
            
    return filtered_mask.astype(bool)
