import cv2
import numpy as np
from typing import Tuple

def simple_facade_filter(image: np.ndarray, sam_mask: np.ndarray) -> np.ndarray:
    """
    Simple but effective facade filtering based on visual analysis
    Only removes obvious facade patterns while preserving roof areas
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Create result mask starting with SAM mask
    result_mask = sam_mask.copy()
    
    # Only apply filtering within the SAM mask area
    masked_gray = gray.copy()
    masked_gray[~sam_mask.astype(bool)] = 0
    
    # 1. Detect areas with very high edge density (obvious facades)
    edges = cv2.Canny(masked_gray, 30, 100)
    
    # 2. Find areas with clear repetitive patterns
    h, w = gray.shape
    facade_mask = np.zeros_like(gray, dtype=np.uint8)
    
    # Use smaller, more targeted windows
    window_h, window_w = 30, 20
    for y in range(0, h - window_h, 10):
        for x in range(0, w - window_w, 10):
            # Only process areas within the SAM mask
            window_sam = sam_mask[y:y+window_h, x:x+window_w]
            if np.sum(window_sam) < window_h * window_w * 0.7:  # Skip if not mostly in mask
                continue
                
            window_gray = gray[y:y+window_h, x:x+window_w]
            window_edges = edges[y:y+window_h, x:x+window_w]
            
            # Check if this area has strong facade characteristics
            if has_strong_facade_pattern(window_gray, window_edges):
                facade_mask[y:y+window_h, x:x+window_w] = 255
    
    # 3. Only remove facade areas that are clearly facades (be conservative)
    # Apply light dilation to facade mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    facade_mask_dilated = cv2.dilate(facade_mask, kernel, iterations=1)
    
    # Remove facade areas from result
    result_mask = result_mask & (~facade_mask_dilated.astype(bool))
    
    # 4. Ensure we don't remove too much - if result is too small, be more conservative
    original_area = np.sum(sam_mask)
    filtered_area = np.sum(result_mask)
    
    if filtered_area < original_area * 0.6:  # If we removed more than 40%
        # Be more conservative - only remove the most obvious facade areas
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        facade_mask_conservative = cv2.erode(facade_mask, kernel_small, iterations=1)
        result_mask = sam_mask & (~facade_mask_conservative.astype(bool))
    
    return result_mask.astype(bool)

def has_strong_facade_pattern(window_gray: np.ndarray, window_edges: np.ndarray) -> bool:
    """
    Check if a window has STRONG facade patterns - be more selective
    """
    h, w = window_gray.shape
    
    # 1. Require very high edge density for facade detection
    edge_ratio = np.sum(window_edges > 0) / (h * w)
    if edge_ratio < 0.25:  # Need at least 25% edge pixels
        return False
    
    # 2. Check for clear horizontal repetitive patterns (window rows)
    h_projection = np.sum(window_gray, axis=1)
    
    # Find clear peaks
    peaks = []
    mean_val = np.mean(h_projection)
    std_val = np.std(h_projection)
    threshold = mean_val + 0.5 * std_val  # Higher threshold for peaks
    
    for i in range(3, len(h_projection) - 3):
        if (h_projection[i] > h_projection[i-2] and 
            h_projection[i] > h_projection[i+2] and
            h_projection[i] > threshold):
            peaks.append(i)
    
    # Require multiple clear peaks with regular spacing
    if len(peaks) >= 3:
        intervals = np.diff(peaks)
        mean_interval = np.mean(intervals)
        std_interval = np.std(intervals)
        # Very regular spacing indicates clear facade pattern
        if std_interval < mean_interval * 0.3 and 4 <= mean_interval <= 20:
            return True
    
    return False
