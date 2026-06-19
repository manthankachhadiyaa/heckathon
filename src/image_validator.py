import os
import cv2
import numpy as np
import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)

def check_blur(image: np.ndarray, threshold: float = 100.0) -> bool:
    """
    Checks if an image is blurry using the Variance of Laplacian method.
    Returns True if the image is blurry, False otherwise.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Calculate Laplacian variance
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    logger.debug(f"Laplacian variance: {lap_var} (threshold: {threshold})")
    return lap_var < threshold


def check_brightness(image: np.ndarray, low_threshold: float = 50.0, high_threshold: float = 240.0) -> bool:
    """
    Checks if an image is too dark (low light) or too bright (glare/over-exposure)
    using the mean brightness of the image.
    Returns True if low light or glare is detected, False otherwise.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    mean_val = np.mean(gray)
    logger.debug(f"Mean brightness: {mean_val} (range: {low_threshold} - {high_threshold})")
    return mean_val < low_threshold or mean_val > high_threshold


def check_visibility(image: np.ndarray, std_threshold: float = 15.0) -> bool:
    """
    Checks if an image has low detail/visibility (e.g. obstructed by a finger, 
    blurry close-up, or completely flat/cropped solid color) using the standard deviation.
    Returns True if the image is obstructed or has low visibility, False otherwise.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
        
    std_val = np.std(gray)
    logger.debug(f"Standard deviation of pixels: {std_val} (threshold: {std_threshold})")
    return std_val < std_threshold


def validate_image(
    image_path: str, 
    blur_threshold: float = 100.0, 
    low_brightness_threshold: float = 50.0, 
    high_brightness_threshold: float = 240.0,
    visibility_threshold: float = 15.0
) -> Dict[str, Any]:
    """
    Validates image file existence, format, corruptness, blur, lighting, and visibility.
    Returns a dictionary with validation status and list of risk flags.
    """
    result = {
        "valid_image": True,
        "risk_flags": []
    }

    if not os.path.exists(image_path):
        result["valid_image"] = False
        result["risk_flags"].append("missing_file")
        return result

    try:
        # Load image with OpenCV
        image = cv2.imread(image_path)
        if image is None:
            result["valid_image"] = False
            result["risk_flags"].append("corrupted_or_unreadable")
            return result
    except Exception as e:
        logger.error(f"Error loading image {image_path}: {e}")
        result["valid_image"] = False
        result["risk_flags"].append("failed_to_load")
        return result

    # Check blur
    if check_blur(image, blur_threshold):
        result["risk_flags"].append("blurry_image")

    # Check brightness (low light or glare)
    if check_brightness(image, low_brightness_threshold, high_brightness_threshold):
        result["risk_flags"].append("low_light_or_glare")

    # Check visibility (cropped or obstructed)
    if check_visibility(image, visibility_threshold):
        result["risk_flags"].append("cropped_or_obstructed")

    if result["risk_flags"]:
        result["valid_image"] = False

    return result
