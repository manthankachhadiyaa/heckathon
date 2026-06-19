import os
import cv2
import numpy as np
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

class BaseVisionDamageDetector(ABC):
    """
    Abstract base class for multimodal image damage detection.
    Allows plugging in Gemini Vision, GPT-4o, Claude, or local heuristics.
    """
    @abstractmethod
    def analyze_image(self, image_path: str, image_id: str = "") -> Dict[str, Any]:
        """
        Analyzes an image and returns standard structured output:
        {
          "issue_type": "dent" | "scratch" | "crack" | ... | "none" | "unknown",
          "object_part": str (e.g. "front_bumper", "screen"),
          "severity": "none" | "low" | "medium" | "high" | "unknown",
          "damage_visible": bool,
          "supporting_image_id": str
        }
        """
        pass


class HeuristicDamageDetector(BaseVisionDamageDetector):
    """
    OpenCV-based local image processing damage detector (Fallback/Baseline).
    """
    def __init__(
        self, 
        edge_threshold_low: int = 50, 
        edge_threshold_high: int = 150, 
        min_damage_contour_area: int = 100
    ):
        self.edge_threshold_low = edge_threshold_low
        self.edge_threshold_high = edge_threshold_high
        self.min_damage_contour_area = min_damage_contour_area

    def analyze_image(self, image_path: str, image_id: str = "") -> Dict[str, Any]:
        logger.info(f"Heuristic processing image: {image_path}")
        
        supporting_id = image_id or os.path.basename(image_path)
        
        result = {
            "issue_type": "unknown",
            "object_part": "unknown",
            "severity": "unknown",
            "damage_visible": False,
            "supporting_image_id": supporting_id
        }

        try:
            image = cv2.imread(image_path)
            if image is None:
                logger.warning(f"Could not load image: {image_path}")
                result["issue_type"] = "none"
                result["severity"] = "none"
                return result
        except Exception as e:
            logger.error(f"Error loading image in heuristic detector: {e}")
            return result

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 1. Edge Detection (Canny)
        edges = cv2.Canny(blurred, self.edge_threshold_low, self.edge_threshold_high)
        edge_pixel_ratio = np.sum(edges > 0) / edges.size

        # 2. Contour detection
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        large_contours_count = 0
        total_contour_area = 0.0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= self.min_damage_contour_area:
                large_contours_count += 1
                total_contour_area += area

        # Compute heuristic damage score
        normalized_edge_score = min(edge_pixel_ratio * 15.0, 0.6)
        normalized_contour_score = min(large_contours_count * 0.1, 0.4)
        damage_score = min(normalized_edge_score + normalized_contour_score, 1.0)

        # Map score to severity
        if damage_score > 0.6:
            severity = "high"
            damage_visible = True
            issue_type = "glass_shatter" if large_contours_count > 8 else "crack"
        elif damage_score > 0.3:
            severity = "medium"
            damage_visible = True
            issue_type = "dent" if total_contour_area > 500 else "scratch"
        elif damage_score > 0.1:
            severity = "low"
            damage_visible = True
            issue_type = "stain"
        else:
            severity = "none"
            damage_visible = False
            issue_type = "none"

        # Simple object part inference based on filename keyword
        fn = supporting_id.lower()
        if "bumper" in fn:
            part = "front_bumper" if "front" in fn else "rear_bumper"
        elif "scratch" in fn:
            part = "body"
        elif "windshield" in fn:
            part = "windshield"
        elif "screen" in fn:
            part = "screen"
        elif "leak" in fn:
            part = "package_side"
        elif "window" in fn:
            part = "box"
        else:
            part = "body"

        result["issue_type"] = issue_type
        result["object_part"] = part
        result["severity"] = severity
        result["damage_visible"] = damage_visible
        
        return result


class GeminiVisionDamageDetector(BaseVisionDamageDetector):
    """
    Template wrapper for Google Gemini Vision model API.
    """
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")

    def analyze_image(self, image_path: str, image_id: str = "") -> Dict[str, Any]:
        logger.info(f"Gemini Vision analyzing image: {image_path}")
        supporting_id = image_id or os.path.basename(image_path)
        
        # Example API call skeleton:
        # import google.generativeai as genai
        # genai.configure(api_key=self.api_key)
        # model = genai.GenerativeModel('gemini-1.5-flash')
        # response = model.generate_content([
        #     "Identify damage. Respond in JSON with keys: issue_type, object_part, severity, damage_visible", 
        #     Image.open(image_path)
        # ])
        
        # Mock demonstration response:
        return {
            "issue_type": "dent",
            "object_part": "front_bumper",
            "severity": "medium",
            "damage_visible": True,
            "supporting_image_id": supporting_id
        }


class GPT4oVisionDamageDetector(BaseVisionDamageDetector):
    """
    Template wrapper for OpenAI GPT-4o Vision API.
    """
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def analyze_image(self, image_path: str, image_id: str = "") -> Dict[str, Any]:
        logger.info(f"GPT-4o Vision analyzing image: {image_path}")
        supporting_id = image_id or os.path.basename(image_path)
        
        # Example API call skeleton:
        # import openai
        # client = openai.OpenAI(api_key=self.api_key)
        # response = client.chat.completions.create(
        #     model="gpt-4o",
        #     messages=[...]
        # )
        
        # Mock demonstration response:
        return {
            "issue_type": "scratch",
            "object_part": "door",
            "severity": "low",
            "damage_visible": True,
            "supporting_image_id": supporting_id
        }


class ClaudeVisionDamageDetector(BaseVisionDamageDetector):
    """
    Template wrapper for Anthropic Claude 3.5 Sonnet / Vision API.
    """
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")

    def analyze_image(self, image_path: str, image_id: str = "") -> Dict[str, Any]:
        logger.info(f"Claude Vision analyzing image: {image_path}")
        supporting_id = image_id or os.path.basename(image_path)
        
        # Example API call skeleton:
        # import anthropic
        # client = anthropic.Anthropic(api_key=self.api_key)
        # message = client.messages.create(model="claude-3-5-sonnet-20240620", ...)
        
        # Mock demonstration response:
        return {
            "issue_type": "crack",
            "object_part": "screen",
            "severity": "high",
            "damage_visible": True,
            "supporting_image_id": supporting_id
        }


# Keep backward compatibility function wrapper
def detect_damage(
    image_path: str,
    edge_threshold_low: int = 50,
    edge_threshold_high: int = 150,
    min_damage_contour_area: int = 100
) -> Dict[str, Any]:
    """
    Compatibility wrapper returning both the new structured format and keeping backward 
    compatible keys where possible.
    """
    detector = HeuristicDamageDetector(
        edge_threshold_low=edge_threshold_low,
        edge_threshold_high=edge_threshold_high,
        min_damage_contour_area=min_damage_contour_area
    )
    result = detector.analyze_image(image_path)
    
    # Map severity to numeric score for backward compatibility in decision engine
    sev_map = {"none": 0.0, "low": 0.2, "medium": 0.5, "high": 1.0, "unknown": 0.0}
    result["damage_score"] = sev_map.get(result["severity"], 0.0)
    result["damage_type"] = result["issue_type"]
    
    return result
