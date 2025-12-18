import torch
import numpy as np
import cv2
import json
from model import ChatGPTforEIT
from gradcam import GradCAM


class EITAnalyzer:
    def __init__(self, model_path, device="cpu"):

        """
        Initialize EIT analyzer.
        Args:
            model_path: path to model weights (.pth)
            device: 'cpu' or 'cuda'
        """
        self.device = torch.device(device)
        self.model = ChatGPTforEIT().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        self.gradcam = GradCAM(self.model, self.model.target_conv_layer)
        print(f"EITAnalyzer initialized on {device}")

    def analyze_eit(self, eit_data, save_heatmap_path=None, save_json_path=None):

        """
        Analyze single patient EIT data.
        Args:
            eit_data: tensor [1, 1, depth, height, width]
            save_heatmap_path: optional PNG output path
            save_json_path: optional JSON output path
        """
        eit_data = eit_data.to(self.device)

        with torch.no_grad():
            logits = self.model(eit_data)
            probs = torch.softmax(logits, dim=1)
            grade = torch.argmax(probs).item()
            confidence = probs[0, grade].item()
            low_conf_flag = confidence < 0.9

        cam_map = self.gradcam.generate(eit_data[:, :1, :, :, :], class_idx=grade)
        zone_delay_percentages = self._calculate_zone_delay(cam_map)

        if save_heatmap_path:
            self._save_cam_image(cam_map, grade, save_heatmap_path)

        if save_json_path:
            self._save_json({
                "grade": grade,
                "confidence": confidence,
                "low_confidence_flag": low_conf_flag,
                "zone_delay_percent": zone_delay_percentages
            }, save_json_path)

        return {
            'grade': grade,
            'confidence': confidence,
            'low_confidence_flag': low_conf_flag,
            'zone_delay_percent': zone_delay_percentages,
            'heatmap': cam_map
        }

    def _calculate_zone_delay(self, cam_map):
        """
        Split heatmap vertically into 4 equal zones & calculate mean intensity (%).
        """

        h = cam_map.shape[0]
        zone_height = h // 4
        percentages = {}
        for i in range(4):
            zone_slice = cam_map[i * zone_height:(i + 1) * zone_height, :]
            percentages[f"ZONE{i + 1}"] = round(zone_slice.mean() * 100, 2)
        return percentages

    def _save_cam_image(self, cam_map, grade, path):
        """
        Save Grad-CAM image with zone boundaries and grade color border.
        """

        grade_colors = {
            0: (0, 255, 0),
            1: (255, 255, 0),
            2: (255, 165, 0),
            3: (255, 0, 0)
        }
        cam_uint8 = np.uint8(255 * cam_map)
        heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        h, w, _ = heatmap.shape
        zone_height = h // 4

        for i in range(1, 4):
            y = i * zone_height
            cv2.line(heatmap, (0, y), (w, y), (255, 255, 255), 1)

        for i in range(3):
            y = (i + 1) * zone_height - 3
            cv2.putText(heatmap, f"ZONE {i + 1}", (5, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        cv2.putText(heatmap, "ZONE 4", (5, h - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        gradient_bar = np.zeros((h, 20, 3), dtype=np.uint8)
        colors = [(0, 255, 0), (255, 255, 0), (255, 165, 0), (255, 0, 0)]
        for i, color in enumerate(colors):
            gradient_bar[i * zone_height:(i + 1) * zone_height, :] = color

        heatmap_with_bar = np.hstack((heatmap, gradient_bar))
        border_color = grade_colors.get(grade, (255, 255, 255))
        heatmap_with_bar = cv2.copyMakeBorder(
            heatmap_with_bar, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=border_color
        )
        cv2.imwrite(path, heatmap_with_bar)
        print(f"Grad-CAM image saved: {path}")

    def _save_json(self, data_dict, path):
        """
        Save analysis results to JSON file.
        """
        with open(path, "w") as f:
            json.dump(data_dict, f, indent=4)
        print(f"JSON results saved: {path}")



if __name__ == "__main__":
 device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
 sample_path = "./data/patient01/eit.npy"
 eit_array = np.load(sample_path)
 eit_tensor = torch.tensor(eit_array, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
 analyzer = EITAnalyzer("./saved_models/best_model.pth", device=device)
 result = analyzer.analyze_eit(eit_tensor,
 save_heatmap_path="patient01_gradcam.png",
 save_json_path="patient01_gradcam.json")
 print("\n" + "="*50)
 print("EIT Analysis Results")
 print("="*50)
 print(f"Grade: {result['grade']}")
 print(f"Confidence: {result['confidence']:.4f}")
 print(f"Low Confidence: {result['low_confidence_flag']}")
 for zone, percent in result['zone_delay_percent'].items():
     print(f"{zone