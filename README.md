# EIT Analysis Project (Golang/Angular-ready Backend in Python)

## Overview
This project performs Electrical Impedance Tomography (EIT) lung function analysis using a
3D CNN model with Grad-CAM visualization. It supports single patient analysis and batch
analysis with results exported in CSV and color-formatted Excel.

## Directory Structure
```
EIT_Project/
├── model.py # CNN model definition
├── gradcam.py # Grad-CAM implementation
├── deploy.py # Single patient analysis
├── batch_analyze.py # Batch processing + Excel export
├── saved_models/ # Trained model weights (.pth)
├── data/ # Patient EIT files (.npy)
├── batch_results/ # Output images, JSON, and CSV/Excel
└── README.md # This guide
```

## Requirements
- Python 3.8+
- PyTorch 1.9+
- NumPy
- OpenCV (`cv2`)
- Pandas
- OpenPyXL (for Excel formatting)

Install dependencies:

```bash
pip install torch torchvision numpy opencv-python pandas openpyxl
```


## Execution steps:
```bash
pip install -r requirements.txt
python deploy.py # Single patient
python batch_analyze.py --data_dir ./data --model_path ./saved_models/best_model.pth --
output_dir ./batch_results --device cuda --export_excel
``` 





## Single Patient Analysis

```bash
python deploy.py
```

This will:
- Load the model from `saved_models/best_model.pth`
- Process `data/patient01/eit.npy`
- Generate `patient01_gradcam.png`
- Generate `patient01_gradcam.json` with classification results and zone delay percentages.

---

Batch Analysis

```bash
python batch_analyze.py \
 --data_dir ./data \
 --model_path ./saved_models/best_model.pth \
 --output_dir ./batch_results \
 --device cuda \
 --export_excel
```

This will:

- Iterate through all patients in `data/`
- Generate Grad-CAM images and JSON results
- Create `summary.csv`
- Create `summary.xlsx` with:
 - Grade color codes:
 - Grade 0 → Green
 - Grade 1 → Yellow
 - Grade 2 → Orange
 - Grade 3 → Red
 - Low-confidence patients marked with grey background
 - Zone delay percentages shaded with green gradient (higher delay = darker green)

---
Model Grade Color Codes
---

Output Example

After batch analysis, the Excel will look like:

- Patient ID column
- Grade column (colored)
- Confidence column
- Low-confidence flag column
- Zone delay percentages (ZONE1–ZONE4) with green gradient

---

Packing the Project as ZIP

From the parent directory:

```bash 
zip -r EIT_Project.zip EIT_Project
```





## License

This project is provided for research and clinical support purposes only.

Not intended as a certified medical device. 