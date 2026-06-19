# ASL Image Classification Model

Production-ready MobileNetV2 training and inference pipeline for ASL image classification.

## Dataset

Download the Kaggle dataset and arrange it as class folders:

```text
dataset/
  A/
  B/
  ...
  Z/
  space/
  delete/
  nothing/
```

Class folders are discovered dynamically, so the code does not require hardcoded labels.

## Install

```powershell
pip install -r requirements.txt
```

## Train

```powershell
python asl_model.py --output "artifacts"
```

By default, the script trains from the local `asl_dataset` folder. To use another dataset location, pass `--dataset "C:\path\to\dataset"`.

The training script performs a stratified 70/15/15 train/validation/test split, uses training-only augmentation, detects severe class imbalance, performs two-phase MobileNetV2 training, and writes the production artifacts.

## Outputs

```text
best_hand_sign_model.pt
class_names.json
training_history.json
classification_report.txt
confusion_matrix.png
training_curves.png
model_summary.txt
```

## Flask Inference Example

```python
import cv2
from asl_model import predict_sign

frame = cv2.imread("sample.jpg")  # OpenCV BGR image
result = predict_sign(
    frame,
    model_path="artifacts/best_hand_sign_model.pt",
    class_names_path="artifacts/class_names.json",
)
print(result)
```

For RGB NumPy arrays, call `predict_sign(..., input_color="rgb")`. PIL images are handled as RGB automatically.
