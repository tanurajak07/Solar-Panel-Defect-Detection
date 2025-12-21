
import onnxruntime as ort
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import sys

MODEL_PATH = "../model/solar_defect_model.onnx"
IMAGE_PATH = sys.argv[1]

CLASS_NAMES = [
    "Bird-drop",
    "Clean",
    "Dusty",
    "Electrical-Damage",
    "Physical-Damage",
    "Snow-Covered"
]

IMG_SIZE = 224

session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

image = Image.open(IMAGE_PATH).convert("RGB")
image_tensor = transform(image).unsqueeze(0).numpy()

outputs = session.run([output_name], {input_name: image_tensor})

exp_scores = np.exp(outputs[0])
probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

pred_idx = np.argmax(probs)
confidence = probs[0][pred_idx]

print("Predicted Defect:", CLASS_NAMES[pred_idx])
print("Confidence:", round(float(confidence) * 100, 2), "%")