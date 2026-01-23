Dataset Name: PV Panel Defect Dataset

Description:
This dataset contains images of solar panels with different surface and electrical defects.
It is intended for image classification and defect detection tasks.

dataset link - https://www.kaggle.com/datasets/alicjalena/pv-panel-defect-dataset

webpage prototype - https://solarguarddetect.netlify.app/

Classes:
1. Clean
2. Dusty
3. Snow-Covered
4. Bird-drop
5. Electrical-damage
6. Physical-Damage

Dataset Structure:

/model
 └── final_model.onnx
- 
/code
 ├── train.py
 ├── preprocess.py
 ├── export_onnx.py
 └── infer.py
- 
/data
 └── dataset_info.txt
- 
/logs
 └── training_logs.txt
- 
README.md
requirements.txt
-------------------------------

Each class has its own subfolder inside train, val, and test directories.

Image Format:
- JPG
- PNG

Use Case:
- Deep Learning
- CNN-based Image Classification
- Computer Vision Research 


-       Why ONNX is Important

⚡ Faster inference (optimized graph execution)

🔁 Cross-framework compatibility

📱 Easy deployment on mobile, edge, cloud, IoT

🧠 Supports both classical ML + Deep Learning

🏭 Production ready — widely used in industry
