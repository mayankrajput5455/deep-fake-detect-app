from facenet_pytorch import MTCNN
from PIL import Image
import torch

print("MTCNN loaded")
img = Image.open("sample.jpg").convert("RGB")  # replace with any image
mtcnn = MTCNN()
boxes, probs = mtcnn.detect(img)
print("Detected:", boxes, probs)
