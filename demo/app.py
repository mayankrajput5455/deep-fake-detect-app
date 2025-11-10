import os, glob, torch, sys
import streamlit as st
from PIL import Image
from torchvision import transforms

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.models import get_model

IMAGENET_MEAN=[0.485,0.456,0.406]
IMAGENET_STD =[0.229,0.224,0.225]
tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

st.set_page_config(page_title="Deepfake Image Detector", page_icon="🕵️")
st.title("🕵️ Deepfake Image Detector")

candidates = sorted(glob.glob(os.path.join("checkpoints","best_auc_*.pt")), reverse=True)
ckpt = st.selectbox("Checkpoint", options=candidates) if candidates else st.text_input("Checkpoint path", "")
device = "cuda" if torch.cuda.is_available() else "cpu"
st.caption(f"Device: {device}")

@st.cache_resource(show_spinner=False)
def load_model(ckpt_path: str):
    m = get_model("efficientnet_b0", num_classes=2, pretrained=False)
    if ckpt_path and os.path.exists(ckpt_path):
        m.load_state_dict(torch.load(ckpt_path, map_location=device))
    m.to(device).eval()
    return m

up = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
if up:
    img = Image.open(up).convert("RGB")
    st.image(img, caption="Uploaded", use_container_width=True)
    model = load_model(ckpt)
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
        prob_fake = probs[0].item()   # index 0 = 'fake', index 1 = 'real'

    st.metric("Fake probability", f"{prob_fake:.3f}")
    st.success(f"Prediction: {'FAKE' if prob_fake>=0.5 else 'REAL'}")
