import tempfile, cv2, torch, timm
import numpy as np
import streamlit as st
from PIL import Image
from torchvision import transforms

@st.cache_resource
def load_model():
    m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
    m.load_state_dict(torch.load("video_model.pt", map_location="cpu", weights_only=True))
    return m.eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
def crop_face(img):
    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = det.detectMultiScale(gray, 1.1, 5)
    if len(faces) == 0:
        return img
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    m = int(0.15 * w)
    return img.crop((max(x-m, 0), max(y-m, 0), min(x+w+m, img.width), min(y+h+m, img.height)))
    
def predict(images):
    x = torch.stack([tf(crop_face(i).convert("RGB")) for i in images])
    with torch.no_grad():
        p = torch.sigmoid(load_model()(x)).mean().item()  # p = fake probability
    label = "Fake" if p >= 0.5 else "Real"
    st.subheader(f"{label} ({max(p, 1 - p):.0%})")

def get_frames(file):
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(file.getvalue()); f.flush()
        cap = cv2.VideoCapture(f.name)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        for i in np.linspace(0, max(total - 1, 0), 15).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = cap.read()
            if ok:
                frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        cap.release()
    return frames

st.title("VeriFake")
st.warning("Results can be wrong. Do not treat them as proof.")
file = st.file_uploader("Upload an image or video", type=["jpg", "jpeg", "png", "mp4", "mov"])

if file:
    try:
        if file.name.lower().endswith(("mp4", "mov")):
            st.video(file)
            frames = get_frames(file)
        else:
            frames = [Image.open(file)]
            st.image(frames[0], width=350)
        if frames:
            with st.spinner("Checking..."):
                predict(frames)
        else:
            st.error("Could not read this video.")
    except Exception:
        st.error("Invalid or damaged file.")
