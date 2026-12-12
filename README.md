# VeriFake
AI deepfake detection for images and videos.

**Live app:** APNA_STREAMLIT_LINK

## Model
EfficientNet-B0 (PyTorch, timm). For videos, 15 frames are sampled
and their fake probabilities are averaged.

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Limitation
Results can be wrong and should not be treated as proof.
