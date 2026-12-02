
import streamlit as st
import sys
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from fusion.multimodal_fusion import MultimodalSNNSystem

st.set_page_config(
    page_title="Multimodal SNN-GWO",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Emotion, Posture & Context Recognition")
st.caption("Spiking Neural Networks with Grey Wolf Optimization")

@st.cache_resource
def load_system():
    return MultimodalSNNSystem()

try:
    system = load_system()
    st.success("All three SNN models loaded successfully!")
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

st.subheader("Upload Input Data")

col1, col2 = st.columns(2)

with col1:
    face_file = st.file_uploader(
        "Upload Face Image",
        type=["jpg", "jpeg", "png"]
    )

with col2:
    posture_file = st.file_uploader(
        "Upload Posture Image",
        type=["jpg", "jpeg", "png"]
    )

context_text = st.text_area(
    "Enter Context Text",
    placeholder="Example: I feel sad and stressed today"
)

if face_file:
    st.image(face_file, caption="Face Image", width=250)

if posture_file:
    st.image(posture_file, caption="Posture Image", width=250)

if st.button("Predict", type="primary", use_container_width=True):

    if face_file is None or posture_file is None or not context_text.strip():
        st.warning("Please upload both images and enter context text.")
    else:
        try:
            with st.spinner("Analyzing all three modalities..."):
                face = Image.open(face_file).convert("RGB")
                posture = Image.open(posture_file).convert("RGB")

                face_path = BASE_DIR / "app" / "temp_face.png"
                posture_path = BASE_DIR / "app" / "temp_posture.png"

                face.save(face_path)
                posture.save(posture_path)

                results = system.predict(
                    str(face_path),
                    str(posture_path),
                    context_text
                )

            st.success("Prediction completed!")

            st.subheader("Prediction Results")

            c1, c2, c3 = st.columns(3)

            with c1:
                st.metric(
                    "Face Emotion",
                    results["emotion"]["prediction"],
                    f'{results["emotion"]["confidence"]}% confidence'
                )

            with c2:
                st.metric(
                    "Body Posture",
                    results["posture"]["prediction"],
                    f'{results["posture"]["confidence"]}% confidence'
                )

            with c3:
                st.metric(
                    "Text Context",
                    results["context"]["prediction"],
                    f'{results["context"]["confidence"]}% confidence'
                )
            
            st.divider()

            st.subheader("🧠 Overall Human State")

            overall = results["overall_state"]

            st.success(
                f"Predicted State: {overall['prediction']}"
            )

            st.metric(
                "Average Model Confidence Score",
                f"{overall['confidence']}%"
            )

            st.caption(
                "This is a rule-based decision-level fusion result. "
                "The score is an average of the three model confidence "
                "scores, not a calibrated probability."
            )



            st.info(
                "The final human state is generated using "
                "rule-based decision-level fusion of emotion, "
                "posture and context predictions."
            )
        except Exception as e:
            st.error(f"Prediction failed: {e}")
