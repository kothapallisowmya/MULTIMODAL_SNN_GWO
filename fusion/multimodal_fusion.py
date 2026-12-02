
import torch
import torch.nn.functional as F
import joblib

from PIL import Image
from torchvision import transforms
from pathlib import Path

from training.image_snn import SNNImageClassifier
from training.posture_snn import SNNPostureClassifier
from training.context_snn import ContextSNNClassifier


# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent.parent

EMOTION_PATH = BASE_DIR / "pretrained_models/emotion/emotion_snn_gwo.pth"
POSTURE_PATH = BASE_DIR / "pretrained_models/posture/posture_snn_gwo.pth"
CONTEXT_PATH = BASE_DIR / "outputs/context_gwo/context_snn_gwo.pth"

VECTORIZER_PATH = BASE_DIR / "outputs/context_gwo/tfidf_vectorizer.joblib"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Image preprocessing
# Must match the preprocessing used during original training.
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])

# ---------------- MODEL LOADING ----------------

def load_checkpoint(path):
    return torch.load(
        path,
        map_location=DEVICE,
        weights_only=False
    )


def get_model_params(checkpoint):
    params = checkpoint["params"].copy()

    params.pop("lr", None)
    params.pop("weight_decay", None)

    return params


class MultimodalSNNSystem:

    def __init__(self):

        print("Loading Multimodal SNN models...")

        # Emotion model
        emotion_ckpt = load_checkpoint(EMOTION_PATH)

        self.emotion_classes = emotion_ckpt["classes"]

        self.emotion_model = SNNImageClassifier(
            num_classes=len(self.emotion_classes),
            **get_model_params(emotion_ckpt)
        )

        self.emotion_model.load_state_dict(
            emotion_ckpt["state_dict"]
        )

        # Posture model
        posture_ckpt = load_checkpoint(POSTURE_PATH)

        self.posture_classes = posture_ckpt["classes"]

        self.posture_model = SNNPostureClassifier(
            num_classes=len(self.posture_classes),
            **get_model_params(posture_ckpt)
        )

        self.posture_model.load_state_dict(
            posture_ckpt["state_dict"]
        )

        # Context model
        context_ckpt = load_checkpoint(CONTEXT_PATH)

        self.context_classes = context_ckpt["classes"]

        self.vectorizer = joblib.load(VECTORIZER_PATH)

        input_dim = self.vectorizer.transform(
            ["test"]
        ).shape[1]

        self.context_model = ContextSNNClassifier(
            input_dim=input_dim,
            num_classes=len(self.context_classes),
            **get_model_params(context_ckpt)
        )

        self.context_model.load_state_dict(
            context_ckpt["state_dict"]
        )

        # Move models to device
        self.emotion_model.to(DEVICE).eval()
        self.posture_model.to(DEVICE).eval()
        self.context_model.to(DEVICE).eval()

        print("All three SNN models loaded successfully!")
        print("Device:", DEVICE)

    # ---------------- IMAGE PREDICTION ----------------

    def predict_image(self, image_path, model, classes):

        image = Image.open(image_path).convert("RGB")

        image_tensor = IMAGE_TRANSFORM(image)
        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():

            logits = model(image_tensor)

            probabilities = F.softmax(logits, dim=1)

            confidence, predicted = torch.max(
                probabilities, dim=1
            )

        return {
            "prediction": classes[predicted.item()],
            "confidence": round(confidence.item() * 100, 2)
        }

    # ---------------- CONTEXT PREDICTION ----------------

    def predict_context(self, text):

        features = self.vectorizer.transform([text]).toarray()

        features = torch.tensor(
            features,
            dtype=torch.float32,
            device=DEVICE
        )

        with torch.no_grad():

            logits = self.context_model(features)

            probabilities = F.softmax(logits, dim=1)

            confidence, predicted = torch.max(
                probabilities, dim=1
            )

        return {
            "prediction": self.context_classes[predicted.item()],
            "confidence": round(confidence.item() * 100, 2)
        }
     
    # ---------------- DECISION LEVEL FUSION ----------------

    def predict_overall_state(self, emotion, posture, context):

        emotion_label = emotion["prediction"].lower()
        posture_label = posture["prediction"].lower()
        context_label = context["prediction"].lower()

        negative_emotions = [
            "sadness", "anger", "fear", "disgust", "contempt"
        ]

        if context_label == "very negative":
            state = "Sad and Stressed"
        elif emotion_label == "happy" and context_label == "positive":
            state = "Happy and Relaxed"
        elif emotion_label == "anger":
            state = "Angry and Tense"
        elif emotion_label == "fear":
            state = "Fearful and Anxious"
        elif emotion_label == "sadness":
            state = "Sad and Low"
        elif context_label == "negative":
            state = "Negative and Stressed"
        elif emotion_label == "happy":
            state = "Happy"
        else:
            state = "Calm and Neutral"

        # Heuristic score, not calibrated fusion confidence
        confidence = round(
            (
                emotion["confidence"]
                + posture["confidence"]
                + context["confidence"]
            ) / 3,
            2
        )

        return {
            "prediction": state,
            "confidence": confidence
        }




   
    # ---------------- MULTIMODAL INFERENCE ----------------

    def predict(self, face_image, posture_image, context_text):

        emotion_result = self.predict_image(
            face_image,
            self.emotion_model,
            self.emotion_classes
        )

        posture_result = self.predict_image(
            posture_image,
            self.posture_model,
            self.posture_classes
        )

        context_result = self.predict_context(context_text)

        overall_result = self.predict_overall_state(
            emotion_result,
            posture_result,
            context_result
        )

        return {
            "emotion": emotion_result,
            "posture": posture_result,
            "context": context_result,
            "overall_state": overall_result
        }


# ---------------- TESTING ----------------

if __name__ == "__main__":

    system = MultimodalSNNSystem()

    print("\nMultimodal SNN system ready.")
    print("Use system.predict(face_path, posture_path, text)")
