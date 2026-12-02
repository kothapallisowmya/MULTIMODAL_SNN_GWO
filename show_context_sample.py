import torch
import joblib
import torch.nn.functional as F

from training.context_snn import ContextSNNClassifier

CHECKPOINT = "outputs/context_gwo/context_snn_gwo.pth"
VECTORIZER = "outputs/context_gwo/tfidf_vectorizer.joblib"

device = torch.device("cpu")

ckpt = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=False
)

vectorizer = joblib.load(VECTORIZER)

model = ContextSNNClassifier(
    input_dim=3000,
    num_classes=len(ckpt["classes"]),
    **{
        k: v for k, v in ckpt["params"].items()
        if k not in ["lr", "weight_decay"]
    }
)

model.load_state_dict(ckpt["state_dict"])
model.eval()

text = """I know as parent of child with down syndrome
that you have all hear that our child are at a high risk
of leukemia as parent we read up on it."""

features = vectorizer.transform([text]).toarray()

x = torch.tensor(features, dtype=torch.float32)

with torch.no_grad():
    logits = model(x)
    probs = F.softmax(logits, dim=1)

print("\nPREDICTION PROBABILITIES")

for label, probability in zip(
    ckpt["classes"], probs[0]
):
    print(label, ":", round(probability.item() * 100, 2), "%")