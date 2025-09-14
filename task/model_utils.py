# model_utils.py
import torch
from torchvision import transforms
from PIL import Image

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),  # суретті 224x224 қыламыз
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ----- Кластар -----
cleanliness_labels = ["таза", "аздап кір", "орташа", "өте кір"]
integrity_labels = ["бүтін", "соғылған"]

def predict_with_model(image_path, cleanliness_model, integrity_model):

    img = Image.open(image_path).convert("RGB")
    x = preprocess(img).unsqueeze(0)  # [1,3,224,224]

    with torch.no_grad():
        # Cleanliness prediction
        out_c = cleanliness_model(x)  # [1, num_classes]
        probs_c = torch.softmax(out_c, dim=1).cpu().numpy()[0]

        # Integrity prediction
        out_i = integrity_model(x)    # [1, num_classes]
        probs_i = torch.softmax(out_i, dim=1).cpu().numpy()[0]


    c_idx = probs_c.argmax()
    i_idx = probs_i.argmax()


    overall = (probs_c[c_idx] + probs_i[i_idx]) / 2

    return {
        "cleanliness": {
            "label": cleanliness_labels[c_idx],
            "prob": float(probs_c[c_idx])
        },
        "cleanliness_breakdown": [
            {"label": cleanliness_labels[i], "prob": float(p)}
            for i, p in enumerate(probs_c)
        ],
        "integrity": {
            "label": integrity_labels[i_idx],
            "prob": float(probs_i[i_idx])
        },
        "integrity_breakdown": [
            {"label": integrity_labels[i], "prob": float(p)}
            for i, p in enumerate(probs_i)
        ],
        "overall_confidence": float(overall),
        "meta": {
            "model": "pytorch-demo-v1"
        }
    }