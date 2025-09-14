from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import os, io, random, time
from PIL import Image

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__, static_folder='.', static_url_path='')

# Serve the frontend
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

# Prediction endpoint
@app.route('/predict', methods=['POST'])
def predict():
    # ожидание: form field 'image'
    if 'image' not in request.files:
        return jsonify({'error':'no image'}), 400
    f = request.files['image']
    filename = secure_filename(f.filename)
    if filename == '':
        return jsonify({'error':'empty filename'}), 400
    path = os.path.join(UPLOAD_FOLDER, filename)
    f.save(path)

    result = predict_logic(path)
    # Опционально: удалять файл после обработки для приватности
    try:
        os.remove(path)
    except:
        pass
    return jsonify(result)

def predict_logic(image_path):
    #
    # cleanliness_cats = ['таза','аздап кір','орташа','өте кір']
    # integrity_cats = ['бүтін','соғылған']
    # c_probs = softmax_random(len(cleanliness_cats))
    # i_probs = softmax_random(len(integrity_cats))
    # # choose top
    # c_idx = max(range(len(c_probs)), key=lambda k: c_probs[k])
    # i_idx = max(range(len(i_probs)), key=lambda k: i_probs[k])
    # overall = (c_probs[c_idx] + i_probs[i_idx]) / 2.0
    from model_utils import predict_with_model
    import torch

    # Бір рет модельдерді жүктейміз
    cleanliness_model = torch.load("cleanliness_model.pt", map_location="cpu")
    integrity_model = torch.load("integrity_model.pt", map_location="cpu")

    cleanliness_model.eval()
    integrity_model.eval()

    def predict_logic(image_path):
        return predict_with_model(image_path, cleanliness_model, integrity_model)
    return {
        'cleanliness': {'label': cleanliness_cats[c_idx], 'prob': round(float(c_probs[c_idx]), 4)},
        'cleanliness_breakdown': [{ 'label':cleanliness_cats[i], 'prob': round(float(p),4)} for i,p in enumerate(c_probs)],
        'integrity': {'label': integrity_cats[i_idx], 'prob': round(float(i_probs[i_idx]),4)},
        'integrity_breakdown': [{ 'label':integrity_cats[i], 'prob': round(float(p),4)} for i,p in enumerate(i_probs)],
        'overall_confidence': round(float(overall),4),
        'meta': {'model':'mock-server-v0', 'processed_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    }

def softmax_random(n):
    # generate some random probs that sum to 1
    vals = [random.random() for _ in range(n)]
    s = sum(vals)
    return [v/s for v in vals]

if __name__ == '__main__':
    app.run(debug=True, port=5000)