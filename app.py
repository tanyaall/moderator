import json
import os
import pickle
import time
from datetime import datetime

import numpy as np
from flask import Flask, request
from PIL import Image
from ultralytics import YOLO

app = Flask(__name__)

# ---------- 1. Загрузка моделей (один раз при запуске) ----------
with open('models/tfidf.pkl', 'rb') as f:
    tfidf = pickle.load(f)

with open('models/logreg.pkl', 'rb') as f:
    logreg = pickle.load(f)

yolo = YOLO('yolo11n.pt')
analyzer = tfidf.build_analyzer()

# ---------- 2. Пороги и правила ----------
TEXT_REJECT = 0.8
TEXT_REVIEW = 0.4
YOLO_CONF = 0.3
DANGEROUS = ['knife', 'scissors']


def text_decision(proba):
    if proba >= TEXT_REJECT:
        return 'reject'
    elif proba >= TEXT_REVIEW:
        return 'review'
    else:
        return 'publish'


def image_decision(objects):
    if len(objects) == 0:
        return 'review'
    for obj in objects:
        if obj in DANGEROUS:
            return 'review'
    return 'publish'


def final_decision(text_dec, image_dec):
    order = {'publish': 0, 'review': 1, 'reject': 2}
    if order[text_dec] >= order[image_dec]:
        return text_dec
    return image_dec


# ---------- 4. Журнал ----------
os.makedirs('logs', exist_ok=True)
LOG_FILE = 'logs/requests.jsonl'


def write_log(record):
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


# ---------- 5. Счётчики для /metrics ----------
stats = {'requests': 0, 'errors': 0, 'publish': 0, 'review': 0,
         'reject': 0, 'total_time': 0.0}


# ---------- Адреса сервиса ----------
@app.route('/health', methods=['GET'])
def health():
    return {'status': 'ok', 'models_loaded': True}


@app.route('/moderate', methods=['POST'])
def moderate():
    start = time.time()
    stats['requests'] += 1

    try:
        text = request.form.get('text', '')
        img = Image.open(request.files['image'].stream).convert('RGB')

        # Текст
        proba = float(logreg.predict_proba(tfidf.transform([text.lower()]))[:, 1][0])
        words = analyzer(text)
        unknown = [w for w in words if w not in tfidf.vocabulary_]
        unknown_share = len(unknown) / len(words) if len(words) > 0 else 0

        # Картинка
        res = yolo(img, conf=YOLO_CONF, verbose=False)[0]
        objects = [res.names[int(b.cls)] for b in res.boxes]
        confs = [float(b.conf) for b in res.boxes]
        brightness = float(np.array(img.convert('L')).mean())

        # Решение
        t_dec = text_decision(proba)
        i_dec = image_decision(objects)
        decision = final_decision(t_dec, i_dec)

    except Exception as e:
        stats['errors'] += 1
        write_log({'time': datetime.now().isoformat(), 'error': str(e)})
        return {'error': str(e)}, 400

    latency_ms = (time.time() - start) * 1000
    stats[decision] += 1
    stats['total_time'] += latency_ms

    write_log({
        'time': datetime.now().isoformat(),
        'text_len': len(text),
        'unknown_share': round(unknown_share, 3),
        'text_proba': round(proba, 3),
        'n_objects': len(objects),
        'objects': objects,
        'mean_conf': round(sum(confs) / len(confs), 3) if len(confs) > 0 else 0,
        'brightness': round(brightness, 1),
        'width': img.width,
        'height': img.height,
        'decision': decision,
        'latency_ms': round(latency_ms, 1),
    })

    return {
        'decision': decision,
        'text_proba': round(proba, 2),
        'objects': objects,
        'text_decision': t_dec,
        'image_decision': i_dec,
    }


@app.route('/metrics', methods=['GET'])
def metrics():
    ok = stats['requests'] - stats['errors']
    avg = stats['total_time'] / ok if ok > 0 else 0
    return {
        'requests': stats['requests'],
        'errors': stats['errors'],
        'publish': stats['publish'],
        'review': stats['review'],
        'reject': stats['reject'],
        'avg_latency_ms': round(avg, 1),
    }


if __name__ == '__main__':
    app.run(port=5000)