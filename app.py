import io, os
from typing import Optional
import numpy as np, faiss
from PIL import Image

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.applications.resnet50 import preprocess_input

from fastapi import FastAPI, UploadFile, File, Query, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from pymongo import MongoClient


import os
from dotenv import load_dotenv

# โหลดค่าจาก .env เข้าสู่ os.environ
load_dotenv()

# เรียกใช้ค่าผ่าน os.getenv(KEY, DEFAULT_VALUE)
MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "ImageSearch")
COL_NAME = os.getenv("COL_NAME", "ImageSearch")
IMAGE_ROOT = os.getenv("IMAGE_ROOT")
MODEL_PATH = os.getenv("MODEL_PATH", "modelimagesearch.keras")
FAISS_PATH = os.getenv("FAISS_PATH", "wonderworld.index")
EMBED_LAYER = os.getenv("EMBED_LAYER", "dense_8")

IMG_SIZE = (224, 224)
MODEL_PATH = "modelimagesearch.keras"
FAISS_PATH = "wonderworld.index"
EMBED_LAYER = "dense_8"

# MONGO_URI = os.getenv("MONGO_URI", "mongodb+srv://admin:1234@cluster0.9y4p74j.mongodb.net/")
# DB_NAME = "ImageSearch"
# COL_NAME = "ImageSearch"

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # ระบุ domain จริงตอน prod
    allow_credentials=True,
    allow_methods=["*"],          # สำคัญมาก
    allow_headers=["*"],
)


# IMAGE_ROOT = os.getenv("IMAGE_ROOT", r"D:\imagesearch\backend\Google Images")
if not os.path.isdir(IMAGE_ROOT):
    raise RuntimeError(f"IMAGE_ROOT invalid: {IMAGE_ROOT}")
app.mount("/images", StaticFiles(directory=IMAGE_ROOT), name="images")


# โหลดครั้งเดียว
keras_model = tf.keras.models.load_model(MODEL_PATH)
embedding_model = Model(keras_model.input, keras_model.get_layer(EMBED_LAYER).output)
faiss_index = faiss.read_index(FAISS_PATH)

client = MongoClient(MONGO_URI)
col = client[DB_NAME][COL_NAME]

def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = v.astype("float32")
    v /= (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
    return v

def embed_pil(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize(IMG_SIZE)
    x = np.array(img, dtype=np.float32)[None, ...]
    x = preprocess_input(x)
    v = embedding_model.predict(x, verbose=0)
    return l2_normalize(v)

def fetch_docs_ordered(faiss_ids):
    docs = list(col.find({"faiss_id": {"$in": faiss_ids}}, {"_id": 0}))
    by_id = {d["faiss_id"]: d for d in docs}
    return [by_id[i] for i in faiss_ids if i in by_id]

@app.get("/health")
def health():
    return {"status": "ok", "index_total": int(faiss_index.ntotal)}

@app.post("/search")
async def search(
    request: Request,
    file: UploadFile = File(...),
    top_k: int = Query(5, ge=1, le=50),
    pre_k: int = Query(50, ge=5, le=500),
    category: Optional[str] = Query(None),
):
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(400, "Unsupported image type")

    data = await file.read()
    try:
        img = Image.open(io.BytesIO(data))
    except Exception:
        raise HTTPException(400, "Invalid image")

    q = embed_pil(img)
    scores, ids = faiss_index.search(q, pre_k)

    faiss_ids = [int(i) for i in ids[0] if int(i) != -1]
    ordered_docs = fetch_docs_ordered(faiss_ids)
    score_map = {int(i): float(s) for i, s in zip(ids[0], scores[0]) if int(i) != -1}

    base = str(request.base_url).rstrip("/")

    results = []
    for doc in ordered_docs:
        if category and doc.get("category") != category:
            continue

        fid = doc["faiss_id"]
        item = {**doc, "score": score_map.get(fid)}


        if "relative_path" in doc:
            rp = doc["relative_path"].replace("\\", "/")
            item["image_url"] = f"{base}/images/{rp}"

        results.append(item)
        if len(results) >= top_k:
            break

    return {"results": results}
