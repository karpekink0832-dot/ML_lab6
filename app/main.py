from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

from .ml import load_model, predict

templates = Jinja2Templates(directory="templates")

ml_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ml_model
    ml_model = load_model()
    yield
    ml_model = None


app = FastAPI(lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    # Новая сигнатура: request первым аргументом.
    return templates.TemplateResponse(
        request,
        "index.html",
        {"result": None, "error": None},
    )


@app.post("/", response_class=HTMLResponse)
async def upload(
    request: Request,
    file: UploadFile = File(...),
    dark_clothes: bool = Form(False),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        return templates.TemplateResponse(
            request,
            "index.html",
            {"result": None, "error": "Пожалуйста, загрузите изображение."},
            status_code=400,
        )

    try:
        contents = await file.read()
        img = Image.open(BytesIO(contents))
    except UnidentifiedImageError:
        return templates.TemplateResponse(
            request,
            "index.html",
            {"result": None, "error": "Не удалось прочитать файл как изображение."},
            status_code=400,
        )

    idx, label, prob = predict(ml_model, img, invert=dark_clothes)

    result = {
        "label": label,
        "probability": f"{prob:.2%}",
        "index": idx,
        "filename": file.filename,
        "inverted": dark_clothes,
    }

    return templates.TemplateResponse(
        request,
        "index.html",
        {"result": result, "error": None},
    )