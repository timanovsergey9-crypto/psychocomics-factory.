"""PsychoComics Factory: сценарий (Gemini) -> иллюстрации -> 7 слайдов -> Instagram.

Команды:
  python comic_factory.py            # generate (+ публикация, если PUBLISH_NOW=1)
  python comic_factory.py generate
  python comic_factory.py preflight  # проверка токена/ID Instagram без публикации
  python comic_factory.py publish    # публикация уже собранного выпуска
"""
import base64
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont
from google import genai
from google.genai import types

ROOT = Path(__file__).parent
OUT = ROOT / "output"          # результат текущего запуска (его коммитит workflow)
WORK = ROOT / "_work"          # сырые картинки, в репозиторий не попадают
PUBLISHED = ROOT / "published"  # архив выпусков в репозитории
STYLE = json.loads((ROOT / "config/style.json").read_text(encoding="utf-8"))
W, H = STYLE["width"], STYLE["height"]
NOW = datetime.now(timezone.utc)
TODAY = NOW.strftime("%Y-%m-%d")
DEST = OUT / TODAY

DEFAULT_GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash-lite",
]
# Слова, при которых сценарий не публикуется автоматически (тема диагнозов/самоповреждения).
BLOCKLIST = ("суицид", "самоубий", "самоповреж", "убить себя", "покончить с собой",
             "наркотик", "диагноз")


def env(name, default=""):
    """Как os.getenv, но пустая строка (пустой GitHub secret) считается «не задано»."""
    return (os.getenv(name) or default).strip()


def http_retry(method, url, tries=4, **kw):
    """HTTP с повторами на сетевые ошибки и 429/5xx."""
    last = None
    for attempt in range(tries):
        try:
            r = requests.request(method, url, **kw)
        except requests.RequestException as e:
            last = e
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code in (429, 500, 502, 503, 504) and attempt < tries - 1:
            try:
                wait = int(r.headers.get("Retry-After") or 0)
            except ValueError:
                wait = 0
            time.sleep(min(wait or 5 * 2 ** attempt, 60))
            last = r
            continue
        return r
    raise RuntimeError(f"{method} {url.split('?')[0]}: {last}")


# ----------------------------------------------------------------- сценарий

def pick_topic():
    topics = STYLE["topics"]
    if env("TOPIC"):
        return env("TOPIC")
    return topics[NOW.toordinal() % len(topics)]  # ротация без повторов подряд


def recent_titles(limit=30):
    titles = []
    for p in sorted(PUBLISHED.glob("*/post.json"))[-limit:]:
        try:
            titles.append(json.loads(p.read_text(encoding="utf-8")).get("title", ""))
        except (OSError, ValueError):
            pass
    return [t for t in titles if t]


def validate_script(data):
    slides = data.get("slides")
    if not isinstance(slides, list) or len(slides) != 7:
        raise ValueError("Сценарий должен содержать ровно 7 кадров")
    for key in ("title", "caption"):
        if not str(data.get(key, "")).strip():
            raise ValueError(f"Нет поля {key}")
    for i, s in enumerate(slides, 1):
        for key in ("heading", "text", "image_prompt"):
            if not str(s.get(key, "")).strip():
                raise ValueError(f"Кадр {i}: пустое поле {key}")
        if len(s["text"]) > 180:
            raise ValueError(f"Кадр {i}: слишком длинная реплика")
        if len(s["heading"]) > 40:
            raise ValueError(f"Кадр {i}: слишком длинный заголовок")
    blob = " ".join([data["title"], data["caption"]] +
                    [s["heading"] + " " + s["text"] for s in slides]).lower()
    for bad in BLOCKLIST:
        if bad in blob:
            raise ValueError(f"Сценарий содержит запрещённую тему: {bad}")


def parse_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    return json.loads(text)


def ask_gemini():
    key = env("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Не задан GEMINI_API_KEY")
    client = genai.Client(api_key=key)
    topic = pick_topic()
    avoid = recent_titles()
    avoid_line = ("Не повторяй недавние названия: " + "; ".join(avoid) + ".") if avoid else ""
    hero = STYLE["hero"]
    prompt = f"""
Создай оригинальный психологический комикс на русском языке из ровно 7 кадров.
Тема выпуска: {topic}
Главный герой: {hero['name']}, {hero['description']}.
{avoid_line}
История должна быть жизненной, эмоциональной, без токсичной мотивации и псевдонаучных диагнозов.
Не ставь диагнозы, не обещай лечение, не изображай психологические советы как медицинский факт.
Не затрагивай суицид, самоповреждение, наркотики.
Структура: 1 сильный крючок; 2-5 развитие мини-истории; 6 поворот/осознание; 7 короткий эмоциональный финал.
Каждый кадр: короткий заголовок (до 5 слов), реплика/закадровый текст (до 18 слов),
image_prompt на английском: только сцена, ракурс, поза и эмоция Марка, место, свет (25-60 слов).
Внешность Марка и стиль в image_prompt НЕ описывай, они добавляются автоматически.
В image_prompt не должно быть текста, букв, вывесок и экранов с надписями.
Верни только валидный JSON:
{{"title":"до 7 слов","caption":"описание Instagram до 500 символов, 3-5 хештегов","slides":[{{"heading":"...","text":"...","image_prompt":"..."}}]}}
"""
    models = [m for m in ([env("GEMINI_MODEL")] + DEFAULT_GEMINI_MODELS) if m]
    models = list(dict.fromkeys(models))
    errors = []
    for model in models:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json", temperature=0.85))
                data = parse_json(resp.text)
                validate_script(data)
                print(f"Gemini: модель {model}, попытка {attempt + 1}")
                return data
            except ValueError as e:  # плохой JSON/сценарий — пробуем ту же модель ещё раз
                errors.append(f"{model}: {e}")
            except Exception as e:  # 404/429/503 и т.п. — переходим к следующей модели
                errors.append(f"{model}: {str(e)[:200]}")
                break
    raise RuntimeError("Gemini не вернул валидный сценарий:\n" + "\n".join(errors))


# ------------------------------------------------------------- изображения

def full_image_prompt(scene):
    hero = STYLE["hero"]
    return (f"{STYLE.get('art_style_en', '')}. "
            f"Character: {hero.get('description_en', '')}. {hero.get('continuity_en', '')} "
            f"Scene: {scene}. {STYLE.get('negative_en', 'No text.')}")[:1900]


def image_cloudflare(prompt, seed):
    acc, tok = env("CF_ACCOUNT_ID"), env("CF_API_TOKEN")
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    r = http_retry("POST", url, headers={"Authorization": f"Bearer {tok}"},
                   json={"prompt": prompt, "steps": int(env("CF_STEPS", "4")), "seed": seed}, timeout=180)
    if r.status_code != 200:
        raise RuntimeError(f"Cloudflare {r.status_code}: {r.text[:300]}")
    if r.headers.get("content-type", "").startswith("image/"):
        return r.content
    img = (r.json().get("result") or {}).get("image")
    if not img:
        raise RuntimeError(f"Cloudflare: нет изображения в ответе: {r.text[:300]}")
    return base64.b64decode(img)


def image_huggingface(prompt, seed):
    token = env("HF_TOKEN")
    endpoint = env("HF_IMAGE_ENDPOINT",
                   "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell")
    r = http_retry("POST", endpoint, headers={"Authorization": f"Bearer {token}", "Accept": "image/png"},
                   json={"inputs": prompt, "parameters": {"seed": seed}}, timeout=180)
    if r.status_code != 200:
        hint = ""
        if r.status_code in (402, 403):
            hint = " (нет кредитов Inference Providers: бесплатный аккаунт HF их больше не получает)"
        elif r.status_code in (404, 400):
            hint = " (модель недоступна у выбранного провайдера)"
        raise RuntimeError(f"Hugging Face {r.status_code}{hint}: {r.text[:300]}")
    return r.content


def image_providers():
    """Порядок: IMAGE_PROVIDERS (по умолчанию cloudflare,huggingface), только с заданными ключами."""
    order = [p.strip() for p in env("IMAGE_PROVIDERS", "cloudflare,huggingface").split(",") if p.strip()]
    available = []
    for p in order:
        if p == "cloudflare" and env("CF_ACCOUNT_ID") and env("CF_API_TOKEN"):
            available.append(("cloudflare", image_cloudflare))
        elif p == "huggingface" and env("HF_TOKEN"):
            available.append(("huggingface", image_huggingface))
    return available


def generate_image(prompt, index, seed=0):
    providers = image_providers()
    if not providers:
        raise RuntimeError("Нет ключей для генерации картинок: задайте CF_ACCOUNT_ID+CF_API_TOKEN или HF_TOKEN")
    WORK.mkdir(exist_ok=True)
    full = full_image_prompt(prompt)
    errors = []
    for name, fn in providers:
        try:
            raw = fn(full, seed)
            im = Image.open(io.BytesIO(raw))
            im.load()
            if min(im.size) < 512:
                raise RuntimeError(f"слишком маленькое изображение {im.size}")
            path = WORK / f"art_{TODAY}_{index}.png"
            im.convert("RGB").save(path)
            return path
        except Exception as e:
            errors.append(f"{name}: {str(e)[:250]}")
    raise RuntimeError(f"Кадр {index}: ни один провайдер не сгенерировал картинку:\n" + "\n".join(errors))


# ------------------------------------------------------------------- вёрстка

def font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    # load_default() не умеет кириллицу — лучше упасть, чем опубликовать «квадраты».
    raise RuntimeError("Не найден TrueType-шрифт с кириллицей (установите fonts-dejavu-core)")


def wrap(draw, text, fnt, max_width):
    words, lines, line = text.split(), [], ""
    for word in words:
        test = (line + " " + word).strip()
        if draw.textbbox((0, 0), test, font=fnt)[2] <= max_width:
            line = test
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def fit_text(draw, text, bold, max_w, max_lines, start, minimum):
    """Уменьшает шрифт, пока текст не поместится; молча ничего не обрезает."""
    for size in range(start, minimum - 1, -2):
        f = font(size, bold)
        lines = wrap(draw, text, f, max_w)
        widest = max((draw.textbbox((0, 0), ln, font=f)[2] for ln in lines), default=0)
        if len(lines) <= max_lines and widest <= max_w:
            return f, lines, size
    raise ValueError(f"Текст не помещается на слайд: {text[:50]!r}")


def compose(art_path, slide, number, title):
    art = Image.open(art_path).convert("RGB")
    target = W / H
    if art.width / art.height > target:
        nw = int(art.height * target)
        left = (art.width - nw) // 2
        art = art.crop((left, 0, left + nw, art.height))
    else:
        nh = int(art.width / target)
        top = max(0, (art.height - nh) // 2)
        art = art.crop((0, top, art.width, top + nh))
    art = art.resize((W, H), Image.Resampling.LANCZOS).convert("RGBA")

    probe = ImageDraw.Draw(art)
    max_w = W - 140
    hf, hlines, hsize = fit_text(probe, slide["heading"].upper(), True, max_w, 2, 46, 32)
    bf, blines, bsize = fit_text(probe, slide["text"], False, max_w, 5, 42, 30)
    h_step, b_step = int(hsize * 1.25), int(bsize * 1.35)
    block_h = len(hlines) * h_step + 18 + len(blines) * b_step
    top = H - 140 - block_h  # блок «прижат» к низу и не может налезть на футер

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    y0 = max(0, top - 170)
    for y in range(y0, H):
        alpha = int(230 * ((y - y0) / (H - y0)) ** 0.85)
        od.rectangle((0, y, W, y + 1), fill=(7, 8, 10, alpha))
    art = Image.alpha_composite(art, overlay)

    d = ImageDraw.Draw(art)
    orange = (245, 145, 65, 255)
    d.rounded_rectangle((38, 38, W - 38, H - 38), radius=22, outline=orange, width=5)
    d.text((70, 68), STYLE["brand"], font=font(30, True), fill=orange)
    counter = f"{number}/7"
    cw = d.textbbox((0, 0), counter, font=font(27, True))[2]
    d.text((W - 70 - cw, 68), counter, font=font(27, True), fill=(255, 255, 255, 230))
    y = top
    for line in hlines:
        d.text((70, y), line, font=hf, fill=orange)
        y += h_step
    y += 18
    for line in blines:
        d.text((70, y), line, font=bf, fill=(255, 255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0, 160))
        y += b_step
    d.text((70, H - 100), title[:42], font=font(23), fill=(225, 225, 225, 230))

    DEST.mkdir(parents=True, exist_ok=True)
    final = DEST / f"slide_{number}.jpg"
    art.convert("RGB").save(final, quality=92, optimize=True)
    return final


# ----------------------------------------------------------------- Instagram

def graph_base():
    host = env("META_GRAPH_HOST", "graph.facebook.com")
    version = env("META_GRAPH_VERSION", "v26.0")  # пустой секрет больше не ломает URL
    return f"https://{host}/{version}"


def gcheck(r, what):
    if not r.ok:
        raise RuntimeError(f"Meta API ({what}): HTTP {r.status_code}: {r.text[:600]}")
    return r.json()


def preflight_instagram():
    uid, token = env("IG_USER_ID"), env("META_ACCESS_TOKEN")
    if not uid or not token:
        print("Instagram: IG_USER_ID/META_ACCESS_TOKEN не заданы — публикация будет пропущена.")
        return False
    r = http_retry("GET", f"{graph_base()}/{uid}",
                   params={"fields": "username", "access_token": token}, timeout=30)
    info = gcheck(r, "проверка токена и IG_USER_ID")
    print(f"Instagram: токен действителен, аккаунт @{info.get('username')}")
    return True


def wait_public(urls, attempts=24, delay=10):
    """Meta скачивает картинки по URL; ждём, пока raw.githubusercontent их отдаст."""
    for url in urls:
        for i in range(attempts):
            try:
                r = requests.get(url, timeout=30, stream=True)
                ok = r.status_code == 200 and r.headers.get("content-type", "").startswith("image/")
                r.close()
                if ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(delay)
        else:
            raise RuntimeError(f"Слайд недоступен по публичному URL: {url}")


def wait_container(base, cid, token, what, attempts=36):
    for _ in range(attempts):
        r = http_retry("GET", f"{base}/{cid}", params={"fields": "status_code,status", "access_token": token}, timeout=30)
        j = gcheck(r, f"статус {what}")
        code = j.get("status_code")
        if code == "FINISHED":
            return
        if code in ("ERROR", "EXPIRED"):
            raise RuntimeError(f"Meta не смог обработать {what}: {j}")
        time.sleep(10)
    raise RuntimeError(f"Таймаут обработки {what} на стороне Meta")


def publish_instagram(slides, caption):
    uid, token = env("IG_USER_ID"), env("META_ACCESS_TOKEN")
    if not uid or not token:
        print("Instagram credentials missing: generated only; publication skipped.")
        return False
    base = graph_base()
    repo = env("GITHUB_REPOSITORY")
    ref = env("IMAGE_REF") or env("GITHUB_REF_NAME", "main")  # IMAGE_REF = SHA коммита, без кэша ветки
    urls = [f"https://raw.githubusercontent.com/{repo}/{ref}/published/{TODAY}/slide_{i}.jpg" for i in range(1, 8)]
    wait_public(urls)
    children = []
    for n, url in enumerate(urls, 1):
        r = http_retry("POST", f"{base}/{uid}/media",
                       data={"image_url": url, "is_carousel_item": "true", "access_token": token}, timeout=60)
        children.append(gcheck(r, f"контейнер слайда {n}")["id"])
    for n, cid in enumerate(children, 1):
        wait_container(base, cid, token, f"слайд {n}")
    r = http_retry("POST", f"{base}/{uid}/media", data={
        "media_type": "CAROUSEL", "children": ",".join(children),
        "caption": caption[:2200], "access_token": token}, timeout=60)
    creation_id = gcheck(r, "контейнер карусели")["id"]
    wait_container(base, creation_id, token, "карусель")
    # media_publish не повторяем автоматически: повтор мог бы создать дубль поста.
    r = requests.post(f"{base}/{uid}/media_publish", data={"creation_id": creation_id, "access_token": token}, timeout=60)
    post_id = gcheck(r, "публикация")["id"]
    receipt = {"date": TODAY, "instagram_media_id": post_id, "published_at": datetime.now(timezone.utc).isoformat()}
    try:
        pr = requests.get(f"{base}/{post_id}", params={"fields": "permalink", "access_token": token}, timeout=30)
        receipt["permalink"] = pr.json().get("permalink")
    except Exception:
        pass
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "instagram.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Instagram published:", receipt)
    return True


# ---------------------------------------------------------------------- main

def already_published():
    return (PUBLISHED / TODAY / "instagram.json").exists()


def reuse_existing():
    """Выпуск за сегодня уже собран и закоммичен, но не опубликован: не тратим квоты повторно."""
    src = PUBLISHED / TODAY
    if (src / "post.json").exists() and all((src / f"slide_{i}.jpg").exists() for i in range(1, 8)):
        shutil.copytree(src, DEST, dirs_exist_ok=True)
        return True
    return False


def generate():
    force = env("FORCE") == "1"
    if already_published() and not force:
        print(f"Выпуск {TODAY} уже опубликован в Instagram — пропуск (FORCE=1 чтобы повторить).")
        return None
    if not force and reuse_existing():
        print(f"Выпуск {TODAY} уже собран — повторно используем слайды.")
        return json.loads((DEST / "post.json").read_text(encoding="utf-8"))

    data = ask_gemini()
    data["caption"] = (data["caption"].strip() + "\n\n" + STYLE.get("disclaimer", "")).strip()
    seed = int(hashlib.sha256(TODAY.encode()).hexdigest(), 16) % (2 ** 31)
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = {"date": TODAY, "title": data["title"], "caption": data["caption"], "slides": []}
    for i, slide in enumerate(data["slides"], 1):
        art = generate_image(slide["image_prompt"], i, seed)
        final = compose(art, slide, i, data["title"])
        manifest["slides"].append({"file": final.name, "heading": slide["heading"], "text": slide["text"]})
        print(f"Слайд {i}/7 готов")
    (DEST / "post.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (DEST / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (DEST / "caption.txt").write_text(data["caption"], encoding="utf-8")
    print(f"Generated 7 slides in {DEST}")
    return data


def publish_today():
    if already_published():
        print("Сегодня уже опубликовано — пропуск.")
        return False
    post = DEST / "post.json"
    if not post.exists():
        print("Нет собранного выпуска за сегодня — нечего публиковать.")
        return False
    data = json.loads(post.read_text(encoding="utf-8"))
    return publish_instagram([DEST / f"slide_{i}.jpg" for i in range(1, 8)], data["caption"])


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "generate"
    if cmd == "preflight":
        preflight_instagram()
    elif cmd == "publish":
        publish_today()
    elif cmd == "generate":
        data = generate()
        if data and env("PUBLISH_NOW") == "1":
            publish_today()
    else:
        raise SystemExit(f"Неизвестная команда: {cmd}")


if __name__ == "__main__":
    main(sys.argv)
