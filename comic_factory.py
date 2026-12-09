import os, json, time, textwrap, random, hashlib
from pathlib import Path
from datetime import datetime, timezone
import requests
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from google import genai
from google.genai import types

ROOT = Path(__file__).parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
STYLE = json.loads((ROOT / "config/style.json").read_text(encoding="utf-8"))
W, H = STYLE["width"], STYLE["height"]
TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")
DEST = OUT / TODAY
DEST.mkdir(parents=True, exist_ok=True)

def ask_gemini():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Не задан GEMINI_API_KEY")
    client = genai.Client(api_key=key)
    topic = random.choice(STYLE["topics"])
    prompt = f"""
Создай оригинальный психологический комикс на русском языке из ровно 7 кадров.
Тема выпуска: {topic}
Главный герой: {STYLE['hero']['description']}.
Визуальная стилистика: {STYLE['art_style']}.
История должна быть жизненной, эмоциональной, без токсичной мотивации и псевдонаучных диагнозов.
Не ставь диагнозы, не обещай лечение, не изображай психологические советы как медицинский факт.
Структура: 1 сильный крючок; 2-5 развитие мини-истории; 6 поворот/осознание; 7 короткий эмоциональный финал.
Каждый кадр: короткий заголовок (до 5 слов), реплика/закадровый текст (до 18 слов), отдельный подробный английский image_prompt.
В каждом image_prompt повторяй описание героя и стиль. Изображение должно быть без текста и букв.
Верни только валидный JSON:
{{"title":"до 7 слов","caption":"описание Instagram до 500 символов, 3-5 хештегов","slides":[{{"heading":"...","text":"...","image_prompt":"..."}}]}}
"""
    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.85)
    )
    data = json.loads(response.text)
    if len(data.get("slides", [])) != 7:
        raise ValueError("Сценарий должен содержать ровно 7 кадров")
    for s in data["slides"]:
        if len(s.get("text", "")) > 180:
            raise ValueError("Слишком длинная реплика")
    return data

def generate_image(prompt, index):
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("Не задан HF_TOKEN")
    endpoint = os.getenv("HF_IMAGE_ENDPOINT", "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell")
    full_prompt = f"{STYLE['art_style']}. {STYLE['hero']['continuity']}. {prompt}. No text, no letters, no captions, no watermark. Portrait 4:5 composition."
    r = requests.post(endpoint, headers={"Authorization": f"Bearer {token}", "Accept": "image/png"}, json={"inputs": full_prompt}, timeout=180)
    if r.status_code != 200:
        raise RuntimeError(f"Hugging Face image error {r.status_code}: {r.text[:500]}")
    path = DEST / f"art_{index}.png"
    path.write_bytes(r.content)
    return path

def font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def wrap(draw, text, fnt, max_width):
    words, lines, line = text.split(), [], ""
    for word in words:
        test = (line + " " + word).strip()
        if draw.textbbox((0,0), test, font=fnt)[2] <= max_width:
            line = test
        else:
            if line: lines.append(line)
            line = word
    if line: lines.append(line)
    return lines

def compose(art_path, slide, number, title):
    art = Image.open(art_path).convert("RGB")
    # Crop to 4:5 while preserving the center of the illustration.
    target_ratio = W / H
    ratio = art.width / art.height
    if ratio > target_ratio:
        nw = int(art.height * target_ratio); left = (art.width - nw)//2
        art = art.crop((left, 0, left+nw, art.height))
    else:
        nh = int(art.width / target_ratio); top = max(0, (art.height-nh)//2)
        art = art.crop((0, top, art.width, top+nh))
    art = art.resize((W,H), Image.Resampling.LANCZOS)
    # Dark gradient behind legible editorial typography.
    overlay = Image.new("RGBA", (W,H), (0,0,0,0))
    od = ImageDraw.Draw(overlay)
    for y in range(760,H):
        alpha = int(215 * ((y-760)/(H-760)))
        od.rectangle((0,y,W,y+1), fill=(7,8,10,alpha))
    art = Image.alpha_composite(art.convert("RGBA"), overlay)
    d = ImageDraw.Draw(art)
    orange = (245,145,65,255)
    d.rounded_rectangle((38,38,W-38,H-38), radius=22, outline=orange, width=5)
    d.text((70,68), STYLE["brand"], font=font(30,True), fill=orange)
    d.text((W-160,68), f"{number}/7", font=font(27,True), fill=(255,255,255,230))
    d.text((70,900), slide["heading"].upper(), font=font(45,True), fill=orange)
    lines = wrap(d, slide["text"], font(42), W-140)
    y = 980
    for line in lines[:4]:
        d.text((70,y), line, font=font(42), fill=(255,255,255,255), stroke_width=1, stroke_fill=(0,0,0,160))
        y += 58
    d.text((70,H-100), title[:42], font=font(23), fill=(225,225,225,230))
    final = DEST / f"slide_{number}.jpg"
    art.convert("RGB").save(final, quality=94, optimize=True)
    return final

def publish_instagram(slides, caption):
    uid, token = os.getenv("IG_USER_ID"), os.getenv("META_ACCESS_TOKEN")
    if not uid or not token:
        print("Instagram credentials missing: generated only; publication skipped.")
        return False
    version = os.getenv("META_GRAPH_VERSION", "v22.0")
    base = f"https://graph.facebook.com/{version}"
    # Public raw.githubusercontent URLs become available after workflow commits files.
    repo = os.getenv("GITHUB_REPOSITORY")
    ref = os.getenv("GITHUB_REF_NAME", "main")
    urls = [f"https://raw.githubusercontent.com/{repo}/{ref}/published/{TODAY}/slide_{i}.jpg" for i in range(1,8)]
    children = []
    for url in urls:
        r = requests.post(f"{base}/{uid}/media", data={"image_url":url,"is_carousel_item":"true","access_token":token}, timeout=60)
        r.raise_for_status(); children.append(r.json()["id"])
    for _ in range(30):
        statuses = []
        for cid in children:
            s = requests.get(f"{base}/{cid}", params={"fields":"status_code","access_token":token}, timeout=30)
            s.raise_for_status(); statuses.append(s.json().get("status_code","FINISHED"))
        if all(x == "FINISHED" for x in statuses): break
        if any(x == "ERROR" for x in statuses): raise RuntimeError("Meta не смог обработать один из слайдов")
        time.sleep(10)
    r = requests.post(f"{base}/{uid}/media", data={"media_type":"CAROUSEL","children":",".join(children),"caption":caption,"access_token":token}, timeout=60)
    r.raise_for_status(); creation_id = r.json()["id"]
    r = requests.post(f"{base}/{uid}/media_publish", data={"creation_id":creation_id,"access_token":token}, timeout=60)
    r.raise_for_status()
    print("Instagram published:", r.json().get("id"))
    return True

def main():
    data = ask_gemini()
    manifest = {"date":TODAY, "title":data["title"], "caption":data["caption"], "slides":[]}
    for i, slide in enumerate(data["slides"], 1):
        art = generate_image(slide["image_prompt"], i)
        final = compose(art, slide, i, data["title"])
        manifest["slides"].append({"file":final.name, "heading":slide["heading"], "text":slide["text"]})
    (DEST/"post.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (DEST/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    # Publish only after files are committed by the workflow's second step.
    (DEST/"caption.txt").write_text(data["caption"], encoding="utf-8")
    print(f"Generated 7 slides in {DEST}")
    if os.getenv("PUBLISH_NOW") == "1":
        publish_instagram([DEST/f"slide_{i}.jpg" for i in range(1,8)], data["caption"])

if __name__ == "__main__":
    main()
