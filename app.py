import streamlit as st
from PIL import Image
import requests
import uuid
from datetime import datetime
import io
import re
import base64
import json

# ── CONFIG ───────────────────────────────────────────────────────────────────
LANGFUSE_PUBLIC_KEY = "pk-lf-3c10cecd-0e53-4856-8fa5-375dddd10408"
LANGFUSE_SECRET_KEY = "sk-lf-b5ebc9a9-ab66-4e70-9556-2c3893102cba"
LANGFUSE_HOST       = "https://cloud.langfuse.com"

st.set_page_config(page_title="FoodSense AI", layout="centered")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-box{background:#1a1a2e;border-radius:10px;padding:14px 8px;
    text-align:center;border:1px solid #2a2a4a;margin-bottom:8px;}
.metric-box .val{font-size:1.3rem;font-weight:700;color:white;}
.metric-box .lbl{font-size:0.72rem;color:#aaa;margin-top:2px;}
.metric-box .ico{font-size:1.4rem;}
.risk-high{background:linear-gradient(135deg,#5f1e1e,#370d0d);
    border-left:4px solid #ff4d4d;border-radius:12px;
    padding:14px 18px;margin:6px 0;color:white;}
.risk-ok{background:linear-gradient(135deg,#1e5f2a,#0d3712);
    border-left:4px solid #4dff6e;border-radius:12px;
    padding:14px 18px;margin:6px 0;color:white;}
.risk-info{background:linear-gradient(135deg,#3a3a1e,#25250d);
    border-left:4px solid #ffd24d;border-radius:12px;
    padding:14px 18px;margin:6px 0;color:white;}
.nutrition-card{background:linear-gradient(135deg,#1e3a5f,#0d2137);
    border-radius:12px;padding:14px 18px;margin:6px 0;
    border-left:4px solid #4da6ff;color:white;}
.big-badge{font-size:2rem;font-weight:800;text-align:center;
    padding:20px;border-radius:16px;margin-bottom:12px;}
.fallback-banner{background:#1a2a3a;border:1px solid #4da6ff;
    border-radius:10px;padding:12px 16px;margin:8px 0;
    color:#cce4ff;font-size:0.88rem;}
</style>
""", unsafe_allow_html=True)

# ── KNOWLEDGE BASE ────────────────────────────────────────────────────────────
KNOWLEDGE = [
    "FSSAI: Sugar max 15g/100g. High sugar causes diabetes.",
    "FSSAI: Sodium max 500mg/100g. High sodium causes hypertension.",
    "FSSAI: Fat max 10g/100g for low-fat. Trans fat <0.2g/100g.",
    "IMA: Daily calories Men 2000-2500, Women 1800-2200 kcal.",
    "IMA: Protein 0.8-1g per kg body weight. Include pulses, dairy.",
    "FSSAI: Fiber min 3g/100g for high-fiber claim. Target 25-30g daily."
]

# ── PRODUCT FALLBACK DB ───────────────────────────────────────────────────────
PRODUCT_FALLBACKS = {
    "toned milk":   {"Calories":60.0,  "Protein":3.1, "Carbs":4.8,  "Sugar":3.3,  "Fat":2.0,  "Sodium":50.0,  "Fiber":0.0},
    "whole milk":   {"Calories":67.0,  "Protein":3.2, "Carbs":4.8,  "Sugar":5.1,  "Fat":3.5,  "Sodium":44.0,  "Fiber":0.0},
    "skimmed milk": {"Calories":36.0,  "Protein":3.5, "Carbs":5.0,  "Sugar":5.0,  "Fat":0.1,  "Sodium":52.0,  "Fiber":0.0},
    "biscuit":      {"Calories":480.0, "Protein":7.0, "Carbs":65.0, "Sugar":20.0, "Fat":22.0, "Sodium":400.0, "Fiber":2.0},
    "chips":        {"Calories":536.0, "Protein":7.0, "Carbs":53.0, "Sugar":0.5,  "Fat":34.0, "Sodium":500.0, "Fiber":4.8},
    "bread":        {"Calories":265.0, "Protein":9.0, "Carbs":49.0, "Sugar":5.0,  "Fat":3.2,  "Sodium":500.0, "Fiber":2.7},
    "yogurt":       {"Calories":61.0,  "Protein":3.5, "Carbs":4.7,  "Sugar":4.7,  "Fat":3.3,  "Sodium":36.0,  "Fiber":0.0},
    "oats":         {"Calories":389.0, "Protein":17.0,"Carbs":66.0, "Sugar":1.0,  "Fat":7.0,  "Sodium":2.0,   "Fiber":11.0},
    "juice":        {"Calories":45.0,  "Protein":0.5, "Carbs":11.0, "Sugar":9.0,  "Fat":0.1,  "Sodium":5.0,   "Fiber":0.2},
    "chocolate":    {"Calories":546.0, "Protein":5.0, "Carbs":60.0, "Sugar":48.0, "Fat":31.0, "Sodium":79.0,  "Fiber":7.0},
    "noodles":      {"Calories":138.0, "Protein":4.5, "Carbs":25.0, "Sugar":0.5,  "Fat":2.5,  "Sodium":890.0, "Fiber":1.0},
    "rice":         {"Calories":130.0, "Protein":2.7, "Carbs":28.0, "Sugar":0.1,  "Fat":0.3,  "Sodium":1.0,   "Fiber":0.4},
}

UNITS = {"Calories":"kcal","Protein":"g","Carbs":"g",
         "Sugar":"g","Fat":"g","Sodium":"mg","Fiber":"g"}
ICONS = {"Calories":"🔥","Protein":"💪","Carbs":"🌾",
         "Sugar":"🍬","Fat":"🧈","Sodium":"🧂","Fiber":"🥦"}

# ── VECTOR DB ─────────────────────────────────────────────────────────────────
def simple_embed(text):
    words = text.lower().split()
    return {w: words.count(w) for w in set(words)}

def cosine_sim(v1, v2):
    common = set(v1) & set(v2)
    if not common: return 0
    num = sum(v1[w]*v2[w] for w in common)
    d1 = sum(x**2 for x in v1.values())**0.5
    d2 = sum(x**2 for x in v2.values())**0.5
    return num/(d1*d2) if d1 and d2 else 0

class VectorDB:
    def __init__(self, docs):
        self.docs = docs
        self.embs = [simple_embed(d) for d in docs]
    def search(self, q, k=2):
        qe = simple_embed(q)
        scores = [cosine_sim(qe, e) for e in self.embs]
        return [self.docs[i] for i in sorted(range(len(scores)),
                key=lambda i: scores[i], reverse=True)[:k]]

db = VectorDB(KNOWLEDGE)

# ── LANGFUSE ──────────────────────────────────────────────────────────────────
def log_langfuse(trace_id, inp, out):
    try:
        requests.post(f"{LANGFUSE_HOST}/api/public/ingestion",
            headers={"Content-Type":"application/json"},
            json={"batch":[{"id":trace_id,"type":"trace-create","body":{
                "id":trace_id,"name":"food_rag","input":inp,"output":out,
                "timestamp":datetime.utcnow().isoformat()+"Z"},
                "publicKey":LANGFUSE_PUBLIC_KEY,
                "secretKey":LANGFUSE_SECRET_KEY}]},
            timeout=5)
    except: pass

# ── IMAGE HELPERS ─────────────────────────────────────────────────────────────
def img_to_base64(image: Image.Image, max_size=1024) -> str:
    w, h = image.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        image = image.resize((int(w*scale), int(h*scale)), Image.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=92)
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")

# ── CLAUDE VISION API ─────────────────────────────────────────────────────────
CLAUDE_PROMPT = """You are a food label analyzer. Look at this food product image carefully.

Extract ALL nutritional information visible on the label and return ONLY a JSON object (no markdown, no explanation) with exactly these keys:

{
  "product_name": "name of product",
  "ingredients": "main ingredients listed",
  "Calories": <number or null>,
  "Protein": <number or null>,
  "Carbs": <number or null>,
  "Sugar": <number or null>,
  "Fat": <number or null>,
  "Sodium": <number or null>,
  "Fiber": <number or null>
}

Rules:
- All nutritional values must be per 100g or 100ml
- Return only numbers (no units) for nutritional fields
- If a value is not visible or readable, return null
- Sodium: if given in mg return as mg, if in g convert to mg (multiply by 1000)
- Return ONLY the JSON, nothing else
"""

def analyze_with_claude(image: Image.Image, api_key: str) -> dict:
    b64 = img_to_base64(image)
    payload = {
        "model": "claude-opus-4-5",
        "max_tokens": 500,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": b64
                }},
                {"type": "text", "text": CLAUDE_PROMPT}
            ]
        }]
    }
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
        },
        json=payload,
        timeout=30
    )
    if r.status_code != 200:
        raise Exception(f"API error {r.status_code}: {r.text[:200]}")
    
    text = r.json()["content"][0]["text"].strip()
    # Strip markdown fences if present
    text = re.sub(r"^```[a-z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text)
    return json.loads(text)

# ── DETECT PRODUCT FOR FALLBACK ───────────────────────────────────────────────
def detect_product(text: str):
    t = text.lower()
    for key in PRODUCT_FALLBACKS:
        if key in t: return key
    if "milk" in t:   return "toned milk"
    if "chip" in t or "snack" in t: return "chips"
    if "bread" in t:  return "bread"
    if "biscuit" in t or "cookie" in t: return "biscuit"
    if "oat" in t:    return "oats"
    if "juice" in t:  return "juice"
    if "chocolate" in t or "choco" in t: return "chocolate"
    if "noodle" in t or "maggi" in t: return "noodles"
    if "rice" in t:   return "rice"
    if "curd" in t or "yogurt" in t or "dahi" in t: return "yogurt"
    return None

# ── ASSESS ────────────────────────────────────────────────────────────────────
def assess(nutrients: dict):
    risks, positives = [], []
    checks = {
        "Sugar":  (nutrients.get("Sugar"),  15,  "g",  "FSSAI limit 15g/100g",  "Linked to diabetes and obesity."),
        "Sodium": (nutrients.get("Sodium"), 500, "mg", "FSSAI limit 500mg/100g","Raises blood pressure."),
        "Fat":    (nutrients.get("Fat"),    10,  "g",  "Low-fat threshold 10g", "Risk of cardiovascular disease."),
    }
    for name, (val, limit, unit, rule, detail) in checks.items():
        if val is None: continue
        if val > limit:
            risks.append((name, f"{val}{unit}/100g exceeds {rule}", detail))
        else:
            positives.append((name, f"{val}{unit}/100g — within safe limits ✅"))

    fiber = nutrients.get("Fiber")
    if fiber is not None:
        if fiber >= 3:
            positives.append(("Fiber", f"{fiber}g/100g — high-fiber ✅"))
        else:
            positives.append(("Fiber", f"{fiber}g/100g — low, aim 25-30g/day ℹ️"))

    return risks, positives, "HIGH" if risks else "LOW"

# ── MAIN PIPELINE ─────────────────────────────────────────────────────────────
def analyze_food(image: Image.Image, api_key: str):
    trace_id = str(uuid.uuid4())
    status = st.empty(); prog = st.progress(0)

    status.markdown("🔍 **Reading food label with AI vision...**")
    prog.progress(20)

    fallback_used = None
    raw_info = {}

    try:
        raw_info = analyze_with_claude(image, api_key)
        prog.progress(60)
    except Exception as e:
        st.warning(f"Vision analysis issue: {e}. Using product database fallback.")

    # Extract nutrients
    nutrients = {k: raw_info.get(k) for k in ["Calories","Protein","Carbs","Sugar","Fat","Sodium","Fiber"]}

    # Fallback if fewer than 2 values
    found = sum(1 for v in nutrients.values() if v is not None)
    if found < 2:
        pname = raw_info.get("product_name","") + " " + raw_info.get("ingredients","")
        ptype = detect_product(pname)
        if ptype:
            fallback_used = ptype.title()
            for k, v in PRODUCT_FALLBACKS[ptype].items():
                nutrients[k] = v

    status.markdown("📚 **Matching FSSAI standards...**")
    prog.progress(75)
    full_text = " ".join(str(v) for v in raw_info.values())
    retrieved = list(set(
        s for chunk in [full_text[i:i+80] for i in range(0, len(full_text), 80)]
        for s in db.search(chunk, k=1)
    ))[:2]

    status.markdown("⚖️ **Generating safety report...**")
    prog.progress(90)
    risks, positives, overall_risk = assess(nutrients)
    prog.progress(100); prog.empty(); status.empty()

    log_langfuse(trace_id, {"image": True},
                 {"nutrients": nutrients, "risk": overall_risk})

    return raw_info, nutrients, risks, positives, overall_risk, retrieved, fallback_used

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🧠 FoodSense AI")
st.caption("✨ Eat Smarter. Live Better. — Upload a food label to instantly know what's safe and what's not.")

# API Key input
with st.sidebar:
    st.header("⚙️ Setup")
    api_key = st.text_input("🔑 Anthropic API Key", type="password",
                             placeholder="sk-ant-...",
                             help="Get your key from console.anthropic.com")
    st.caption("Your key is never stored or logged.")
    st.divider()
    st.header("Pipeline")
    for num, title, desc in [
        ("1","Image Upload",  "Preview shown instantly"),
        ("2","AI Vision",     "Label read by Claude AI"),
        ("3","JSON Parse",    "Values extracted cleanly"),
        ("4","Auto Fallback", "Product DB if needed"),
        ("5","Vector DB",     "FSSAI standards matched"),
        ("6","Assessment",    "Safety report generated"),
    ]:
        st.markdown(f"**{num}. {title}**  \n<small>{desc}</small>",
                    unsafe_allow_html=True)
    st.divider()
    st.metric("FSSAI Standards", len(KNOWLEDGE))
    st.metric("Product Fallbacks", len(PRODUCT_FALLBACKS))
    st.caption("✅ Observability logging active")

if not api_key:
    st.info("👈 Enter your Anthropic API key in the sidebar to get started.\n\nGet one free at **console.anthropic.com**")
    st.stop()

uploaded = st.file_uploader("Upload food label image", type=["jpg","jpeg","png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")

    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(image, caption=f"📸 {uploaded.name}", use_container_width=True)
    with col2:
        st.markdown(f"""
        **📁 File:** `{uploaded.name}`  
        **📦 Size:** {round(uploaded.size/1024, 1)} KB  
        **📐 Dimensions:** {image.width} × {image.height} px
        """)
        analyze_btn = st.button("🔬 Analyze Label", use_container_width=True, type="primary")

    if analyze_btn:
        raw_info, nutrients, risks, positives, overall_risk, standards, fallback_used = analyze_food(image, api_key)

        st.divider()

        if fallback_used:
            st.markdown(
                f'<div class="fallback-banner">ℹ️ <strong>Label partially readable</strong> — '
                f'Showing standard values for <strong>{fallback_used}</strong>. '
                f'For exact values, try a clear front-facing photo.</div>',
                unsafe_allow_html=True)

        # Product name if detected
        if raw_info.get("product_name"):
            st.markdown(f"### 🏷️ {raw_info['product_name']}")

        if overall_risk == "HIGH":
            st.markdown('<div class="big-badge" style="background:#3a0000;color:#ff4d4d;border:2px solid #ff4d4d;">🔴 HIGH RISK</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="big-badge" style="background:#003a0a;color:#4dff6e;border:2px solid #4dff6e;">🟢 LOW RISK</div>', unsafe_allow_html=True)

        tab1, tab2, tab3 = st.tabs(["📊 Nutrition Facts", "⚖️ Safety Report", "📚 Standards"])

        with tab1:
            st.subheader("Nutritional Values (per 100ml / 100g)")
            cols = st.columns(4)
            for i, (name, val) in enumerate(nutrients.items()):
                unit    = UNITS[name]
                display = f"{val}{unit}" if val is not None else "N/A"
                with cols[i % 4]:
                    st.markdown(f"""
                    <div class="metric-box">
                        <div class="ico">{ICONS[name]}</div>
                        <div class="lbl">{name}</div>
                        <div class="val">{display}</div>
                    </div>""", unsafe_allow_html=True)

            if raw_info.get("ingredients"):
                st.markdown(f"**🧂 Ingredients:** {raw_info['ingredients']}")

            with st.expander("🔎 Raw data extracted from label"):
                st.json(raw_info)

        with tab2:
            if not risks and not positives:
                st.warning("⚠️ Could not parse values. Try a clearer front-facing photo.")
            else:
                if risks:
                    st.markdown("### ⚠️ Issues Detected")
                    for name, summary, detail in risks:
                        st.markdown(f'<div class="risk-high"><strong>🔴 {name}: {summary}</strong><br><small>{detail}</small></div>', unsafe_allow_html=True)
                if positives:
                    st.markdown("### ✅ Positive Aspects")
                    for name, summary in positives:
                        st.markdown(f'<div class="risk-ok"><strong>🟢 {name}:</strong> {summary}</div>', unsafe_allow_html=True)

            st.markdown("### 💡 Recommendation")
            st.markdown('<div class="risk-info">🥗 Limit processed foods high in sugar and sodium. Prioritize whole grains, pulses, and dairy. Aim for a balanced plate per IMA guidelines.</div>', unsafe_allow_html=True)

        with tab3:
            st.markdown("### 📋 FSSAI & IMA Standards Applied")
            for s in KNOWLEDGE:
                st.markdown(f'<div class="nutrition-card">📌 {s}</div>', unsafe_allow_html=True)