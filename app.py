import os, io, time, re, hashlib, zipfile
import pandas as pd
import numpy as np
import streamlit as st

# Optional QR
try:
    import qrcode
    QR_OK = True
except Exception:
    QR_OK = False

# ---- Secrets → ENV bridge ----
try:
    os.environ.setdefault("OPENAI_API_KEY", st.secrets.get("OPENAI_API_KEY",""))
except Exception:
    pass

st.set_page_config(page_title="ReviewRocket — Ask for Reviews", page_icon="🚀", layout="wide")
st.title("🚀 ReviewRocket — Review Requests (WA/SMS/Email + QR)")
st.caption("Upload customers CSV → personalized review messages + unique links + optional QR ZIP. OpenAI optional.")

# ---------------- OpenAI helper (with retry) ----------------
def ai_text(prompt: str, system: str = "", temperature: float = 0.6, max_tokens: int = 700):
    key = os.getenv("OPENAI_API_KEY") or st.session_state.get("OPENAI_API_KEY","")
    if not key:
        return None, "Missing OPENAI_API_KEY"
    try:
        from openai import OpenAI, RateLimitError
        client = OpenAI(api_key=key)
        delay, last = 1.0, None
        for _ in range(5):
            try:
                r = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role":"system","content":system},{"role":"user","content":prompt}],
                    temperature=temperature, max_tokens=max_tokens
                )
                return (r.choices[0].message.content or "").strip(), None
            except RateLimitError as e:
                last = str(e); time.sleep(delay); delay = min(delay*1.8, 10)
        return None, last or "Rate limited"
    except Exception as e:
        return None, str(e)

# ---------------- Helpers ----------------
def norm_phone(s: str):
    s = re.sub(r"\D", "", str(s or ""))
    if s.startswith("00"): s = s[2:]
    if s.startswith("92") and len(s) >= 12: return s
    if s.startswith("0"): return "92" + s[1:]
    if len(s) == 10 and s.startswith("3"): return "92" + s  # local mobile 3xxxxxxxxx
    return s

def short_code(name, phone, order_id=""):
    base = f"{name}|{phone}|{order_id}"
    return hashlib.sha1(base.encode("utf-8")).hexdigest()[:10]

def make_link(base, code):
    base = (base or "").strip()
    if not base: return ""
    return base.rstrip("/") + "/" + code

UNSUB_WORDS = {"stop","unsub","unsubscribe","remove","optout","opt-out"}

def flagged_unsub(txt):
    if not txt: return False
    t = str(txt).lower()
    return any(w in t for w in UNSUB_WORDS)

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Settings")
    st.session_state["OPENAI_API_KEY"] = st.text_input("OPENAI_API_KEY (optional)", os.getenv("OPENAI_API_KEY",""), type="password")
    brand = st.text_input("Brand*", "TickCom Solutions")
    platforms = st.multiselect("Review platforms", ["Google","Facebook","Instagram","Shopify"], default=["Google"])
    google_link = st.text_input("Google review URL (optional)", "")
    fb_link     = st.text_input("Facebook page URL (optional)", "")
    insta_link  = st.text_input("Instagram profile URL (optional)", "")
    shop_link   = st.text_input("Shopify product/store URL (optional)", "")

    st.markdown("---")
    base_link = st.text_input("Your review landing base (optional)", "https://tickcomsolutions.com/review")
    include_qr = st.checkbox("Generate QR codes (ZIP)", True)
    st.caption("Base link + auto code → unique link per customer (and QR).")

    st.markdown("---")
    lang = st.selectbox("Language", ["Mix (Roman Urdu + English)","English only"], 0)
    tone = st.selectbox("Tone", ["Friendly","Polite","Professional","Playful"], 0)

# ---------------- Inputs ----------------
st.write("**CSV columns (suggested):** `name,phone,email,last_order,notes`  (extra columns allowed)")
file = st.file_uploader("Upload customers CSV", type=["csv"])

throttle = st.slider("Preview rows (for big CSV)", 10, 1000, 200, step=10)

# ---------------- Generator ----------------
def build_prompt(row, brand, lang, tone, links):
    name = row.get("name") or "there"
    order = row.get("last_order") or ""
    note  = (row.get("notes") or "")[:120]
    platform_lines = []
    for k,v in links.items():
        if v: platform_lines.append(f"{k}: {v}")
    ps = ("\n".join(platform_lines)).strip()
    return f"""
Write 3 concise review request messages for {brand} to send to a past customer.
Customer first name: {name}
Last order: {order}
Extra notes (optional): {note}
Language: {"Roman Urdu + English mix" if lang.startswith("Mix") else "English only"}
Tone: {tone}. Avoid emojis. 280 chars max per message.
If unique review link is provided, mention it once. Also include 'Reply STOP to opt-out' line politely.
Return lines labeled 1:, 2:, 3:. If links list exists, you may add: 
{ps if ps else "(no fixed platform links)"}
""".strip()

def fallback_msgs(row, brand, lang, link):
    name = row.get("name") or "there"
    en = lang.startswith("English")
    stop = "Reply STOP to opt-out."
    if en:
        base = [
            f"Hi {name}, thanks for choosing {brand}! Could you spare a minute to review us? It helps a lot. {link} {stop}",
            f"Hey {name}! Hope you loved your recent order. A short review for {brand} would mean the world: {link} {stop}",
            f"Hi {name}, quick favor? Share your experience with {brand}: {link} {stop}"
        ]
    else:
        base = [
            f"Assalamualaikum {name}, {brand} choose karne ka shukriya! 1 min review kar dein? {link} {stop}",
            f"Hey {name}! Recent order pasand aya? {brand} ko chhota sa review mil jaye to acha lagega: {link} {stop}",
            f"Hi {name}, ek chhoti si guzarish — apna experience share karein: {link} {stop}"
        ]
    return base

# ---------------- Run ----------------
if file and st.button("🚀 Generate requests", type="primary", use_container_width=True):
    df = pd.read_csv(file).fillna("")
    if df.empty:
        st.error("CSV empty."); st.stop()

    # ensure standard cols
    for col in ["name","phone","email","last_order","notes"]:
        if col not in df.columns: df[col] = ""

    # normalize phones
    df["phone_norm"] = df["phone"].apply(norm_phone)

    links_map = {"Google": google_link.strip(), "Facebook": fb_link.strip(), "Instagram": insta_link.strip(), "Shopify": shop_link.strip()}

    out_rows = []
    qr_zip = io.BytesIO()
    zf = zipfile.ZipFile(qr_zip, "w", zipfile.ZIP_DEFLATED) if include_qr and QR_OK else None

    with st.spinner("Drafting messages…"):
        for r in df.to_dict(orient="records")[:throttle]:
            code = short_code(r.get("name",""), r.get("phone",""), r.get("last_order",""))
            uniq = make_link(base_link, code) if base_link else ""
            prefer = next((links_map[p] for p in platforms if links_map[p]), "")  # first available fixed link
            final_link = uniq or prefer or ""

            prompt = build_prompt(r, brand, lang, tone, links_map | {"Unique": final_link})
            text, err = ai_text(prompt, system="You are a considerate customer success assistant.", temperature=0.7, max_tokens=500)
            if err or not text:
                msgs = fallback_msgs(r, brand, lang, final_link or "[your review link]")
            else:
                # parse 1..3 lines
                lines = [l.strip() for l in text.splitlines() if l.strip()]
                def pick(ix, default):
                    for l in lines:
                        if l.startswith(f"{ix}:") or l.lower().startswith(f"{ix})"):
                            return l.split(":",1)[-1].strip()
                    return default
                msgs = [
                    pick(1, None) or fallback_msgs(r, brand, lang, final_link or "[link]")[0],
                    pick(2, None) or fallback_msgs(r, brand, lang, final_link or "[link]")[1],
                    pick(3, None) or fallback_msgs(r, brand, lang, final_link or "[link]")[2],
                ]

            # QR build
            if zf is not None and final_link:
                try:
                    img = qrcode.make(final_link)
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    buf.seek(0)
                    safe = re.sub(r"[^a-zA-Z0-9_-]+","_", (r.get('name') or 'customer'))
                    zf.writestr(f"{safe}_{code}.png", buf.read())
                except Exception:
                    pass

            out_rows.append({
                **r,
                "phone_send": df.loc[df["phone"]==r["phone"],"phone_norm"].values[0],
                "unique_code": code,
                "unique_link": uniq,
                "msg_1": msgs[0],
                "msg_2": msgs[1],
                "msg_3": msgs[2],
                "unsub_flag": flagged_unsub(r.get("notes","")),
            })

    if zf is not None:
        zf.close()
        qr_zip.seek(0)

    out = pd.DataFrame(out_rows)
    st.success(f"Prepared {len(out)} review request sets (showing up to {throttle}).")
    st.dataframe(out[["name","phone_send","unique_link","msg_1","msg_2","msg_3","unsub_flag"]], use_container_width=True)

    # Downloads
    buf = io.BytesIO(); out.to_csv(buf, index=False, encoding="utf-8")
    st.download_button("⬇️ Download review_requests.csv", buf.getvalue(), "review_requests.csv", "text/csv")

    # TXT (WA broadcast helpers)
    lines = []
    for r in out.to_dict(orient="records"):
        lines += [
            f"{r['phone_send']}: {r['msg_1']}",
            f"{r['phone_send']}: {r['msg_2']}",
            f"{r['phone_send']}: {r['msg_3']}",
            ""
        ]
    st.download_button("⬇️ Download wa_text.txt", "\n".join(lines).encode("utf-8"), "wa_text.txt", "text/plain")

    # QR ZIP
    if include_qr and QR_OK and base_link:
        st.download_button("⬇️ Download QR ZIP", qr_zip.getvalue(), "qr_codes.zip", "application/zip")

st.markdown("---")
st.caption("Compliance tip: Approved templates + opt-in audience use karein. Offer ‘STOP’ unsubscribe. Small batches + delay help avoid blocks.")
