"""Iron Signal Check: Streamlit backend that reads a week of check-ins with
Claude, cites hand-checked sources from sources.json, and finds local
testing options live with Tavily.

Run:  streamlit run app.py
Keys: .streamlit/secrets.toml or environment variables
      ANTHROPIC_API_KEY, TAVILY_API_KEY
"""

import base64
import html
import json
import os
import re
from datetime import date, timedelta
from pathlib import Path

import streamlit as st
from anthropic import Anthropic
from tavily import TavilyClient

# Fable 5.2 reads the week and writes the summary; Opus 5.5 does the local research step.
MODEL = os.environ.get("CLAUDE_MODEL", "claude-fable-5-2")
RESEARCH_MODEL = os.environ.get("CLAUDE_RESEARCH_MODEL", "claude-opus-5-5")
COUNTIES = ["Wake", "Durham", "Orange"]
TRUSTED_DOMAINS = ["nih.gov", "mayoclinic.org", "acog.org", "clevelandclinic.org"]
DISCLAIMER = (
    "This tool spots patterns worth discussing with your doctor. "
    "It is not medical advice and does not diagnose."
)
HERE = Path(__file__).parent
PATTERN_CACHE = HERE / "cache_pattern.json"
SOURCES_FILE = HERE / "sources.json"  # hand-checked patient sources, always used
ASK_CARD_FILE = HERE / "ask_card.json"  # appointment questions, each cited to sources.json

# Same fictional week as the web page's "Load demo week".
DEMO_DAYS = [
    (7, "none", "some", "no", "normal", "some", "yes", 7.5),
    (6, "mild", "some", "no", "normal", "none", "no", 7),
    (6, "mild", "some", "no", "heavy", "some", "no", 6.5),
    (5, "mild", "a lot", "yes", "heavy", "none", "no", 6.5),
    (4, "bad", "a lot", "yes", "very heavy", "some", "yes", 6),
    (4, "bad", "a lot", "yes", "very heavy", "none", "no", 5.5),
    (3, "bad", "a lot", "yes", "heavy", "a full serving", "yes", 6),
]


def demo_week():
    start = date.today() - timedelta(days=6)
    keys = ["energy", "brainFog", "hairShedding", "dizzyStanding", "periodFlow",
            "ironFood", "supplement", "sleepHours"]
    days = []
    for i, row in enumerate(DEMO_DAYS):
        day = dict(zip(keys, row))
        day["date"] = (start + timedelta(days=i)).isoformat()
        day["redFlagSymptoms"] = "no"
        days.append(day)
    return {"tool": "iron-signal-check", "demo": True, "checkIns": days}


def secret(name):
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.environ.get(name)


def parse_week(text):
    data = json.loads(text)
    if isinstance(data, list):
        data = {"checkIns": data}
    if not isinstance(data, dict) or not data.get("checkIns"):
        raise ValueError("Expected the JSON from 'Get my pattern read', with a checkIns list.")
    return data


def extract_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


def ask_claude(system, user, model=None, effort="medium"):
    # Both models always think, and thinking counts toward max_tokens, so leave room.
    client = Anthropic(api_key=secret("ANTHROPIC_API_KEY"))
    resp = client.beta.messages.create(
        model=model or MODEL,
        max_tokens=16000,
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if a safety check declines, the API retries on a fallback model
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("Claude declined this request")
    return "".join(b.text for b in resp.content if b.type == "text")


SYSTEM = (
    "You help a woman understand whether her symptom log is worth raising with her doctor. "
    "You never diagnose, never say she has a condition, and never suggest doses. "
    "You explain patterns in plain, warm language at an 8th-grade reading level, "
    "and tie every point to her own logged data."
)


def pattern_read(week):
    prompt = (
        "Here is her last 7 days of check-ins as JSON:\n"
        f"{json.dumps(week['checkIns'], indent=2)}\n\n"
        "Write it in her voice, first person ('I', 'my'), as what she would tell her doctor.\n"
        "Reply with JSON only, no other text, in exactly this shape:\n"
        '{"headline": "one sentence on the pattern, first person",\n'
        ' "why": ["3 short first-person bullets, each citing days or counts from her log"],\n'
        ' "ask_for": "what I will ask for, e.g. a ferritin test, not just a basic blood count",\n'
        f' "disclaimer": "{DISCLAIMER}"}}'
    )
    result = extract_json(ask_claude(SYSTEM, prompt))
    result["disclaimer"] = DISCLAIMER  # fixed line, whatever the model wrote
    return result


def local_cache_path(county):
    return HERE / f"cache_local_{county.lower()}.json"


def find_local_testing(county):
    """Tavily search for live local sources, then Claude turns them into a
    structured list of places to get tested. Only listed sources are used."""
    client = TavilyClient(api_key=secret("TAVILY_API_KEY"))
    queries = [
        f"{county} County NC health department women's health clinic services",
        f"free or sliding scale clinic blood tests {county} County North Carolina",
        "ferritin blood test without a doctor's order price North Carolina lab",
    ]
    seen, results = set(), []
    for q in queries:
        res = client.search(query=q, search_depth="advanced", max_results=5)
        for r in res.get("results", []):
            if r["url"] not in seen:
                seen.add(r["url"])
                results.append({"title": r.get("title", r["url"]), "url": r["url"],
                                "content": r.get("content", "")[:700]})
    refs = "\n".join(f"- {r['title']} | {r['url']} | {r['content']}" for r in results)
    prompt = (
        f"A woman in {county} County, North Carolina wants to get a ferritin (iron stores) "
        "blood test. From ONLY the search results below, list up to 5 real places or "
        "options she could use. Skip anything not in or near the Triangle, unless it is a "
        "statewide or online lab option. Never invent a name, price, address or phone number; "
        "if the results don't say, write \"Check the link\".\n\n"
        "Reply with JSON only, in this shape:\n"
        '{"places": [{"name": "...", "type": "health department | community clinic | '
        'lab, no doctor needed | other", "cost": "what the source says about cost", '
        '"how": "one line on how to get seen or tested", "url": "source url"}]}\n\n'
        f"Search results:\n{refs}"
    )
    places = extract_json(ask_claude(SYSTEM, prompt, model=RESEARCH_MODEL, effort="high")).get("places", [])
    known = {r["url"] for r in results}
    return [p for p in places
            if isinstance(p, dict) and p.get("name") and p.get("url") in known][:5]


def doctor_summary(week, read, sources, places=None):
    refs = "\n".join(f"[{i + 1}] {s['title']} ({s['url']}): "
                     f"{s.get('content') or s.get('excerpt', '')}"
                     for i, s in enumerate(sources))
    prompt = (
        "Write a one-page note she can hand her doctor, in Markdown, first person, under 350 words.\n"
        "Sections: What I've noticed (dates and counts from her log), What I'm taking, "
        "Why I'm asking (cite only the sources below as [1], [2], [3]), "
        "What I'd like to ask about.\n"
        "Output only the note itself, starting with the heading '# Note for my doctor'. "
        "No message to me before or after it.\n"
        f"End with this line exactly: \"{DISCLAIMER}\"\n\n"
        f"Her check-ins:\n{json.dumps(week['checkIns'], indent=2)}\n\n"
        f"Pattern read:\n{json.dumps(read, indent=2)}\n\n"
        f"Sources (use only these):\n{refs}"
    )
    if places:
        prompt += ("\n\nAdd a short last section, 'Where I can get tested locally', listing these "
                   "options by name with their links, adding nothing new:\n"
                   + json.dumps(places, indent=2))
    note = ask_claude(SYSTEM, prompt)
    start = note.find("# ")  # drop anything written before the note's first heading
    return note[start:] if start > 0 else note


def summary_cache_path(county):
    return HERE / f"cache_summary_{county.lower()}.md"


def load_cache(path, as_json=True):
    if path.exists():
        text = path.read_text()
        return json.loads(text) if as_json else text
    return None


# ---------------- page ----------------

st.set_page_config(page_title="Iron Signal Check", page_icon="🩸", layout="centered")
# ---- page theme: warm cream (light) or warm cocoa (dark), soft colour glows, rounded type ----
DARK = st.context.theme.type == "dark"
T = ({"ink": "#FBEFE6", "muted": "#D8C2B4", "surface": "#2B1E18", "line": "#4A362C",
      "glow1": "rgba(234,88,12,.22)", "glow2": "rgba(13,148,136,.18)", "glow3": "rgba(37,99,235,.16)",
      "side": "linear-gradient(180deg,#2B1E18,#22302D)", "shadow": "0 6px 20px rgba(0,0,0,.35)"}
     if DARK else
     {"ink": "#2B1D14", "muted": "#6B4F3F", "surface": "#FFFFFF", "line": "#FBD9B8",
      "glow1": "rgba(251,146,60,.30)", "glow2": "rgba(45,212,191,.24)", "glow3": "rgba(250,204,21,.26)",
      "side": "linear-gradient(180deg,#FFE7CF,#E3F6EF)", "shadow": "0 6px 20px rgba(154,52,18,.10)"})
st.html(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito+Sans:wght@400;600;700;800&family=Varela+Round&display=swap');
.stApp {{
  background:
    radial-gradient(900px 520px at 8% -5%, {T['glow1']}, transparent 60%),
    radial-gradient(800px 600px at 100% 30%, {T['glow2']}, transparent 60%),
    radial-gradient(900px 700px at 20% 105%, {T['glow3']}, transparent 60%),
    var(--st-background-color, transparent);
  background-attachment: fixed;
}}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button {{ font-family:'Nunito Sans', system-ui, sans-serif; }}
.stApp h1, .stApp h2, .stApp h3 {{ font-family:'Varela Round','Nunito Sans', system-ui, sans-serif; letter-spacing:-.01em; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: {T['side']}; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: {T['muted']} !important; }}
/* bordered containers and fold-outs become soft rounded cards */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) ,
[data-testid="stExpander"] details {{
  background: {T['surface']}; border: 1px solid {T['line']} !important; border-radius: 20px !important;
  box-shadow: {T['shadow']};
}}
[data-testid="stForm"] {{ border: none !important; padding: 0 !important; }}
/* buttons and pills: rounded, lift on hover, press on click */
.stButton button, [data-testid="stFormSubmitButton"] button, .stDownloadButton button {{
  border-radius: 999px !important; font-weight: 700; min-height: 46px;
  transition: transform .15s ease-out, box-shadow .15s ease-out;
}}
.stButton button:hover, [data-testid="stFormSubmitButton"] button:hover, .stDownloadButton button:hover {{
  transform: translateY(-2px); box-shadow: 0 6px 16px rgba(194,65,12,.25);
}}
.stButton button:active, [data-testid="stFormSubmitButton"] button:active {{ transform: translateY(1px) scale(.99); }}
[data-testid="stPills"] button {{ border-radius: 999px; min-height: 40px; }}
hr {{ border-color: {T['line']} !important; }}
/* the opening banner */
.hero {{ border-radius: 28px; padding: 30px 30px 26px; margin: 0 0 8px; color: #fff;
  background: linear-gradient(120deg, #9A3412 0%, #C2410C 45%, #DB2777 100%);
  box-shadow: 0 14px 40px rgba(190,24,93,.25); animation: rise .5s ease-out both; }}
.hero .kicker {{ text-transform: uppercase; letter-spacing: .14em; font-size: .78rem; font-weight: 700; opacity: .9; }}
.hero h1 {{ color: #fff; font-family: 'Varela Round','Nunito Sans',sans-serif; font-size: 2.5rem;
  line-height: 1.1; margin: .35rem 0 .6rem; padding: 0; }}
.hero p {{ margin: 0; font-size: 1.02rem; line-height: 1.5; max-width: 34rem; opacity: .95; }}
.hero .steps {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }}
.hero .steps span {{ background: rgba(255,255,255,.18); border-radius: 999px; padding: 6px 12px; font-size: .85rem; font-weight: 600; }}
.section-title {{ font-family: 'Varela Round','Nunito Sans',sans-serif; font-size: 1.55rem; margin: 10px 0 2px; color: {T['ink']}; }}
.section-sub {{ color: {T['muted']}; margin: 0 0 6px; font-size: .95rem; }}
@keyframes rise {{ from {{ opacity: 0; transform: translateY(12px); }} to {{ opacity: 1; transform: none; }} }}
@media (prefers-reduced-motion: reduce) {{
  .hero, .signal-card, .place {{ animation: none !important; }}
  .stButton button, .signal-card, .place {{ transition: none !important; }}
}}
</style>
""")


def section_title(title, sub=None):
    st.html(f'<div class="section-title">{html.escape(title)}</div>'
            + (f'<p class="section-sub">{html.escape(sub)}</p>' if sub else ""))

st.html('<div class="hero"><div class="kicker">For women in the Triangle</div>'
        '<h1>Iron Signal Check</h1>'
        '<p>Log a week of how you feel. See it come to life as your week in signals, '
        'then take a clear, cited note to your doctor.</p>'
        '<div class="steps"><span>1 · Log your week</span><span>2 · See your signals</span>'
        '<span>3 · Find a test nearby</span></div></div>')

st.sidebar.html(f"""
<style>
.side-brand {{border-radius:20px; padding:16px; color:#fff; margin-bottom:6px;
  background:linear-gradient(135deg,#9A3412,#C2410C 55%,#DB2777);}}
.side-brand b {{font-family:'Varela Round','Nunito Sans',sans-serif; font-size:1.15rem; display:block;}}
.side-brand span {{font-size:.8rem; opacity:.92;}}
.side-h {{text-transform:uppercase; letter-spacing:.12em; font-size:.7rem; font-weight:800; color:{T['muted']}; margin:14px 0 6px;}}
.side-card {{background:{T['surface']}; border:1px solid {T['line']}; border-radius:16px; padding:12px 14px;
  font-size:.82rem; line-height:1.5; color:{T['ink']};}}
.side-card code {{font-size:.75rem;}}
.side-chips {{display:flex; flex-wrap:wrap; gap:6px; margin-top:6px;}}
.side-chips span {{background:{T['line']}; border-radius:999px; padding:3px 9px; font-size:.74rem; font-weight:600;}}
</style>
<div class="side-brand"><b>Iron Signal Check</b><span>A week of signals, a note for your doctor.</span></div>
<div class="side-h">Demo settings</div>
""")
offline = st.sidebar.toggle(
    "Offline demo (use saved results)",
    help="Uses the last good Claude and Tavily results saved on this laptop.",
)
county = st.sidebar.selectbox("My county", COUNTIES)
st.sidebar.html(f"""
<div class="side-h">How it works</div>
<div class="side-card">
  <b>Claude</b> reads your week and writes the note to your doctor.
  <div class="side-chips"><span>Fable 5.2 · reading</span><span>Opus 5.5 · local research</span></div>
</div>
<div class="side-h">Trusted sources</div>
<div class="side-card">Health guidance comes only from
  <div class="side-chips">{''.join(f'<span>{d}</span>' for d in TRUSTED_DOMAINS)}</div>
</div>
<div class="side-h">Local testing</div>
<div class="side-card">Places come from a live <b>Tavily</b> web search. Check details with the clinic or lab before you go.</div>
""")

if "week" not in st.session_state:
    st.session_state.week = None

# ---- check-in options and how symptoms map to a 0-1 "how much" score ----
LEVELS = {
    "periodFlow": ["none", "light", "normal", "heavy", "very heavy"],
    "brainFog": ["none", "mild", "bad"],
    "hairShedding": ["none", "some", "a lot"],
    "dizzyStanding": ["no", "yes"],
    "ironFood": ["none", "some", "a full serving"],
    "supplement": ["no", "yes"],
}
def reset_results():
    for k in ("read", "summary"):
        st.session_state.pop(k, None)


# ---- "My Week in Signals": one colourful card per day, then a reveal ----
# Card colours are for fun and tell days apart; they never rank how unwell a day was.
# Red is kept for the urgent-care warning only.
STORY_CSS = """
<style>
.signals {display:grid; grid-template-columns:repeat(7, minmax(0,1fr)); gap:8px; margin:4px 0 12px;}
.signal-card {border-radius:18px; padding:12px 8px 10px; color:#1d1b26; min-height:178px;
  animation:rise .45s ease-out both; transition:transform .15s ease-out, box-shadow .15s ease-out;
  display:flex; flex-direction:column; gap:6px; box-shadow:0 1px 2px rgba(0,0,0,.08);}
.signal-card .dow {font-weight:700; font-size:.95rem; line-height:1;}
.signal-card .date {font-size:.72rem; opacity:.7;}
.battery {display:flex; align-items:center; gap:2px; margin-top:2px;}
.battery .shell {flex:1; height:16px; border:2px solid #1d1b26; border-radius:4px; padding:1px;}
.battery .fill {height:100%; border-radius:2px; background:#1d1b26;}
.battery .tip {width:3px; height:7px; background:#1d1b26; border-radius:0 2px 2px 0;}
.battery-label {font-size:.72rem; font-weight:600;}
.chips {display:flex; flex-wrap:wrap; gap:4px;}
.chip {font-size:.68rem; line-height:1.2; padding:3px 6px; border-radius:999px;
  background:rgba(255,255,255,.75); color:#1d1b26;}
.calm {font-size:.7rem; opacity:.65; font-style:italic;}
.reveal {border-radius:22px; padding:26px 26px 22px; color:#fff; margin:8px 0 4px;
  background:linear-gradient(135deg,#0F766E 0%,#0E7490 50%,#1E3A8A 100%);
  box-shadow:0 16px 44px rgba(14,116,144,.28); animation:rise .5s ease-out both;}
.reveal .kicker {text-transform:uppercase; letter-spacing:.12em; font-size:.75rem; opacity:.85;}
.reveal h3 {color:#fff; margin:.35rem 0 .8rem; font-size:1.45rem; line-height:1.3;}
.reveal ul {margin:0 0 1rem 1.1rem; padding:0;}
.reveal li {margin:.25rem 0;}
.reveal .ask {background:rgba(255,255,255,.16); border-radius:14px; padding:12px 14px;}
.signal-card:hover {transform:translateY(-2px); box-shadow:0 8px 18px rgba(0,0,0,.12);}
.signal-card:nth-child(2){animation-delay:.06s} .signal-card:nth-child(3){animation-delay:.12s}
.signal-card:nth-child(4){animation-delay:.18s} .signal-card:nth-child(5){animation-delay:.24s}
.signal-card:nth-child(6){animation-delay:.30s} .signal-card:nth-child(7){animation-delay:.36s}
@keyframes rise {from {opacity:0; transform:translateY(12px);} to {opacity:1; transform:none;}}
@media (prefers-reduced-motion: reduce) {.signal-card, .reveal {animation:none; transition:none;}}
@media (max-width: 640px) {.signals {grid-template-columns:repeat(4, minmax(0,1fr));}}
</style>
"""


def day_chips(d, limit=3):
    """A couple of short labels for what was logged that day; nothing for 'none'."""
    chips = []
    flow = d.get("periodFlow")
    if flow in ("heavy", "very heavy"):
        chips.append("💧 Heavy flow")
    elif flow in ("light", "normal"):
        chips.append("💧 Period")
    if d.get("brainFog") not in (None, "none"):
        chips.append("🧠 Brain fog")
    if d.get("dizzyStanding") == "yes":
        chips.append("💫 Dizzy")
    if d.get("hairShedding") not in (None, "none"):
        chips.append("🪮 Shedding")
    if isinstance(d.get("sleepHours"), (int, float)) and d["sleepHours"] < 6:
        chips.append("😴 Short sleep")
    if d.get("ironFood") not in (None, "none"):
        chips.append("🥬 Iron food")
    if d.get("supplement") == "yes":
        chips.append("💊 Iron pill")
    return chips[:limit] + ([f"+{len(chips) - limit} more"] if len(chips) > limit else [])


# ---- "My Week in Signals", Oura-inspired: a calm dark panel, glowing rings, a smooth curve, tag lanes ----
RING_COLORS = ["#FDBA74", "#FCD34D", "#BEF264", "#5EEAD4", "#7DD3FC", "#F9A8D4", "#FDE68A"]
SIGNALS_CSS = """
<style>
.sig-panel {border-radius:28px; padding:22px 22px 18px; color:#EAF2FF; margin:4px 0 12px;
  background:radial-gradient(520px 260px at 85% -10%, rgba(94,234,212,.20), transparent 60%),
             radial-gradient(520px 300px at 0% 110%, rgba(253,186,116,.18), transparent 60%),
             linear-gradient(160deg,#0F1B2D 0%,#12283A 100%);
  box-shadow:0 18px 44px rgba(15,27,45,.28); animation:rise .5s ease-out both;}
.sig-panel h4 {margin:0; font-family:'Varela Round','Nunito Sans',sans-serif; font-weight:400;
  font-size:.8rem; letter-spacing:.14em; text-transform:uppercase; color:#9FB3C8;}
.sig-rings {display:grid; grid-template-columns:110px repeat(7,minmax(0,1fr)); gap:6px; margin:12px 0 18px; align-items:center;}
.sig-rings .lane {color:#C8D6E5; font-weight:600; font-size:.78rem;}
.sig-day {display:flex; flex-direction:column; align-items:center; gap:4px; text-align:center;
  animation:rise .45s ease-out both;}
.sig-day:nth-child(3){animation-delay:.06s} .sig-day:nth-child(4){animation-delay:.12s}
.sig-day:nth-child(5){animation-delay:.18s} .sig-day:nth-child(6){animation-delay:.24s}
.sig-day:nth-child(7){animation-delay:.30s} .sig-day:nth-child(8){animation-delay:.36s}
.sig-day img {width:100%; max-width:78px; height:auto;}
.sig-day .num {font:700 20px 'Nunito Sans',sans-serif; fill:#EAF2FF;}
.sig-day .unit {font:600 9px 'Nunito Sans',sans-serif; fill:#9FB3C8; letter-spacing:.08em;}
.sig-day .dow {font-weight:700; font-size:.85rem;}
.sig-day .date {font-size:.7rem; color:#9FB3C8;}
.sig-curve {display:grid; align-items:end; font-size:.78rem;}
.sig-curve .lane {color:#C8D6E5; font-weight:600; padding-bottom:8px;}
.sig-curve img {width:100%; height:auto; display:block;}
.sig-lanes {display:grid; grid-template-columns:110px repeat(7,minmax(0,1fr)); row-gap:8px; align-items:center;
  margin-top:6px; font-size:.78rem;}
.sig-lanes .lane {color:#C8D6E5; font-weight:600;}
.sig-lanes .cell {display:flex; justify-content:center;}
.sig-lanes .tag {padding:2px 8px; border-radius:999px; font-size:.7rem; font-weight:700; color:#0F1B2D; white-space:nowrap;}
.sig-lanes .none {width:6px; height:6px; border-radius:50%; background:rgba(255,255,255,.14);}
.sig-legend {font-size:.72rem; color:#9FB3C8; margin-top:10px;}
.week-strip {display:flex; gap:10px; align-items:center; margin:2px 0 6px;}
.week-strip .dot {width:30px; height:30px; border-radius:50%; display:flex; align-items:center; justify-content:center;
  font-size:.7rem; font-weight:700; border:2px solid rgba(194,65,12,.35); color:inherit;}
.week-strip .dot.on {background:#C2410C; border-color:#C2410C; color:#fff;}
@keyframes rise {from {opacity:0; transform:translateY(12px);} to {opacity:1; transform:none;}}
@media (prefers-reduced-motion: reduce) {.sig-panel, .sig-day {animation:none;}}
@media (max-width: 640px) {.sig-lanes {grid-template-columns:84px repeat(7,minmax(0,1fr));} .sig-curve {grid-template-columns:84px 1fr !important;} .sig-rings {grid-template-columns:84px repeat(7,minmax(0,1fr));} .sig-lanes .tag {padding:2px 4px;}}
</style>
"""
LANES = [  # (label, test for that day, short tag text, tag colour)
    ("Heavy flow", lambda d: d.get("periodFlow") in ("heavy", "very heavy"), "heavy", "#FDBA74"),
    ("Brain fog", lambda d: d.get("brainFog") not in (None, "none"), None, "#7DD3FC"),
    ("Dizzy standing", lambda d: d.get("dizzyStanding") == "yes", "yes", "#5EEAD4"),
    ("Hair shedding", lambda d: d.get("hairShedding") not in (None, "none"), None, "#F9A8D4"),
    ("Iron food or pill", lambda d: d.get("ironFood") not in (None, "none") or d.get("supplement") == "yes", "yes", "#BEF264"),
]
LANE_VALUE = {"Brain fog": "brainFog", "Hair shedding": "hairShedding"}


def svg_img(svg, label, css_class=""):
    data = base64.b64encode(svg.encode()).decode()
    return f'<img class="{css_class}" alt="{html.escape(label)}" src="data:image/svg+xml;base64,{data}">'


def energy_ring(d, color, i):
    e = d.get("energy") if isinstance(d.get("energy"), (int, float)) else 0
    c = 2 * 3.14159 * 30
    when = date.fromisoformat(d["date"])
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="-4 -4 82 82" width="82" height="82">'
           f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
           f'<stop offset="0" stop-color="{color}"/><stop offset="1" stop-color="#FFFFFF" stop-opacity=".85"/></linearGradient>'
           '<filter id="glow" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="2.5" result="b"/>'
           '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>'
           '<circle cx="37" cy="37" r="30" fill="none" stroke="#FFFFFF" stroke-opacity=".12" stroke-width="7"/>'
           f'<circle cx="37" cy="37" r="30" fill="none" stroke="url(#g)" stroke-width="7" stroke-linecap="round" '
           f'stroke-dasharray="{c * e / 10:.1f} {c:.1f}" transform="rotate(-90 37 37)" filter="url(#glow)"/>'
           f'<text x="37" y="44" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="22" font-weight="700" fill="#EAF2FF">{e}</text>'
           '</svg>')
    return (f'<div class="sig-day">{svg_img(svg, f"Energy {e} out of 10")}'
            f'<div class="dow">{when:%a}</div><div class="date">{when:%b} {when.day}</div></div>')


def energy_curve(days):
    """A smooth line through each day's energy, with a soft glow underneath."""
    n = len(days)
    w, h = 100 * n, 150  # one 100-wide column per day, so points sit over the tag lanes below
    xs = [100 * i + 50 for i in range(n)]
    ys = [h - 18 - (h - 40) * ((d.get("energy") or 0) / 10) for d in days]
    pts = list(zip(xs, ys))
    path = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for i in range(n - 1):  # Catmull-Rom to Bezier for a smooth line
        p0, p1, p2 = pts[max(i - 1, 0)], pts[i], pts[i + 1]
        p3 = pts[min(i + 2, n - 1)]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        path += f" C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
    area = path + f" L{xs[-1]:.1f},{h} L{xs[0]:.1f},{h} Z"
    dots = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#0F1B2D" stroke="{RING_COLORS[i % 7]}" stroke-width="2.5"/>'
                   for i, (x, y) in enumerate(pts))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
            '<defs><linearGradient id="area" x1="0" y1="0" x2="0" y2="1">'
            '<stop offset="0" stop-color="#5EEAD4" stop-opacity=".35"/><stop offset="1" stop-color="#5EEAD4" stop-opacity="0"/></linearGradient>'
            '<linearGradient id="line" x1="0" y1="0" x2="1" y2="0">'
            '<stop offset="0" stop-color="#FCD34D"/><stop offset=".5" stop-color="#5EEAD4"/><stop offset="1" stop-color="#7DD3FC"/></linearGradient></defs>'
            f'<path d="{area}" fill="url(#area)"/>'
            f'<path d="{path}" fill="none" stroke="url(#line)" stroke-width="3" stroke-linecap="round"/>'
            f"{dots}</svg>")
    return (f'<div class="sig-curve" style="grid-template-columns:110px 1fr"><span class="lane">Energy</span>'
            f'{svg_img(svg, "Energy through the week")}</div>')


def tag_lanes(days):
    cells = ""
    for label, test, text, color in LANES:
        cells += f'<div class="lane">{label}</div>'
        for d in days:
            if test(d):
                word = text or d.get(LANE_VALUE.get(label, ""), "yes")
                cells += f'<div class="cell"><span class="tag" style="background:{color}">{html.escape(str(word))}</span></div>'
            else:
                cells += '<div class="cell"><span class="none" aria-label="not logged"></span></div>'
    return f'<div class="sig-lanes">{cells}</div>'


def draw_week(days):
    st.html(SIGNALS_CSS + '<div class="sig-panel"><h4>Energy each day</h4>'
            + '<div class="sig-rings"><span class="lane">Energy<br>out of 10</span>' + "".join(energy_ring(d, RING_COLORS[i % 7], i) for i, d in enumerate(days)) + "</div>"
            + "<h4>How the week flowed</h4>" + energy_curve(days) + tag_lanes(days)
            + '<div class="sig-legend">The line is your energy. Each tag sits under the day you logged it.</div></div>')

    labels = [f"{date.fromisoformat(d['date']):%a %-d}" for d in days]
    pick = st.pills("Open a day to see its check-in", labels, key="open_day")
    if pick:
        d = days[labels.index(pick)]
        with st.container(border=True):
            st.markdown(f"**{date.fromisoformat(d['date']):%A, %B %-d}**")
            a, b = st.columns(2)
            a.markdown(f"⚡ Energy: **{d.get('energy', '–')}/10**  \n"
                       f"😴 Sleep: **{d.get('sleepHours', '–')} hours**  \n"
                       f"💧 Period flow: **{d.get('periodFlow', '–')}**  \n"
                       f"🧠 Brain fog: **{d.get('brainFog', '–')}**")
            b.markdown(f"🪮 Hair shedding: **{d.get('hairShedding', '–')}**  \n"
                       f"💫 Dizzy standing: **{d.get('dizzyStanding', '–')}**  \n"
                       f"🥬 Iron-rich food: **{d.get('ironFood', '–')}**  \n"
                       f"💊 Iron supplement: **{d.get('supplement', '–')}**")


def week_strip(days):
    """Seven small circles: filled for each day logged so far."""
    dots = "".join('<span class="dot on">✓</span>' for _ in days[-7:])
    dots += "".join(f'<span class="dot">{i}</span>' for i in range(len(days[-7:]) + 1, 8))
    st.html(SIGNALS_CSS + f'<div class="week-strip">{dots}</div>')


# ---- local testing options as colourful cards; colour shows the kind of place, never a ranking ----
PLACE_STYLES = {
    "health department": ("🏛️", "Health department", "#d4f4ef", "#a6e6dc"),
    "community clinic": ("🩺", "Community clinic", "#ffe1ea", "#ffbfd1"),
    "lab, no doctor needed": ("🧪", "Lab · no doctor needed", "#fff1c9", "#ffde85"),
}
PLACE_OTHER = ("📍", "Other option", "#dcebff", "#b9d6ff")
PLACES_CSS = """
<style>
.places {display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:12px; margin:6px 0 10px;}
.place {border-radius:20px; padding:16px 16px 14px; color:#1d1b26; display:flex; flex-direction:column;
  gap:8px; box-shadow:0 1px 2px rgba(0,0,0,.08); transition:transform .15s ease-out, box-shadow .15s ease-out;}
.place:hover {transform:translateY(-2px); box-shadow:0 10px 22px rgba(0,0,0,.12);}
@media (prefers-reduced-motion: reduce) {.place {transition:none;}}
.place .badge {align-self:flex-start; font-size:.72rem; font-weight:600; padding:3px 9px;
  border-radius:999px; background:rgba(255,255,255,.8);}
.place .name {font-weight:700; font-size:1.02rem; line-height:1.3;}
.place .row {font-size:.86rem; line-height:1.4; display:flex; gap:6px;}
.place .row b {white-space:nowrap;}
.place .go {margin-top:auto; align-self:flex-start; font-size:.82rem; font-weight:600; color:#1d1b26;
  text-decoration:none; background:rgba(255,255,255,.85); padding:6px 12px; border-radius:999px;}
.place .go:hover {background:#fff;}
@media (max-width: 640px) {.places {grid-template-columns:1fr;}}
</style>
"""


def place_card(p):
    icon, label, top, bottom = PLACE_STYLES.get(p.get("type", ""), PLACE_OTHER)
    url = p.get("url", "")
    link = (f'<a class="go" href="{html.escape(url)}" target="_blank" rel="noopener">See the source ↗</a>'
            if url.startswith(("https://", "http://")) else "")
    return (f'<div class="place" style="background:linear-gradient(160deg,{top},{bottom})">'
            f'<span class="badge">{icon} {label}</span>'
            f'<div class="name">{html.escape(p["name"])}</div>'
            f'<div class="row"><b>💲 Cost</b><span>{html.escape(p.get("cost") or "Check the link")}</span></div>'
            f'<div class="row"><b>👣 How</b><span>{html.escape(p.get("how") or "Check the link")}</span></div>'
            f"{link}</div>")


def places_grid(places):
    st.html(PLACES_CSS + '<div class="places">' + "".join(place_card(p) for p in places) + "</div>")


# ---- "What to ask at your appointment": numbered question tiles with source chips ----
ASK_CSS = """
<style>
.ask-card {border-radius:26px; padding:22px; margin:8px 0 6px; color:#2B1D14;
  background:linear-gradient(150deg,#FFF3C4 0%,#FFE0D1 55%,#D3F3EC 100%);
  box-shadow:0 12px 32px rgba(154,52,18,.14); animation:rise .5s ease-out both;}
.ask-card .kicker {text-transform:uppercase; letter-spacing:.14em; font-size:.74rem; font-weight:700; color:#9A3412;}
.ask-card h3 {margin:.3rem 0 .2rem; font-family:'Varela Round','Nunito Sans',sans-serif; font-size:1.4rem; color:#2B1D14;}
.ask-card .intro {margin:0 0 14px; font-size:.9rem; color:#6B4F3F;}
.ask-list {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px;}
.ask-q {background:rgba(255,255,255,.78); border-radius:18px; padding:14px 14px 12px; display:flex; gap:12px;
  transition:transform .15s ease-out, box-shadow .15s ease-out;}
.ask-q:hover {transform:translateY(-2px); box-shadow:0 8px 18px rgba(154,52,18,.12);}
.ask-q .n {flex:none; width:30px; height:30px; border-radius:50%; background:#C2410C; color:#fff;
  font-weight:800; display:flex; align-items:center; justify-content:center; font-size:.9rem;}
.ask-q b {display:block; font-size:.95rem; line-height:1.35; margin-bottom:4px;}
.ask-q p {margin:0 0 8px; font-size:.84rem; line-height:1.45; color:#4A3428;}
.cite {display:inline-block; margin-right:4px; padding:2px 8px; border-radius:999px; font-size:.72rem; font-weight:700;
  background:#0F766E; color:#fff; text-decoration:none;}
.cite:hover {background:#115E59;}
.ask-sources {margin-top:14px; display:flex; flex-wrap:wrap; gap:8px; font-size:.8rem;}
.ask-sources a {background:rgba(255,255,255,.85); color:#2B1D14; text-decoration:none; border-radius:999px;
  padding:6px 12px; font-weight:600;}
.ask-sources a:hover {background:#fff;}
@media (max-width: 640px) {.ask-list {grid-template-columns:1fr;}}
@media (prefers-reduced-motion: reduce) {.ask-card {animation:none;} .ask-q {transition:none;}}
</style>
"""


def ask_card_html(card, sources):
    links = {c["n"]: c["url"] for c in card.get("sources", [])}
    qs = ""
    for i, q in enumerate(card["questions"], 1):
        cites = "".join(f'<a class="cite" href="{html.escape(links[n])}" target="_blank" rel="noopener" '
                        f'aria-label="Source {n}">Source {n}</a>' for n in q["cite"] if n in links)
        qs += (f'<div class="ask-q"><span class="n">{i}</span><div><b>{html.escape(q["ask"])}</b>'
               f'<p>{html.escape(q["why"])}</p>{cites}</div></div>')
    src = "".join(f'<a href="{html.escape(s["url"])}" target="_blank" rel="noopener">{i}. {html.escape(s["title"])} ↗</a>'
                  for i, s in enumerate(sources, 1))
    st.html(ASK_CSS + '<div class="ask-card"><div class="kicker">Bring this with you</div>'
            f'<h3>{html.escape(card["title"])}</h3><p class="intro">{html.escape(card["intro"])}</p>'
            f'<div class="ask-list">{qs}</div>'
            + (f'<div class="ask-sources">{src}</div>' if src else "") + "</div>")


def reveal_card(read):
    why = "".join(f"<li>{html.escape(p)}</li>" for p in read.get("why", [])[:3])
    st.html(STORY_CSS + '<div class="reveal"><div class="kicker">My week in signals · the takeaway</div>'
            "<h3>What I'd tell my doctor</h3>"
            f'<p style="font-size:1.05rem;margin:0 0 .8rem">{html.escape(read["headline"])}</p>'
            f"<ul>{why}</ul>"
            f'<div class="ask"><b>What I\'ll ask for:</b> {html.escape(read["ask_for"])}</div></div>')


# ---- input: log your own days, use the demo week, or paste JSON ----
has_week = bool(st.session_state.week)
with st.expander("Add or change your days" if has_week else "Start here: log your days",
                 expanded=not has_week):
    tab_log, tab_demo, tab_paste = st.tabs(["📝 Log a day", "✨ Demo week", "📋 Paste JSON"])

    with tab_log:
        mine = st.session_state.week if st.session_state.week and not st.session_state.week.get("demo") else None
        next_day = date.today()
        if mine:  # suggest the next day not yet logged: after the last one, else before the first
            next_day = date.fromisoformat(mine["checkIns"][-1]["date"]) + timedelta(days=1)
            if next_day > date.today():
                next_day = date.fromisoformat(mine["checkIns"][0]["date"]) - timedelta(days=1)
        if mine:
            week_strip(mine["checkIns"])
        with st.form("checkin", clear_on_submit=False):
            a, b = st.columns([3, 2])
            day = a.date_input("Day", value=next_day, max_value=date.today(),
                                help="Logging the same day again replaces it.")
            st.markdown("**How I feel**")
            energy = st.slider("Energy", 1, 10, 6, help="1 = wiped out, 10 = great")
            fog = st.pills("Brain fog", LEVELS["brainFog"], default="none")
            hair = st.pills("Hair shedding", LEVELS["hairShedding"], default="none")
            dizzy = st.toggle("Dizzy when standing up")
            st.markdown("**My cycle**")
            flow = st.pills("Period flow", LEVELS["periodFlow"], default="none")
            st.markdown("**Fuel & rest**")
            a, b = st.columns(2)
            sleep = a.number_input("Hours of sleep", 0.0, 14.0, 7.0, step=0.5)
            iron_food = b.pills("Iron-rich food", LEVELS["ironFood"], default="none")
            supp = st.toggle("Took an iron supplement")
            red = st.checkbox("Chest pain, fainting, or soaking through a pad in an hour")
            if st.form_submit_button("Add this day", type="primary", width="stretch"):
                entry = {"date": day.isoformat(), "energy": energy, "brainFog": fog or "none",
                         "hairShedding": hair or "none", "dizzyStanding": "yes" if dizzy else "no",
                         "periodFlow": flow or "none", "ironFood": iron_food or "none",
                         "supplement": "yes" if supp else "no", "sleepHours": sleep,
                         "redFlagSymptoms": "yes" if red else "no"}
                days_so_far = [d for d in (mine["checkIns"] if mine else []) if d["date"] != entry["date"]]
                days_so_far = sorted(days_so_far + [entry], key=lambda d: d["date"])[-7:]
                st.session_state.week = {"tool": "iron-signal-check", "demo": False, "checkIns": days_so_far}
                reset_results()
                st.rerun()
        if mine:
            n = len(mine["checkIns"])
            st.caption(f"{n} of 7 days logged." + ("" if n >= 3 else " Log at least 3 days for a useful read."))
            if st.button("Start over"):
                st.session_state.week = None
                reset_results()
                st.rerun()

    with tab_demo:
        st.write("A fictional week: energy slides from 7 to 3 as period flow gets heavier.")
        if st.button("Load demo week", type="primary", width="stretch"):
            st.session_state.week = demo_week()
            reset_results()
            st.rerun()

    with tab_paste:
        pasted = st.text_area("Week JSON", height=160, label_visibility="collapsed",
                              placeholder="Paste the JSON from the check-in page")
        if st.button("Use pasted week"):
            try:
                st.session_state.week = parse_week(pasted)
                reset_results()
                st.rerun()
            except Exception as e:
                st.error(f"Couldn't read that JSON: {e}")

week = st.session_state.week
if not week:
    st.info("Log a day, or try the demo week, to begin.")
    st.stop()

days = week["checkIns"]
label = "Demo week" if week.get("demo") else "Your week"
section_title(f"My Week in Signals · {label.lower()}")
st.caption(f"{days[0]['date']} to {days[-1]['date']}")

if any(d.get("redFlagSymptoms") == "yes" for d in days):
    st.error("**Get care now.** A check-in this week reports chest pain, fainting or "
             "bleeding through a pad in an hour. Seek urgent care instead of waiting for a pattern.")
    st.stop()

draw_week(days)

if not st.session_state.get("read") and st.button(
        "✨ Reveal what I'd tell my doctor", type="primary", width="stretch"):
    with st.spinner("Claude is reading the week…"):
        try:
            if offline:
                raise RuntimeError("offline")
            read = pattern_read(week)
            PATTERN_CACHE.write_text(json.dumps(read, indent=2))
        except Exception as e:
            read = load_cache(PATTERN_CACHE)
            if read is None:
                st.error(f"Claude call failed and nothing is saved yet: {e}")
                st.stop()
            if str(e) != "offline":
                st.session_state.read_note = "Claude was unreachable, so this is the last saved read."
        sources = load_cache(SOURCES_FILE) or []
        if not sources:
            st.warning("sources.json is missing or empty, so no sources will be cited.")
    st.session_state.read, st.session_state.sources = read, sources
    st.session_state.pop("summary", None)
    st.rerun()  # redraw so the reveal card replaces the button

read = st.session_state.get("read")
if read:
    if st.session_state.pop("read_note", None):
        st.warning("Claude was unreachable, so this is the last saved read.")
    reveal_card(read)

    sources = st.session_state.get("sources", [])
    card = load_cache(ASK_CARD_FILE)
    if card:
        ask_card_html(card, sources)
    st.caption(read["disclaimer"])

    section_title(f"Where I can get tested · {county} County",
                  "Health departments, community clinics and labs found live with Tavily.")
    if st.button(f"🔎 Find testing options near me ({county} County)", width="stretch"):
        with st.spinner("Tavily is searching local sources, Claude is building the list…"):
            path = local_cache_path(county)
            try:
                if offline:
                    raise RuntimeError("offline")
                places = find_local_testing(county)
                path.write_text(json.dumps(places, indent=2))
            except Exception as e:
                places = load_cache(path)
                if places is None:
                    st.error(f"Local search failed and nothing is saved yet: {e}")
                    places = []
                elif str(e) != "offline":
                    st.warning("Search was unreachable, so these are the last saved results.")
        st.session_state.places = {"county": county, "list": places}
        st.session_state.pop("summary", None)

    local = st.session_state.get("places")
    if local and local["county"] == county:
        if not local["list"]:
            st.info("No local options found in the search results. Try another county.")
        places_grid([p for p in local["list"] if p.get("name") and p.get("url")])
        st.caption("Found live from local sources. Check details with the clinic or lab before you go.")

    if st.button("Make my doctor summary", type="primary", width="stretch"):
        with st.spinner("Writing your one-page summary…"):
            try:
                if offline:
                    raise RuntimeError("offline")
                local = st.session_state.get("places") or {}
                summary = doctor_summary(week, read, sources, local.get("list"))
                summary_cache_path(county).write_text(summary)
            except Exception as e:
                summary = load_cache(summary_cache_path(county), as_json=False)
                if summary is None:
                    st.error(f"Summary failed and nothing is saved yet: {e}")
                    st.stop()
        st.session_state.summary = summary

    if st.session_state.get("summary"):
        section_title("My note for the doctor", f"One page to print or hand over · {county} County")
        st.html("<style>.st-key-doctor_note h1{font-size:1.5rem !important; margin:.2rem 0 .4rem}"
                ".st-key-doctor_note h2{font-size:1.1rem !important; margin:1rem 0 .3rem; color:#C2410C}"
                ".st-key-doctor_note p, .st-key-doctor_note li{font-size:.95rem; line-height:1.55}</style>")
        with st.container(border=True, key="doctor_note"):
            st.markdown(st.session_state.summary)
        st.download_button("Download my note", st.session_state.summary,
                           file_name="doctor-summary.md", mime="text/markdown", width="stretch")

st.markdown("---")
st.caption(DISCLAIMER)
