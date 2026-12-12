"""Iron Signal Check: Streamlit backend that reads a week of check-ins with
Claude, cites hand-checked sources from sources.json, and finds local
testing options live with Tavily.

Run:  streamlit run app.py
Keys: .streamlit/secrets.toml or environment variables
      ANTHROPIC_API_KEY, TAVILY_API_KEY
"""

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
        "Reply with JSON only, no other text, in exactly this shape:\n"
        '{"headline": "one sentence on the pattern",\n'
        ' "why": ["3 short bullets, each citing days or counts from her log"],\n'
        ' "ask_for": "what to ask her doctor, e.g. a ferritin test, not just a basic blood count",\n'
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
        f"End with this line exactly: \"{DISCLAIMER}\"\n\n"
        f"Her check-ins:\n{json.dumps(week['checkIns'], indent=2)}\n\n"
        f"Pattern read:\n{json.dumps(read, indent=2)}\n\n"
        f"Sources (use only these):\n{refs}"
    )
    if places:
        prompt += ("\n\nAdd a short last section, 'Where I can get tested locally', listing these "
                   "options by name with their links, adding nothing new:\n"
                   + json.dumps(places, indent=2))
    return ask_claude(SYSTEM, prompt)


def summary_cache_path(county):
    return HERE / f"cache_summary_{county.lower()}.md"


def load_cache(path, as_json=True):
    if path.exists():
        text = path.read_text()
        return json.loads(text) if as_json else text
    return None


# ---------------- page ----------------

st.set_page_config(page_title="Iron Signal Check", page_icon="🩸", layout="centered")
st.title("Iron Signal Check")
st.caption("For women in the Triangle: a week of check-ins, read by Claude, with trusted "
           "guidance and local places to get tested, found live by Tavily.")

offline = st.sidebar.toggle(
    "Offline demo (use saved results)",
    help="Uses the last good Claude and Tavily results saved on this laptop.",
)
county = st.sidebar.selectbox("Your county", COUNTIES)
st.sidebar.write(f"Model: `{MODEL}` · local research: `{RESEARCH_MODEL}`")
st.sidebar.write("Health guidance limited to: " + ", ".join(TRUSTED_DOMAINS))
st.sidebar.caption("Local testing options come from an open web search, "
                   "so check details with the clinic or lab.")

if "week" not in st.session_state:
    st.session_state.week = None

col1, col2 = st.columns(2)
if col1.button("Use demo week", width="stretch"):
    st.session_state.week = demo_week()
    st.session_state.pop("read", None)
    st.session_state.pop("summary", None)

with st.expander("Or paste the JSON from the check-in page"):
    pasted = st.text_area("Week JSON", height=160, label_visibility="collapsed")
    if st.button("Use pasted week"):
        try:
            st.session_state.week = parse_week(pasted)
            st.session_state.pop("read", None)
            st.session_state.pop("summary", None)
        except Exception as e:
            st.error(f"Couldn't read that JSON: {e}")

week = st.session_state.week
if not week:
    st.info("Load the demo week or paste a week to begin.")
    st.stop()

days = week["checkIns"]
st.write(f"**{len(days)} days loaded** ({days[0]['date']} to {days[-1]['date']})")
st.dataframe(days, width="stretch", hide_index=True)

if any(d.get("redFlagSymptoms") == "yes" for d in days):
    st.error("**Get care now.** A check-in this week reports chest pain, fainting or "
             "bleeding through a pad in an hour. Seek urgent care instead of waiting for a pattern.")
    st.stop()

if col2.button("Get my pattern read", type="primary", width="stretch"):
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
                st.warning("Claude was unreachable, so this is the last saved read.")
        sources = load_cache(SOURCES_FILE) or []
        if not sources:
            st.warning("sources.json is missing or empty, so no sources will be cited.")
    st.session_state.read, st.session_state.sources = read, sources
    st.session_state.pop("summary", None)

read = st.session_state.get("read")
if read:
    st.divider()
    st.subheader(read["headline"])
    for point in read.get("why", [])[:3]:
        st.markdown(f"- {point}")
    st.success(f"**Ask your doctor:** {read['ask_for']}")

    sources = st.session_state.get("sources", [])
    if sources:
        st.markdown("**Trusted sources**")
        for s in sources:
            st.markdown(f"- [{s['title']}]({s['url']})")

    card = load_cache(ASK_CARD_FILE)
    if card:
        links = {c["n"]: c["url"] for c in card.get("sources", [])}
        with st.container(border=True):
            st.markdown(f"**{card['title']}**")
            st.caption(card["intro"])
            for i, q in enumerate(card["questions"], 1):
                cites = " ".join(f"[[{n}]]({links[n]})" for n in q["cite"] if n in links)
                st.markdown(f"{i}. **{q['ask']}**  \n{q['why']} {cites}")
    st.caption(read["disclaimer"])

    st.divider()
    st.subheader(f"Where to get tested in {county} County")
    if st.button(f"Find testing options near me ({county} County)", width="stretch"):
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
        for p in [p for p in local["list"] if p.get("name") and p.get("url")]:
            with st.container(border=True):
                st.markdown(f"**[{p['name']}]({p['url']})** · {p.get('type', '')}")
                st.markdown(f"Cost: {p.get('cost', 'Check the link')}  \n"
                            f"How: {p.get('how', 'Check the link')}")
        st.caption("Found live from local sources. Check details with the clinic or lab before you go.")

    if st.button("Make my doctor summary", width="stretch"):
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
        st.divider()
        st.markdown(st.session_state.summary)
        st.download_button("Download summary", st.session_state.summary,
                           file_name="doctor-summary.md", mime="text/markdown")

st.markdown("---")
st.caption(DISCLAIMER)
