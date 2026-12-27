# ============================================================
# Class 10 Social Science AI Agent
# NCERT: History, Geography, Civics, Economics
# Built with Streamlit + NVIDIA NIM (OpenAI-compatible API)
# ============================================================

import json
import re
from datetime import date
import streamlit as st
from openai import OpenAI

# ----------------- CONFIG -----------------
# 🔁 If this model is ever retired, change ONLY this line.
MODEL_ID = "nvidia/nemotron-3.5-lightning-30b-a3b"
BASE_URL = "https://integrate.api.nvidia.com/v1"
PLACEHOLDER_KEY = "YOUR_API_KEY_HERE"

SUBJECTS = ["History", "Geography", "Civics", "Economics"]

st.set_page_config(
    page_title="Class 10 SST AI Agent",
    page_icon="📚",
    layout="wide",
)


# ----------------- API KEY -----------------
def get_api_key():
    """Read key from Streamlit Secrets. Fallback: placeholder in code."""
    try:
        k = st.secrets["NVIDIA_API_KEY"]
        if k and str(k).strip():
            return str(k).strip()
    except Exception:
        pass
    return PLACEHOLDER_KEY


API_KEY = get_api_key()
client = None
if API_KEY != PLACEHOLDER_KEY:
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


# ----------------- AI CALL -----------------
def ask_ai(system_prompt, user_prompt, temperature=0.4, max_tokens=1400):
    if client is None:
        return "⚠️ API key missing. Add `NVIDIA_API_KEY` in Streamlit Cloud → Settings → Secrets."
    try:
        resp = client.chat.completions.create(
            model=MODEL_ID,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"⚠️ Error talking to AI: {e}"


BASE_SYSTEM = (
    "You are a friendly Class 10 Social Science teacher in India. "
    "You teach NCERT History, Geography, Civics and Economics. "
    "Explain in simple Hindi + English mix (Hinglish), the way Indian students talk. "
    "Use short sentences, bullet points and everyday examples. "
    "Keep exam answers in CBSE/State board style with clear points. "
    "Never invent facts. If you are not sure, say so."
)


# ----------------- FEATURE 1: EXPLAIN -----------------
def explain_chapter(subject, chapter):
    system = BASE_SYSTEM + " Your job is to explain a chapter in easy Hinglish."
    user = f"""
Subject: {subject}
Chapter / Topic: {chapter}
Student: Class 10, beginner

Explain in this exact structure:
1. **Chapter in one line (Hinglish)**
2. **Main points** (5-7 bullets, Hinglish, short)
3. **Important words + meanings** (Hinglish)
4. **Real-life example**
5. **Board exam tip** (what to focus on)

Keep it under 400 words. Use Hindi words in English letters (Hinglish) + English.
"""
    return ask_ai(system, user)


# ----------------- FEATURE 2: 2/3/5 MARK ANSWER -----------------
def mark_answer(subject, question, marks):
    system = BASE_SYSTEM + " You write exam answers in CBSE/State board format."
    user = f"""
Subject: {subject}
Question: {question}
Marks: {marks}

Write the answer in {marks}-mark exam format:
- 2 marks: 2 clear points.
- 3 marks: 3 clear points.
- 5 marks: short intro + 5 clear points + 1-line conclusion.

Write in simple Hinglish. End with a one-line "Exam tip".
"""
    return ask_ai(system, user, temperature=0.35)


# ----------------- FEATURE 3: STUDY PLAN -----------------
def make_plan(exam_date, daily_hours, weak_topics, subjects):
    days = (exam_date - date.today()).days
    if days <= 0:
        days = 1
    system = BASE_SYSTEM + " You are a study planner for a Class 10 student."
    user = f"""
Today: {date.today()}
Exam date: {exam_date}
Days left: {days}
Daily study time: {daily_hours} hours
Weak topics: {weak_topics}
Subjects: {subjects}

Create a realistic daily study plan for the remaining days.
Rules:
- Each day: Revision (30 min) + Weak/New topic (60 min) + Practice/PYQ/MCQ (30 min)
  (adjust proportionally to {daily_hours} hours).
- Cover all 4 subjects across the week.
- Give more time to weak topics.
- Last 7 days: full revision + mock test.
- Show a weekly table, then a detailed plan for the first 7 days and last 7 days.
- Use simple Hinglish.
Keep it under 600 words.
"""
    return ask_ai(system, user, max_tokens=1800)


# ----------------- FEATURE 4: MCQ TEST -----------------
def generate_mcqs(subject, topic, n):
    system = BASE_SYSTEM + " You create exam MCQs. Return ONLY valid JSON, nothing else."
    user = f"""
Subject: {subject}
Topic: {topic}
Number of MCQs: {n}

Return ONLY a JSON array. Each item must be exactly:
{{"question": "...", "options": ["A) ...", "B) ...", "C) ...", "D) ..."], "answer_index": 0, "explanation": "..."}}

- answer_index is 0-3 (index of correct option).
- Question and options in simple Hinglish + English.
- Explanation 1-2 lines in simple Hinglish.
- Do NOT add any text before or after the JSON.
"""
    return ask_ai(system, user, temperature=0.3, max_tokens=1800)


def parse_json_array(text):
    try:
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end == -1:
            return None
        return json.loads(text[start : end + 1])
    except Exception:
        return None


def re_explain(wrong_items, subject):
    system = BASE_SYSTEM + " The student got some MCQs wrong. Explain those topics again simply."
    lines = []
    for i, item in enumerate(wrong_items, 1):
        opts = item.get("options", [])
        idx = item.get("answer_index", 0)
        correct = opts[idx] if idx < len(opts) else "?"
        lines.append(
            f"{i}. Question: {item.get('question', '')}\n"
            f"   Correct answer: {correct}\n"
            f"   Why: {item.get('explanation', '')}"
        )
    user = (
        f"Subject: {subject}\n"
        "The student got these wrong:\n"
        + "\n".join(lines)
        + "\n\nExplain each topic again in 2-3 simple Hinglish lines like a teacher. "
        "Then give one memory trick for each."
    )
    return ask_ai(system, user, max_tokens=1200)


# ----------------- FEATURE 5: DATES / MAP / PYQ -----------------
def get_facts(subject, chapter, kind):
    system = BASE_SYSTEM + " You give exam-focused facts."
    user = f"""
Subject: {subject}
Chapter / Topic: {chapter}
Type of help: {kind}

Instructions:
- "Important dates": list dates with event, year, and a memory trick.
- "Map points": list places with what is located there and a map tip.
- "PYQs": list 5 previous-year style questions (2, 3, 5 mark mix) with brief hints.

Use simple Hinglish. Keep it under 350 words.
"""
    return ask_ai(system, user, max_tokens=1200)


# ================= UI =================
with st.sidebar:
    st.title("📚 Class 10 SST Agent")
    st.caption("NCERT • History • Geography • Civics • Economics")
    if API_KEY == PLACEHOLDER_KEY:
        st.error("⚠️ API key not set.")
        st.info("Add `NVIDIA_API_KEY` in Streamlit Cloud → Settings → Secrets.")
    else:
        st.success("✅ API key loaded")
    st.markdown("---")
    st.markdown(f"**Model:** `{MODEL_ID}`")
    st.caption("If retired, change the single `MODEL_ID` line in `app.py`.")
    st.markdown("---")
    st.caption("Always cross-check facts with your NCERT book.")

st.title("📚 Class 10 Social Science AI Agent")
st.caption("Your personal Hinglish teacher for History, Geography, Civics and Economics.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📖 Chapter Explanation",
        "✍️ 2/3/5 Mark Answers",
        "🗓️ Study Plan",
        "🧪 MCQ Test",
        "📌 Dates, Maps & PYQs",
    ]
)

# ---------- TAB 1 ----------
with tab1:
    st.header("📖 Explain any chapter in simple Hinglish")
    subject = st.selectbox("Subject", SUBJECTS, key="t1_subject")
    chapter = st.text_input(
        "Chapter or topic",
        placeholder="e.g. The Rise of Nationalism in Europe",
        key="t1_chapter",
    )
    if st.button("Explain", key="t1_btn"):
        if not chapter.strip():
            st.warning("Please type a chapter or topic.")
        else:
            with st.spinner("Teacher is thinking..."):
                st.markdown(explain_chapter(subject, chapter))

# ---------- TAB 2 ----------
with tab2:
    st.header("✍️ Exam-style answers (2, 3, 5 marks)")
    subject = st.selectbox("Subject", SUBJECTS, key="t2_subject")
    question = st.text_area(
        "Question",
        placeholder="e.g. Why did Gandhiji start the Non-Cooperation Movement?",
        key="t2_q",
    )
    marks = st.radio("Marks", [2, 3, 5], horizontal=True, key="t2_marks")
    if st.button("Write answer", key="t2_btn"):
        if not question.strip():
            st.warning("Please type a question.")
        else:
            with st.spinner("Writing answer..."):
                st.markdown(mark_answer(subject, question, marks))

# ---------- TAB 3 ----------
with tab3:
    st.header("🗓️ Daily study plan for your board exam")
    today = date.today()
    exam_year = today.year if today <= date(today.year, 2, 17) else today.year + 1
    default_exam = date(exam_year, 2, 17)

    exam_date = st.date_input("Exam date", value=default_exam, key="t3_date")
    daily_hours = st.slider("Daily study hours", 1, 4, 2, key="t3_hours")
    weak = st.text_area(
        "Your weak topics (comma separated)",
        placeholder="e.g. History dates, Civics definitions, Economics graphs",
        key="t3_weak",
    )
    if st.button("Make my plan", key="t3_btn"):
        with st.spinner("Planning your study..."):
            st.markdown(
                make_plan(
                    exam_date,
                    daily_hours,
                    weak if weak.strip() else "almost all topics",
                    ", ".join(SUBJECTS),
                )
            )

# ---------- TAB 4 ----------
with tab4:
    st.header("🧪 MCQ test")
    subject = st.selectbox("Subject", SUBJECTS, key="t4_subject")
    topic = st.text_input(
        "Topic", placeholder="e.g. Resources and Development", key="t4_topic"
    )
    n = st.slider("How many questions?", 3, 10, 5, key="t4_n")
    if st.button("Start test", key="t4_start"):
        if not topic.strip():
            st.warning("Please type a topic.")
        else:
            with st.spinner("Preparing your test..."):
                raw = generate_mcqs(subject, topic, n)
                parsed = parse_json_array(raw)
            if parsed:
                st.session_state.mcqs = parsed
                st.session_state.mcq_checked = False
                st.session_state.mcq_subject = subject
                st.session_state.mcq_topic = topic
            else:
                st.error("AI did not return a clean test. Please tap Start test again.")
                with st.expander("See raw AI reply"):
                    st.code(raw)

    if st.session_state.get("mcqs"):
        mcqs = st.session_state.mcqs
        st.write("### Answer these questions:")
        answers = {}
        for i, q in enumerate(mcqs):
            st.markdown(f"**Q{i + 1}. {q.get('question', '')}**")
            opts = q.get("options", [])
            answers[i] = st.radio(
                "Choose your answer", opts, key=f"mcq_{i}", index=None
            )

        if st.button("Check my answers", key="t4_check"):
            score = 0
            wrong = []
            for i, q in enumerate(mcqs):
                opts = q.get("options", [])
                idx = q.get("answer_index", 0)
                correct_text = opts[idx] if idx < len(opts) else ""
                if answers.get(i) == correct_text:
                    score += 1
                else:
                    wrong.append(q)
            st.session_state.mcq_score = score
            st.session_state.mcq_wrong = wrong
            st.session_state.mcq_checked = True

        if st.session_state.get("mcq_checked"):
            total = len(mcqs)
            st.success(f"Score: {st.session_state.mcq_score} / {total}")
            wrong = st.session_state.get("mcq_wrong", [])
            if wrong:
                st.warning("Some answers were wrong. Let me explain those topics again 👇")
                with st.spinner("Re-explaining..."):
                    st.markdown(
                        re_explain(wrong, st.session_state.get("mcq_subject", ""))
                    )
            else:
                st.balloons()
                st.info("Perfect! You got everything right. 🎉")

# ---------- TAB 5 ----------
with tab5:
    st.header("📌 Important dates, map points & PYQs")
    subject = st.selectbox("Subject", SUBJECTS, key="t5_subject")
    chapter = st.text_input(
        "Chapter or topic", placeholder="e.g. Nationalism in India", key="t5_chapter"
    )
    kind = st.radio(
        "What do you want?",
        ["Important dates", "Map points", "PYQs"],
        horizontal=True,
        key="t5_kind",
    )
    if st.button("Get it", key="t5_btn"):
        if not chapter.strip():
            st.warning("Please type a chapter or topic.")
        else:
            with st.spinner("Fetching..."):
                st.markdown(get_facts(subject, chapter, kind))