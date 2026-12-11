import json
import os
import streamlit as st
from groq import Groq

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

st.set_page_config(page_title="AI Quiz Generator", page_icon="🧠", layout="centered")

DEFAULT_MODEL = "openai/gpt-oss-120b"


def get_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            key = ""
    return key


def generate_quiz(
    client: Groq, model: str, topic: str, difficulty: str, num_questions: int
) -> list[dict]:
    system_prompt = (
        "You are a quiz generator. Return ONLY valid JSON matching this exact schema: "
        '{"questions": [{"question": "...", "options": ["A", "B", "C", "D"], '
        '"answer": "A", "explanation": "..."}]}. '
        "Each item must have 4 distinct options, 'answer' must match one option string "
        "character-for-character, and 'explanation' should be concise."
    )
    user_prompt = (
        f"Create {num_questions} multiple-choice quiz questions on '{topic}' "
        f"at a '{difficulty}' difficulty level."
    )

    response = client.chat.completions.create(
        model=model,
        temperature=0.5,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    raw_content = response.choices[0].message.content or "{}"
    parsed = json.loads(raw_content)
    questions = parsed.get("questions", [])
    if not isinstance(questions, list) or not questions:
        raise ValueError("Model did not return a valid list of questions.")
    return questions


def main() -> None:
    st.title("🧠 AI Quiz Generator")
    st.caption(f"Powered by Groq API (`{DEFAULT_MODEL}`)")

    env_key = get_api_key()
    with st.sidebar:
        st.header("Configuration")
        api_key = st.text_input(
            "Groq API Key",
            value=env_key,
            type="password",
            help="Enter your Groq API key or set GROQ_API_KEY in Streamlit Secrets / .env.",
        )
        model = st.text_input("Model ID", value=DEFAULT_MODEL)
        difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
        num_questions = st.slider("Number of Questions", min_value=3, max_value=10, value=5)

    topic = st.text_input("Quiz Topic", placeholder="e.g., Python Basics, World History, Space")

    if "quiz_data" not in st.session_state:
        st.session_state.quiz_data = None
    if "submitted" not in st.session_state:
        st.session_state.submitted = False

    if st.button("Generate Quiz", type="primary"):
        if not api_key.strip():
            st.error("Please enter your Groq API key in the sidebar or Streamlit Secrets.")
            return
        if not topic.strip():
            st.error("Please enter a quiz topic.")
            return

        with st.spinner("Generating questions..."):
            try:
                client = Groq(api_key=api_key.strip())
                st.session_state.quiz_data = generate_quiz(
                    client=client,
                    model=model.strip(),
                    topic=topic.strip(),
                    difficulty=difficulty,
                    num_questions=num_questions,
                )
                st.session_state.submitted = False
            except Exception as exc:
                st.error(f"Failed to generate quiz: {exc}")

    quiz_data = st.session_state.quiz_data
    if quiz_data:
        st.divider()
        with st.form("quiz_form"):
            user_answers = {}
            for idx, item in enumerate(quiz_data):
                q_text = item.get("question", f"Question {idx + 1}")
                options = item.get("options", [])
                user_answers[idx] = st.radio(
                    f"**Q{idx + 1}. {q_text}**",
                    options=options,
                    key=f"q_{idx}",
                    index=None,
                )

            if st.form_submit_button("Submit Quiz"):
                st.session_state.submitted = True

        if st.session_state.submitted:
            score = 0
            st.divider()
            st.subheader("Results")
            for idx, item in enumerate(quiz_data):
                correct = item.get("answer")
                picked = user_answers.get(idx)
                explanation = item.get("explanation", "")
                if picked == correct:
                    score += 1
                    st.success(f"Q{idx + 1}: Correct! ({correct})")
                else:
                    st.error(
                        f"Q{idx + 1}: Your answer: {picked or 'None'} | Correct: {correct}"
                    )
                if explanation:
                    st.caption(f"Explanation: {explanation}")

            st.info(f"**Final Score:** {score} / {len(quiz_data)}")


if __name__ == "__main__":
    main()
