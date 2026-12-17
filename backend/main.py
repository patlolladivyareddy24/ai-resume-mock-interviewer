import json
import os
from typing import Dict, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="AI Resume Mock Interviewer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateQuestionsRequest(BaseModel):
    """Input payload for generating interview questions."""
    resume_text: str
    role: str
    level: str = "Mid"
    focus: str = "Mixed"


class EvaluateAnswerRequest(BaseModel):
    """Input payload for evaluating a candidate answer."""
    question: str
    answer: str
    role: str
    level: str = "Mid"


def get_gemini_client() -> genai.Client:
    """Initializes and returns a Gemini API client using the environment key."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in the environment.")
    return genai.Client(api_key=api_key)


def validate_non_empty(value: str, field_name: str, min_length: int = 2) -> str:
    """Validates that a text field is non-empty and meets minimum length."""
    cleaned = value.strip()
    if len(cleaned) < min_length:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must be at least {min_length} characters long.",
        )
    return cleaned


def build_questions_prompt(resume_text: str, role: str, level: str, focus: str) -> str:
    """Builds the prompt asking Gemini to return tailored interview questions as JSON."""
    return (
        f"You are an experienced technical interviewer hiring for a {level} {role} role. "
        f"Focus on: {focus}. Based on the resume below, generate exactly 5 realistic interview questions.\n\n"
        f"Resume:\n{resume_text}\n\n"
        'Return ONLY valid JSON in this exact format: {"questions": ["q1", "q2", "q3", "q4", "q5"]}'
    )


def build_evaluation_prompt(question: str, answer: str, role: str, level: str) -> str:
    """Builds the prompt asking Gemini to score and give feedback on an answer."""
    return (
        f"Evaluate this candidate's answer for a {level} {role} interview.\n"
        f"Question: {question}\n"
        f"Answer: {answer}\n\n"
        'Return ONLY valid JSON in this exact format: '
        '{"clarity": 8, "relevance": 8, "depth": 7, "overall": 7.7, "feedback": "short actionable feedback"}'
    )


def parse_json_response(raw_text: str) -> Dict:
    """Strips markdown fences if present and parses a JSON response string."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return json.loads(cleaned)


@app.get("/health")
def health_check() -> Dict[str, str]:
    """Returns API health status."""
    return {"status": "ok"}


@app.post("/api/questions")
def generate_questions(payload: GenerateQuestionsRequest) -> Dict[str, List[str]]:
    """Generates 5 tailored interview questions from the uploaded resume text."""
    resume_text = validate_non_empty(payload.resume_text, "resume_text", 20)
    role = validate_non_empty(payload.role, "role", 2)
    prompt = build_questions_prompt(resume_text, role, payload.level, payload.focus)

    try:
        client = get_gemini_client()
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        data = parse_json_response(response.text)
        return {"questions": data["questions"]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/evaluate")
def evaluate_answer(payload: EvaluateAnswerRequest) -> Dict:
    """Evaluates a single candidate answer and returns scores and feedback."""
    question = validate_non_empty(payload.question, "question", 5)
    answer = validate_non_empty(payload.answer, "answer", 5)
    role = validate_non_empty(payload.role, "role", 2)
    prompt = build_evaluation_prompt(question, answer, role, payload.level)

    try:
        client = get_gemini_client()
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return parse_json_response(response.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def run_tests() -> None:
    """Runs self-contained unit tests without external frameworks."""
    checks = [
        (
            "parse_json_response strips code fences",
            parse_json_response('```json\n{"ok": true}\n```') == {"ok": True},
        ),
        (
            "build_questions_prompt includes role",
            "Backend Developer" in build_questions_prompt("Python SQL", "Backend Developer", "Mid", "Technical"),
        ),
        (
            "build_evaluation_prompt includes question",
            "Explain REST" in build_evaluation_prompt("Explain REST", "It is stateless.", "Backend", "Mid"),
        ),
    ]
    passed = 0
    failed = 0
    for name, result in checks:
        if result:
            print(f"PASS: {name}")
            passed += 1
        else:
            print(f"FAIL: {name}")
            failed += 1
    print(f"\nSummary: {passed} passed, {failed} failed")