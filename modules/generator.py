"""Generation module menggunakan Hugging Face Router API."""

import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI

from modules.json_utils import extract_clean_json
from modules.prompts import build_prompt


load_dotenv()

DEFAULT_MODEL_ID = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct")


def get_hf_token() -> str:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")

    if not token:
        raise ValueError(
            "HF_TOKEN belum tersedia. Masukkan token Hugging Face di file .env lokal "
            "atau di Settings > Variables and secrets pada Hugging Face Spaces."
        )

    return token


def call_hf_llm(
    prompt: str,
    model_id: str = DEFAULT_MODEL_ID,
    max_tokens: int = 2200,
    temperature: float = 0.1,
) -> str:
    """
    Memanggil LLM melalui Hugging Face Router.
    Endpoint ini memakai router.huggingface.co, bukan api-inference.huggingface.co.
    """

    token = get_hf_token()

    client = OpenAI(
        base_url="https://router.huggingface.co/v1",
        api_key=token,
    )

    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "system",
                "content": (
                    "Kamu adalah asisten pembuat soal akademik. "
                    "Jawab hanya dalam RAW JSON ARRAY valid. "
                    "Jangan menulis markdown, pembuka, atau penutup."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return response.choices[0].message.content


def generate_questions_from_context(
    context: str,
    tingkat_kesulitan: str,
    tipe_soal: str,
    jumlah_soal: int,
    model_id: str = DEFAULT_MODEL_ID,
    max_tokens: int = 2200,
    temperature: float = 0.1,
) -> List[Dict[str, Any]]:
    """
    Membuat soal dari konteks hasil retrieval.
    Output akhirnya berupa list of dict agar cocok dengan app.py.
    """

    prompt = build_prompt(
        context=context,
        tingkat_kesulitan=tingkat_kesulitan,
        tipe_soal=tipe_soal,
        jumlah_soal=jumlah_soal,
    )

    raw_output = call_hf_llm(
        prompt=prompt,
        model_id=model_id,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    questions = extract_clean_json(raw_output)

    return questions