"""Utility untuk membersihkan output LLM menjadi JSON array yang valid."""
import json
import re
from typing import Any, Dict, List

KEY_MAPPING = {
    "type": "tipe",
    "question": "soal",
    "options": "pilihan",
    "answer": "kunci",
    "explanation": "alasan",
    "source_page": "sumber_halaman",
}

REQUIRED_KEYS = ["no", "tipe", "soal", "pilihan", "kunci", "alasan", "sumber_halaman"]


def _normalize_item(obj: Dict[str, Any], idx: int) -> Dict[str, Any]:
    mapped: Dict[str, Any] = {}

    for key, value in obj.items():
        mapped_key = KEY_MAPPING.get(key, key)
        mapped[mapped_key] = value

    mapped.setdefault("no", idx + 1)
    mapped.setdefault("tipe", "-")
    mapped.setdefault("soal", "")
    mapped.setdefault("pilihan", None)
    mapped.setdefault("kunci", "")
    mapped.setdefault("alasan", "")
    mapped.setdefault("sumber_halaman", "-")

    try:
        mapped["no"] = int(mapped["no"])
    except Exception:
        mapped["no"] = idx + 1

    if mapped.get("pilihan") in ["null", "None", "-"]:
        mapped["pilihan"] = None

    return {k: mapped.get(k) for k in REQUIRED_KEYS}


def extract_clean_json(text: str) -> List[Dict[str, Any]]:
    """Membersihkan output LLM dan mengembalikan list dict.

    Fungsi ini menangani kasus umum:
    - Output dibungkus ```json
    - LLM mengembalikan objek tunggal, bukan array
    - JSON terpotong di akhir
    - Key bahasa Inggris seperti question/options/answer
    """
    if not text:
        return []

    cleaned = re.sub(r"```json\s*", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"```\s*", "", cleaned).strip()

    # Ambil area antara [ pertama dan ] terakhir jika ada.
    start_array = cleaned.find("[")
    end_array = cleaned.rfind("]")
    candidates = []

    if start_array != -1 and end_array != -1 and end_array > start_array:
        candidates.append(cleaned[start_array : end_array + 1])

    # Jika array tidak tertutup, potong sampai object terakhir lalu tutup array.
    if cleaned.startswith("[") and not cleaned.endswith("]"):
        last_brace = cleaned.rfind("}")
        if last_brace != -1:
            candidates.append(cleaned[: last_brace + 1] + "]")

    # Fallback objek tunggal.
    start_obj = cleaned.find("{")
    end_obj = cleaned.rfind("}")
    if start_obj != -1 and end_obj != -1 and end_obj > start_obj:
        candidates.append("[" + cleaned[start_obj : end_obj + 1] + "]")

    # Coba parse kandidat.
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                parsed = [parsed]
            if isinstance(parsed, list):
                return [_normalize_item(x, i) for i, x in enumerate(parsed) if isinstance(x, dict)]
        except json.JSONDecodeError:
            continue

    # Fallback ekstraksi raw object satu per satu.
    objects = []
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(cleaned):
        start = cleaned.find("{", idx)
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(cleaned[start:])
            if isinstance(obj, dict):
                objects.append(_normalize_item(obj, len(objects)))
            idx = start + end
        except json.JSONDecodeError:
            idx = start + 1

    return objects


def to_json_string(data: List[Dict[str, Any]]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)
