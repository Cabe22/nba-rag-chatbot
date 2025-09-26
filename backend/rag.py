import os
import json
import sqlalchemy as sa
from sqlalchemy import text
from backend.config import DB_DSN, EMBED_MODEL, LLM_MODEL
from backend.utils import ollama_embed, ollama_generate

BASE_DIR = os.path.dirname(__file__)
QUESTIONS_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "part1", "questions.json"))
ANSWERS_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "part1", "answers.json"))
TEMPLATE_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "part1", "answers_template.json"))


def retrieve(cx, qvec, k=10): # Increased k for better context
    sql = (
       "SELECT game_id, game_timestamp, home_team_id, away_team_id, home_points, away_points, "
        "1 - (embedding <=> (:q)::vector) AS score FROM game_details ORDER BY embedding <-> (:q)::vector LIMIT :k"
    )
    return cx.execute(text(sql), {"q": qvec, "k": k}).mappings().all()


def build_context(rows):
    return "\n".join(
        [
            f"{r['game_id']} {r['game_timestamp']} {r['home_team_id']} vs {r['away_team_id']} {r['home_points']}-{r['away_points']}"
            for r in rows
        ]
    )


# Feel free to edit this prompt, but ensure it still uses context directly from the embeddings
def answer(question, rows):
    # Use answers template in the response
    with open(TEMPLATE_PATH, encoding="utf-8") as f:
        answers_template = json.load(f)

    ctx = "\n".join([
        f"game_id:{r['game_id']} | date:{r['game_timestamp']} | "
        f"home_team:{r['home_team_id']} vs away_team:{r['away_team_id']} | "
        f"score: {r['home_points']}-{r['away_points']}"
        for r in rows
    ])

    # Determine which template to use based on question content
    if "winner" in question.lower() or "who won" in question.lower():
        template = {"winner": "", "score": ""}
    elif "triple-double" in question.lower():
        template = {"player_name": "", "points": 0, "rebounds": 0, "assists": 0}
    elif "player" in question.lower() or "scored" in question.lower() and "points" in question.lower():
        template = {"player_name": "", "points": 0}
    else:
        template = {"points": 0}
    
    prompt = (
        f"Extract EXACT values from the context to answer the question.\n"
        f"Return ONLY a JSON object with these exact fields:\n"
        f"{json.dumps(template)}\n\n"
        f"Rules:\n"
        f"- points: exact number only\n"
        f"- winner: team_id number only (e.g., 1610612744)\n"
        f"- score: format 'XXX-YYY'\n"
        f"- player_name: actual name or empty string\n"
        f"- Use 0 for missing numbers, empty string for missing text\n"
        f"- Return ONLY the JSON, no other text\n\n"
        f"Context:\n{ctx}\n\n"
        f"Question: {question}\n"
        f"JSON:"
    )

    response = ollama_generate(LLM_MODEL, prompt)

    # Clean up response
    try:
        import re
        # Remove any text before/after JSON
        json_match = re.search(r'\{[^{}]*\}', response)
        if json_match:
            return json.loads(json_match.group())
        else:
            return json.loads(response)
    except:
        # Fallback to template with zeros
        return template


if __name__ == "__main__":
    eng = sa.create_engine(DB_DSN)
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        qs = json.load(f)
    outs = []
    with eng.begin() as cx:
        for q in qs:
            qvec = ollama_embed(EMBED_MODEL, q["question"])
            rows = retrieve(cx, qvec, 10) # 10 for more context
            ans = answer(q["question"], rows)

            # Create proper output structure (no duplicate evidence)
            outs.append({
                "answer": ans,
                "evidence": [{"table": "game_details", "id": int(r["game_id"])} for r in rows[:5]],
            })
    with open(ANSWERS_PATH, "w", encoding="utf-8") as f:
        json.dump(outs, f, ensure_ascii=False, indent=2)
