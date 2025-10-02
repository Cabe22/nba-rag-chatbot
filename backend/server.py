from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import sqlalchemy as sa
from backend.config import DB_DSN, EMBED_MODEL, LLM_MODEL
from backend.utils import ollama_embed, ollama_generate
from sqlalchemy import text

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
eng = sa.create_engine(DB_DSN)


class Q(BaseModel):
    question: str


@app.post("/api/chat")
def answer(q: Q):
    print(f'Received question: {q.question}')
       
    if not q.question or len(q.question.strip()) == 0:
        return {"answer": "Please ask a question about NBA statistics.", "evidence": []}
       
    try:
        qvec = ollama_embed(EMBED_MODEL, q.question)
        with eng.begin() as cx:
            
            rows = cx.execute(
                text(
                    "SELECT game_id, game_timestamp, home_team_id, away_team_id, "
                    "home_points, away_points, season "
                    "FROM game_details "
                    "ORDER BY embedding <-> (:q)::vector "
                    "LIMIT :k"
                ),
                {"q": qvec, "k": 10}, 
            ).mappings().all()
           
        
        ctx = "\n".join([
            f"Game {r['game_id']}: {r['home_team_id']} vs {r['away_team_id']} "
            f"({r['home_points']}-{r['away_points']}) on {r['game_timestamp']}"
            for r in rows
        ])
           
        resp = ollama_generate(
            LLM_MODEL, 
            f"Based on this NBA game data, find the HIGHEST scoring team.\n"
            f"Context:\n{ctx}\n\n"
            f"Question: {q.question}\n"
            f"Look at ALL scores carefully and return the maximum value.\n"
            f"Answer:"
        )
           
        return {
            "answer": resp,
            "evidence": [{"table": "game_details", "id": int(r["game_id"])} for r in rows[:5]],
        }
    except Exception as e:
        print(f"Error: {e}")
        return {"answer": "An error occurred while processing your question.", "evidence": []}