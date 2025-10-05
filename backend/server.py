from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import sqlalchemy as sa
from backend.config import DB_DSN
from backend.rag import route_and_answer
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


def format_result(result: dict) -> dict:
    """
    Convert handler result into frontend-friendly format with text answer.
    Handles various result formats flexibly.
    """
    # If result already has an 'answer' key, return as-is
    if "answer" in result:
        return result
    
    evidence = result.get("evidence", [])
    
    # Build answer text based on what fields are present
    if "winner" in result and "score" in result:
        answer = f"Team {result['winner']} won the game with a final score of {result['score']}."
    
    elif "player_name" in result:
        player = result["player_name"]
        
        # Triple-double
        if "rebounds" in result and "assists" in result and "points" in result:
            if result["points"] >= 10 and result["rebounds"] >= 10 and result["assists"] >= 10:
                answer = (f"{player} recorded a triple-double with "
                         f"{result['points']} points, {result['rebounds']} rebounds, "
                         f"and {result['assists']} assists.")
            else:
                answer = (f"{player} had {result['points']} points, "
                         f"{result['rebounds']} rebounds, and {result['assists']} assists.")
        
        # Single stat (points, rebounds, assists, steals, blocks)
        elif "points" in result:
            answer = f"{player} scored {result['points']} points."
        elif "rebounds" in result:
            answer = f"{player} had {result['rebounds']} rebounds."
        elif "assists" in result:
            answer = f"{player} had {result['assists']} assists."
        elif "steals" in result:
            answer = f"{player} had {result['steals']} steals."
        elif "blocks" in result:
            answer = f"{player} had {result['blocks']} blocks."
        else:
            # Generic player stat
            stats = [f"{k}: {v}" for k, v in result.items() 
                    if k not in ["player_name", "evidence"] and isinstance(v, (int, float))]
            answer = f"{player} - {', '.join(stats)}"
    
    elif "points" in result and "player_name" not in result:
        # Team points
        answer = f"The team scored {result['points']} points."
    
    else:
        # Generic fallback
        answer = str(result)
    
    return {"answer": answer, "evidence": evidence}


@app.post("/api/chat")
def answer(q: Q):
    print(f'\n=== Received question: {q.question} ===')
    
    if not q.question or len(q.question.strip()) == 0:
        return {"answer": "Please ask a question about NBA statistics.", "evidence": []}
    
    try:
        with eng.begin() as cx:
            # Use the intelligent routing system
            result = route_and_answer(cx, q.question)
            
            print(f"Raw result: {result}")
            
            # Format result for frontend
            formatted = format_result(result)
            
            print(f"Formatted answer: {formatted['answer']}")
            print("=" * 60)
            
            return formatted
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return {
            "answer": "I encountered an error processing your question. Please try rephrasing it.",
            "evidence": []
        }


@app.get("/api/health")
def health():
    """Health check endpoint."""
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)