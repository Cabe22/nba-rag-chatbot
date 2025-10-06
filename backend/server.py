from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import sqlalchemy as sa
from backend.config import DB_DSN, EMBED_MODEL, LLM_MODEL
from backend.utils import ollama_embed, ollama_generate
from sqlalchemy import text
import re
import math
from datetime import datetime
from json import JSONDecoder
import json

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


# ─── Question Templates ──────────────────────────────────────────────────────
QUESTION_TEMPLATES = {
    "team_score":
      "How many points did TEAM score against opponent on DATE?",
    "game_winner":
      "Which team won the game between TEAM and TEAM on DATE, and what was the final score?",
    "player_score":
      "How many points did PLAYER score in GAME?",
    "leading_scorer":
      "Who was the leading scorer in the game between TEAM and TEAM on DATE, and how many points did he score?",
    "triple_double":
      "Which player recorded a triple-double in the game between TEAM and TEAM on DATE, and what were his points, rebounds, and assists?",
    "player_exact_points":
      "Which player had X points on DATE?"
}

# ─── TEAM ALIASES ─────────────────────────────────────────────────────────────
def load_team_aliases(cx):
    rows = cx.execute(text(
        "SELECT team_id, abbreviation, name, city FROM teams"
    )).mappings().all()
    aliases = {}
    for r in rows:
        tid = r["team_id"]
        for alias in (r["abbreviation"], r["name"], r["city"]):
            if alias:
                aliases[alias.lower()] = tid
        if r["name"].lower() == "warriors":
            aliases["dubs"] = tid
        if r["name"].lower() == "mavericks":
            aliases["mavs"] = tid
    return aliases

def get_team_name(cx, team_id):
    """Get the team name from team_id"""
    row = cx.execute(text(
        "SELECT name, city FROM teams WHERE team_id = :tid"
    ), {"tid": team_id}).mappings().first()
    if row:
        return f"{row['city']} {row['name']}"
    return str(team_id)

def extract_teams(cx, question: str):
    q = question.lower()
    aliases = load_team_aliases(cx)
    matches = [(q.find(a), tid) for a, tid in aliases.items() if q.find(a) >= 0]
    ordered = []
    for pos, tid in sorted(matches, key=lambda x: x[0]):
        if tid not in ordered:
            ordered.append(tid)
    return ordered

# ─── Helpers ──────────────────────────────────────────────────────────────────
def cosine_sim(a, b):
    dot = sum(x*y for x,y in zip(a,b))
    mag = math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(y*y for y in b))
    return dot/mag if mag else 0.0

# ─── DATE PARSING ────────────────────────────────────────────────────────────
def parse_date(question: str):
    patterns = [
        r'(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})',
        r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),?\s+(\d{4})',
        r'(\d{4})-(\d{2})-(\d{2})',
    ]
    q = question.lower()
    
    year_match = re.search(r'(202[0-9])', question)
    context_year = int(year_match.group(1)) if year_match else None
    
    for pat in patterns:
        m = re.search(pat, question, re.IGNORECASE)
        if not m:
            continue
        try:
            if m.group(1).isalpha():
                month = {
                    'january': 1, 'february': 2, 'march': 3, 'april': 4,
                    'may': 5, 'june': 6, 'july': 7, 'august': 8,
                    'september': 9, 'october': 10, 'november': 11, 'december': 12
                }[m.group(1).lower()]
                day, year = int(m.group(2)), int(m.group(3))
            elif len(m.group(1)) == 4:
                year, month, day = map(int, m.groups())
            else:
                month, day, year = map(int, m.groups())
            if year < 100:
                year += 2000
            return datetime(year, month, day).date()
        except:
            continue

    if context_year:
        m = re.search(r'(\d{1,2})/(\d{1,2})(?!/\d)', question)
        if m:
            try:
                month, day = map(int, m.groups())
                return datetime(context_year, month, day).date()
            except:
                pass

    if 'christmas' in q:
        year = context_year if context_year else (2023 if '2023' in q else 2024)
        return datetime(year, 12, 25).date()
    if 'new year' in q or "new year's" in q:
        if '2024' in q:
            return datetime(2024, 12, 31).date()
        elif '2023' in q:
            return datetime(2023, 12, 31).date()
        else:
            return datetime(2024, 12, 31).date()

    return None

# ─── DATE VALIDATION ─────────────────────────────────────────────────────────
def validate_date_exists(cx, date):
    result = cx.execute(text(
        "SELECT COUNT(*) as count FROM game_details WHERE DATE(game_timestamp) = :d"
    ), {"d": date}).mappings().first()
    return result["count"] > 0

# ─── CONTEXT BUILDER ─────────────────────────────────────────────────────────
def build_context(games, players=None):
    lines = []
    for g in games:
        lines.append(
            f"Game {g['game_id']} on {g['game_timestamp']}: "
            f"{g['home_team_id']} vs {g['away_team_id']} "
            f"({g['home_points']}-{g['away_points']})"
        )
    if players:
        for p in players:
            lines.append(
                f"{p['first_name']} {p['last_name']} scored {p['points']} points, "
                f"{p['rebounds']} rebounds, {p['assists']} assists "
                f"in game {p['game_id']}"
            )
    return "\n".join(lines)

# ─── RULE‐BASED HANDLERS ─────────────────────────────────────────────────────
def handle_team_score(cx, date, teams):
    sql = """
    SELECT game_id, home_team_id, away_team_id, home_points, away_points
    FROM game_details
    WHERE DATE(game_timestamp)=:d
      AND (home_team_id IN :t AND away_team_id IN :t)
    LIMIT 1
    """
    row = cx.execute(text(sql), {"d": date, "t": tuple(teams)}).mappings().first()
    if not row:
        return None
    tid = teams[0]
    pts = row["home_points"] if tid == row["home_team_id"] else row["away_points"]
    return {
        "points": int(pts),
        "evidence": [{"table": "game_details", "id": int(row["game_id"])}]
    }

def handle_game_winner(cx, date, teams):
    sql = """
    SELECT game_id, home_points, away_points, winning_team_id
    FROM game_details
    WHERE DATE(game_timestamp)=:d
      AND (home_team_id IN :t AND away_team_id IN :t)
    LIMIT 1
    """
    row = cx.execute(text(sql), {"d": date, "t": tuple(teams)}).mappings().first()
    if not row:
        return None
    score = f"{row['home_points']}-{row['away_points']}"
    return {
        "winner": str(row["winning_team_id"]),
        "score": score,
        "evidence": [{"table": "game_details", "id": int(row["game_id"])}]
    }

def handle_player_score(cx, date, teams, question):
    player_pattern = r'(?:did|How many points did)\s+([A-Z][a-z]+(?:\s+[A-ZÄ][a-zÄ‡]+)+)'
    match = re.search(player_pattern, question)
    
    if match:
        full_name = match.group(1).strip()
        name_parts = full_name.split()
        fn = name_parts[0].lower()
        ln = name_parts[-1].lower()
        
        ps = cx.execute(text("""
        SELECT pbs.game_id, pbs.points, p.first_name, p.last_name
        FROM player_box_scores pbs
        JOIN players p ON pbs.person_id=p.player_id
        JOIN game_details gd ON pbs.game_id = gd.game_id
        WHERE DATE(gd.game_timestamp) = :d
          AND LOWER(p.first_name) = :fn 
          AND LOWER(p.last_name) = :ln
        LIMIT 1
        """), {"d": date, "fn": fn, "ln": ln}).mappings().first()
        
        if ps:
            return {
                "player_name": f"{ps['first_name']} {ps['last_name']}",
                "points": int(ps["points"]),
                "evidence": [{"table": "player_box_scores", "id": int(ps["game_id"])}]
            }
    
    if teams:
        sql = """
        SELECT pbs.game_id, pbs.points, p.first_name, p.last_name
        FROM player_box_scores pbs
        JOIN players p ON pbs.person_id=p.player_id
        JOIN game_details gd ON pbs.game_id=gd.game_id
        WHERE DATE(gd.game_timestamp)=:d
          AND (gd.home_team_id IN :t OR gd.away_team_id IN :t)
        ORDER BY pbs.points DESC
        LIMIT 1
        """
        ps = cx.execute(text(sql), {"d": date, "t": tuple(teams)}).mappings().first()
        if ps:
            return {
                "player_name": f"{ps['first_name']} {ps['last_name']}",
                "points": int(ps["points"]),
                "evidence": [{"table": "player_box_scores", "id": int(ps["game_id"])}]
            }
    
    return None

def handle_leading_scorer(cx, date, teams):
    sql = """
    SELECT pbs.game_id, pbs.points, p.first_name, p.last_name
    FROM player_box_scores pbs
    JOIN players p ON pbs.person_id=p.player_id
    JOIN game_details gd ON pbs.game_id=gd.game_id
    WHERE DATE(gd.game_timestamp)=:d
      AND (gd.home_team_id IN :t OR gd.away_team_id IN :t)
    ORDER BY pbs.points DESC
    LIMIT 1
    """
    ps = cx.execute(text(sql), {"d": date, "t": tuple(teams)}).mappings().first()
    if not ps:
        return None
    return {
        "player_name": f"{ps['first_name']} {ps['last_name']}",
        "points": int(ps["points"]),
        "evidence": [{"table": "player_box_scores", "id": int(ps["game_id"])}]
    }

def handle_triple_double(cx, date, teams):
    sql1 = """
    SELECT game_id FROM game_details
    WHERE DATE(game_timestamp)=:d
      AND (home_team_id IN :t OR away_team_id IN :t)
    LIMIT 1
    """
    gr = cx.execute(text(sql1), {"d": date, "t": tuple(teams)}).mappings().first()
    if not gr:
        return None
    gid = gr["game_id"]

    sql2 = """
    SELECT pbs.points,
           (pbs.offensive_reb + pbs.defensive_reb) AS rebounds,
           pbs.assists,
           p.first_name,
           p.last_name
    FROM player_box_scores pbs
    JOIN players p ON pbs.person_id = p.player_id
    WHERE pbs.game_id = :g
      AND pbs.points >= 10
      AND (pbs.offensive_reb + pbs.defensive_reb) >= 10
      AND pbs.assists >= 10
    LIMIT 1
    """
    ps = cx.execute(text(sql2), {"g": gid}).mappings().first()
    if not ps:
        return None

    return {
        "player_name": f"{ps['first_name']} {ps['last_name']}",
        "points": int(ps["points"]),
        "rebounds": int(ps["rebounds"]),
        "assists": int(ps["assists"]),
        "evidence": [{"table": "player_box_scores", "id": int(gid)}]
    }

def handle_player_exact_points(cx, date, teams, question):
    m = re.search(r"(\d+)\s*points", question.lower())
    if not m:
        return None
    pts = int(m.group(1))
    
    if teams:
        sql = """
        SELECT pbs.game_id, pbs.points, p.first_name, p.last_name
        FROM player_box_scores pbs
        JOIN players p ON pbs.person_id = p.player_id
        JOIN game_details gd ON pbs.game_id = gd.game_id
        WHERE DATE(gd.game_timestamp) = :d
          AND pbs.points = :pts
          AND (gd.home_team_id IN :t OR gd.away_team_id IN :t)
        LIMIT 1
        """
        pr = cx.execute(text(sql), {"d": date, "pts": pts, "t": tuple(teams)}).mappings().first()
    else:
        sql = """
        SELECT pbs.game_id, pbs.points, p.first_name, p.last_name
        FROM player_box_scores pbs
        JOIN players p ON pbs.person_id = p.player_id
        JOIN game_details gd ON pbs.game_id = gd.game_id
        WHERE DATE(gd.game_timestamp) = :d
          AND pbs.points = :pts
        LIMIT 1
        """
        pr = cx.execute(text(sql), {"d": date, "pts": pts}).mappings().first()
    
    if not pr:
        return None

    return {
        "player_name": f"{pr['first_name']} {pr['last_name']}",
        "points": int(pr["points"]),
        "evidence": [{"table": "player_box_scores", "id": int(pr["game_id"])}]
    }

# ─── LLM FALLBACK ─────────────────────────────────────────────────────────────
def fallback_llm(cx, question):
    date = parse_date(question)
    teams = extract_teams(cx, question)
    
    if date and teams:
        games = cx.execute(text(
            "SELECT game_id, game_timestamp, home_team_id, away_team_id, "
            "home_points, away_points FROM game_details "
            "WHERE DATE(game_timestamp) = :d "
            "AND (home_team_id IN :t OR away_team_id IN :t) "
            "ORDER BY game_timestamp DESC LIMIT 10"
        ), {"d": date, "t": tuple(teams)}).mappings().all()
        
        player_rows = cx.execute(text(
            "SELECT pbs.game_id, pbs.person_id, pbs.team_id, pbs.points, "
            "pbs.offensive_reb + pbs.defensive_reb as rebounds, pbs.assists, "
            "p.first_name, p.last_name "
            "FROM player_box_scores pbs "
            "JOIN players p ON pbs.person_id = p.player_id "
            "JOIN game_details gd ON pbs.game_id = gd.game_id "
            "WHERE DATE(gd.game_timestamp) = :d "
            "ORDER BY pbs.points DESC LIMIT 20"
        ), {"d": date}).mappings().all()
    else:
        games = cx.execute(text(
            "SELECT game_id, game_timestamp, home_team_id, away_team_id, "
            "home_points, away_points FROM game_details "
            "ORDER BY game_timestamp DESC LIMIT 20"
        )).mappings().all()

        player_rows = cx.execute(text(
            "SELECT pbs.game_id, pbs.person_id, pbs.team_id, pbs.points, "
            "pbs.offensive_reb + pbs.defensive_reb as rebounds, pbs.assists, "
            "p.first_name, p.last_name "
            "FROM player_box_scores pbs "
            "JOIN players p ON pbs.person_id = p.player_id "
            "ORDER BY pbs.game_id DESC LIMIT 30"
        )).mappings().all()

    ctx = build_context(games, player_rows)
    prompt = (
        "Answer the question using only the context below. "
        "Return a JSON object with the answer. "
        "Cite game_ids in your evidence array.\n"
        f"Context:\n{ctx}\n\nQ: {question}\nA:"
    )
    raw = ollama_generate(LLM_MODEL, prompt).strip()
    decoder = JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(raw)
    except json.JSONDecodeError:
        return {"answer": raw, "evidence": []}
    return obj


@app.post("/api/chat")
def answer(q: Q):
    print(f'Received question: {q.question}')
       
    if not q.question or len(q.question.strip()) == 0:
        return {"answer": "Please ask a question about NBA statistics.", "evidence": []}
       
    try:
        with eng.begin() as cx:
            qtext = q.question
            
            # Parse date and teams
            date = parse_date(qtext)
            teams = extract_teams(cx, qtext)

            # If no date found, use LLM fallback
            if not date:
                result = fallback_llm(cx, qtext)
                return result

            # Check if the date exists in the database
            if not validate_date_exists(cx, date):
                return {
                    "answer": "No game on that date, please ask about a game from the 2023-24 and 2024-25 seasons, and only matchups involving at least one Western Conference team",
                    "evidence": []
                }

            # Classify by embedding similarity to templates
            qvec = ollama_embed(EMBED_MODEL, qtext)
            sims = {}
            for label, templ in QUESTION_TEMPLATES.items():
                vec = ollama_embed(EMBED_MODEL, templ)
                sims[label] = cosine_sim(qvec, vec)
            best = max(sims, key=sims.get)

            # Attempt rule-based handler
            handler = {
                "team_score": lambda: handle_team_score(cx, date, teams),
                "game_winner": lambda: handle_game_winner(cx, date, teams),
                "player_score": lambda: handle_player_score(cx, date, teams, qtext),
                "leading_scorer": lambda: handle_leading_scorer(cx, date, teams),
                "triple_double": lambda: handle_triple_double(cx, date, teams),
                "player_exact_points": lambda: handle_player_exact_points(cx, date, teams, qtext)
            }[best]()

            if handler is not None:
                result = handler
            else:
                result = fallback_llm(cx, qtext)

            # Format result for frontend display
            if "answer" not in result:
                # Convert structured data to readable answer
                if "points" in result and "player_name" not in result:
                    result["answer"] = f"{result['points']} points"
                elif "player_name" in result and "rebounds" in result and "assists" in result:
                    result["answer"] = f"{result['player_name']} recorded a triple-double with {result['points']} points, {result['rebounds']} rebounds, and {result['assists']} assists"
                elif "player_name" in result:
                    result["answer"] = f"{result['player_name']} scored {result['points']} points"
                elif "winner" in result and "score" in result:
                    result["answer"] = f"The winner was team {result['winner']} with a final score of {result['score']}"
                else:
                    result["answer"] = str(result)

            return result
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return {"answer": "An error occurred while processing your question.", "evidence": []}