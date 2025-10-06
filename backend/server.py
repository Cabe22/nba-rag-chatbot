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
    "team_score": "How many points did TEAM score against opponent on DATE?",
    "game_winner": "Which team won the game between TEAM and TEAM on DATE, and what was the final score?",
    "player_score": "How many points did PLAYER score in GAME?",
    "player_assists": "How many assists did PLAYER have in GAME?",
    "player_rebounds": "How many rebounds did PLAYER have in GAME?",
    "player_steals": "How many steals did PLAYER have in GAME?",
    "player_blocks": "How many blocks did PLAYER have in GAME?",
    "player_turnovers": "How many turnovers did PLAYER have in GAME?",
    "player_fg2_made": "How many 2-point field goals did PLAYER make in GAME?",
    "player_fg2_attempted": "How many 2-point field goals did PLAYER attempt in GAME?",
    "player_fg3_made": "How many 3-point field goals did PLAYER make in GAME?",
    "player_fg3_attempted": "How many 3-point field goals did PLAYER attempt in GAME?",
    "player_ft_made": "How many free throws did PLAYER make in GAME?",
    "player_ft_attempted": "How many free throws did PLAYER attempt in GAME?",
    "player_defensive_fouls": "How many defensive fouls did PLAYER have in GAME?",
    "player_offensive_fouls": "How many offensive fouls did PLAYER have in GAME?",
    "player_fg_percentage": "What was PLAYER's field goal percentage in GAME?",
    "player_3p_percentage": "What was PLAYER's 3-point percentage in GAME?",
    "player_starter": "Was PLAYER a starter in GAME?",
    "leading_scorer": "Who was the leading scorer in the game between TEAM and TEAM on DATE, and how many points did he score?",
    "triple_double": "Which player recorded a triple-double in the game between TEAM and TEAM on DATE, and what were his points, rebounds, and assists?",
    "player_exact_points": "Which player had X points on DATE?",
    "player_season_points": "How many total points did PLAYER score in SEASON?",
    "player_season_assists": "How many total assists did PLAYER have in SEASON?",
    "player_season_rebounds": "How many total rebounds did PLAYER have in SEASON?",
    "player_season_steals": "How many total steals did PLAYER have in SEASON?",
    "player_season_blocks": "How many total blocks did PLAYER have in SEASON?",
    "player_season_turnovers": "How many total turnovers did PLAYER have in SEASON?",
    "player_season_fg2_made": "How many total 2-point field goals did PLAYER make in SEASON?",
    "player_season_fg2_attempted": "How many total 2-point field goals did PLAYER attempt in SEASON?",
    "player_season_fg3_made": "How many total 3-point field goals did PLAYER make in SEASON?",
    "player_season_fg3_attempted": "How many total 3-point field goals did PLAYER attempt in SEASON?",
    "player_season_ft_made": "How many total free throws did PLAYER make in SEASON?",
    "player_season_ft_attempted": "How many total free throws did PLAYER attempt in SEASON?",
    "player_season_defensive_fouls": "How many total defensive fouls did PLAYER have in SEASON?",
    "player_season_offensive_fouls": "How many total offensive fouls did PLAYER have in SEASON?",
    "player_season_fg_percentage": "What was PLAYER's field goal percentage in SEASON?",
    "player_season_3p_percentage": "What was PLAYER's 3-point percentage in SEASON?"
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

def extract_season(question: str):
    patterns = [
        r'(202[0-9])[-–](202?[0-9])',
        r'(202[0-9])\s*season',
        r'season\s*(202[0-9])',
    ]
    
    for pat in patterns:
        m = re.search(pat, question, re.IGNORECASE)
        if m:
            year = int(m.group(1))
            return year
    
    return None

# ─── DATE PARSING ─────────────────────────────────────────────────────────────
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

# ─── DATE VALIDATION ──────────────────────────────────────────────────────────
def validate_date_exists(cx, date):
    result = cx.execute(text(
        "SELECT COUNT(*) as count FROM game_details WHERE DATE(game_timestamp) = :d"
    ), {"d": date}).mappings().first()
    return result["count"] > 0

# ─── CONTEXT BUILDER ──────────────────────────────────────────────────────────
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

# ─── GENERIC HANDLERS ─────────────────────────────────────────────────────────
def handle_player_game_stat(cx, date, teams, question, stat_field, stat_name):
    """Generic handler for single-game player statistics"""
    player_pattern = r'(?:did|How many|Was)\s+([A-Z][a-z]+(?:\s+[A-ZÄ][a-zÄ‡]+)+)'
    match = re.search(player_pattern, question)
    
    if match:
        full_name = match.group(1).strip()
        name_parts = full_name.split()
        fn = name_parts[0].lower()
        ln = name_parts[-1].lower()
        
        if stat_field == "rebounds":
            select_clause = "(pbs.offensive_reb + pbs.defensive_reb) as stat_value"
        else:
            select_clause = f"pbs.{stat_field} as stat_value"
        
        ps = cx.execute(text(f"""
        SELECT pbs.game_id, {select_clause}, p.first_name, p.last_name
        FROM player_box_scores pbs
        JOIN players p ON pbs.person_id=p.player_id
        JOIN game_details gd ON pbs.game_id = gd.game_id
        WHERE DATE(gd.game_timestamp) = :d
          AND LOWER(p.first_name) = :fn 
          AND LOWER(p.last_name) = :ln
        LIMIT 1
        """), {"d": date, "fn": fn, "ln": ln}).mappings().first()
        
        if ps:
            result = {
                "player_name": f"{ps['first_name']} {ps['last_name']}",
                stat_name: int(ps["stat_value"]) if ps["stat_value"] is not None else 0,
                "evidence": [{"table": "player_box_scores", "id": int(ps["game_id"])}]
            }
            return result
    
    return None

def handle_player_season_stat(cx, season, question, stat_field, stat_name):
    """Generic handler for season total player statistics"""
    player_pattern = r'(?:did|How many (?:total )?(?:points|assists|rebounds|steals|blocks|turnovers|fouls|field goals|free throws))\s+(?:did\s+)?([A-Z][a-z]+(?:\s+[A-ZÄ][a-zÄ‡]+)+)'
    match = re.search(player_pattern, question)
    
    if not match:
        return None
    
    full_name = match.group(1).strip()
    name_parts = full_name.split()
    fn = name_parts[0].lower()
    ln = name_parts[-1].lower()
    
    if stat_field == "rebounds":
        aggregate_clause = "SUM(pbs.offensive_reb + pbs.defensive_reb) as stat_value"
    else:
        aggregate_clause = f"SUM(pbs.{stat_field}) as stat_value"
    
    ps = cx.execute(text(f"""
    SELECT p.first_name, p.last_name, {aggregate_clause}
    FROM player_box_scores pbs
    JOIN players p ON pbs.person_id = p.player_id
    JOIN game_details gd ON pbs.game_id = gd.game_id
    WHERE gd.season = :season
      AND LOWER(p.first_name) = :fn 
      AND LOWER(p.last_name) = :ln
    GROUP BY p.player_id, p.first_name, p.last_name
    """), {"season": season, "fn": fn, "ln": ln}).mappings().first()
    
    if ps:
        return {
            "player_name": f"{ps['first_name']} {ps['last_name']}",
            f"total_{stat_name}": int(ps["stat_value"]) if ps["stat_value"] is not None else 0,
            "season": season,
            "evidence": [{"table": "player_box_scores", "season": season}]
        }
    
    return None

# ─── SPECIFIC HANDLERS ────────────────────────────────────────────────────────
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
    winner_name = get_team_name(cx, row["winning_team_id"])
    return {
        "winner": winner_name,
        "score": score,
        "evidence": [{"table": "game_details", "id": int(row["game_id"])}]
    }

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

def handle_player_starter(cx, date, teams, question):
    """Special handler for starter status"""
    player_pattern = r'(?:Was|Is)\s+([A-Z][a-z]+(?:\s+[A-ZÄ][a-zÄ‡]+)+)'
    match = re.search(player_pattern, question)
    
    if match:
        full_name = match.group(1).strip()
        name_parts = full_name.split()
        fn = name_parts[0].lower()
        ln = name_parts[-1].lower()
        
        ps = cx.execute(text("""
        SELECT pbs.game_id, pbs.starter, p.first_name, p.last_name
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
                "starter": bool(ps["starter"]),
                "evidence": [{"table": "player_box_scores", "id": int(ps["game_id"])}]
            }
    
    return None

def handle_player_fg_percentage(cx, date, teams, question):
    """Handler for field goal percentage in a game"""
    player_pattern = r'(?:What was|What is)\s+([A-Z][a-z]+(?:\s+[A-ZÄ][a-zÄ‡]+)+)'
    match = re.search(player_pattern, question)
    
    if match:
        full_name = match.group(1).strip()
        # Remove possessive 's if present
        full_name = full_name.replace("'s", "").strip()
        name_parts = full_name.split()
        fn = name_parts[0].lower()
        ln = name_parts[-1].lower()
        
        ps = cx.execute(text("""
        SELECT pbs.game_id, 
               (pbs.fg2_made + pbs.fg3_made) as fg_made,
               (pbs.fg2_attempted + pbs.fg3_attempted) as fg_attempted,
               p.first_name, p.last_name
        FROM player_box_scores pbs
        JOIN players p ON pbs.person_id=p.player_id
        JOIN game_details gd ON pbs.game_id = gd.game_id
        WHERE DATE(gd.game_timestamp) = :d
          AND LOWER(p.first_name) = :fn 
          AND LOWER(p.last_name) = :ln
        LIMIT 1
        """), {"d": date, "fn": fn, "ln": ln}).mappings().first()
        
        if ps and ps["fg_attempted"] > 0:
            fg_pct = (ps["fg_made"] / ps["fg_attempted"]) * 100
            return {
                "player_name": f"{ps['first_name']} {ps['last_name']}",
                "fg_percentage": round(fg_pct, 1),
                "fg_made": int(ps["fg_made"]),
                "fg_attempted": int(ps["fg_attempted"]),
                "evidence": [{"table": "player_box_scores", "id": int(ps["game_id"])}]
            }
    
    return None

def handle_player_3p_percentage(cx, date, teams, question):
    """Handler for 3-point percentage in a game"""
    player_pattern = r'(?:What was|What is)\s+([A-Z][a-z]+(?:\s+[A-ZÄ][a-zÄ‡]+)+)'
    match = re.search(player_pattern, question)
    
    if match:
        full_name = match.group(1).strip()
        # Remove possessive 's if present
        full_name = full_name.replace("'s", "").strip()
        name_parts = full_name.split()
        fn = name_parts[0].lower()
        ln = name_parts[-1].lower()
        
        ps = cx.execute(text("""
        SELECT pbs.game_id, 
               pbs.fg3_made,
               pbs.fg3_attempted,
               p.first_name, p.last_name
        FROM player_box_scores pbs
        JOIN players p ON pbs.person_id=p.player_id
        JOIN game_details gd ON pbs.game_id = gd.game_id
        WHERE DATE(gd.game_timestamp) = :d
          AND LOWER(p.first_name) = :fn 
          AND LOWER(p.last_name) = :ln
        LIMIT 1
        """), {"d": date, "fn": fn, "ln": ln}).mappings().first()
        
        if ps and ps["fg3_attempted"] > 0:
            three_pct = (ps["fg3_made"] / ps["fg3_attempted"]) * 100
            return {
                "player_name": f"{ps['first_name']} {ps['last_name']}",
                "3p_percentage": round(three_pct, 1),
                "3p_made": int(ps["fg3_made"]),
                "3p_attempted": int(ps["fg3_attempted"]),
                "evidence": [{"table": "player_box_scores", "id": int(ps["game_id"])}]
            }
    
    return None

def handle_player_season_fg_percentage(cx, season, question):
    """Handler for field goal percentage across a season"""
    player_pattern = r'(?:What was|What is)\s+([A-Z][a-z]+(?:\s+[A-ZÄ][a-zÄ‡]+)+)'
    match = re.search(player_pattern, question)
    
    if not match:
        return None
    
    full_name = match.group(1).strip()
    # Remove possessive 's if present
    full_name = full_name.replace("'s", "").strip()
    name_parts = full_name.split()
    fn = name_parts[0].lower()
    ln = name_parts[-1].lower()
    
    ps = cx.execute(text("""
    SELECT p.first_name, p.last_name,
           SUM(pbs.fg2_made + pbs.fg3_made) as total_fg_made,
           SUM(pbs.fg2_attempted + pbs.fg3_attempted) as total_fg_attempted
    FROM player_box_scores pbs
    JOIN players p ON pbs.person_id = p.player_id
    JOIN game_details gd ON pbs.game_id = gd.game_id
    WHERE gd.season = :season
      AND LOWER(p.first_name) = :fn 
      AND LOWER(p.last_name) = :ln
    GROUP BY p.player_id, p.first_name, p.last_name
    """), {"season": season, "fn": fn, "ln": ln}).mappings().first()
    
    if ps and ps["total_fg_attempted"] > 0:
        fg_pct = (ps["total_fg_made"] / ps["total_fg_attempted"]) * 100
        return {
            "player_name": f"{ps['first_name']} {ps['last_name']}",
            "fg_percentage": round(fg_pct, 1),
            "total_fg_made": int(ps["total_fg_made"]),
            "total_fg_attempted": int(ps["total_fg_attempted"]),
            "season": season,
            "evidence": [{"table": "player_box_scores", "season": season}]
        }
    
    return None

def handle_player_season_3p_percentage(cx, season, question):
    """Handler for 3-point percentage across a season"""
    player_pattern = r'(?:What was|What is)\s+([A-Z][a-z]+(?:\s+[A-ZÄ][a-zÄ‡]+)+)'
    match = re.search(player_pattern, question)
    
    if not match:
        return None
    
    full_name = match.group(1).strip()
    # Remove possessive 's if present
    full_name = full_name.replace("'s", "").strip()
    name_parts = full_name.split()
    fn = name_parts[0].lower()
    ln = name_parts[-1].lower()
    
    ps = cx.execute(text("""
    SELECT p.first_name, p.last_name,
           SUM(pbs.fg3_made) as total_3p_made,
           SUM(pbs.fg3_attempted) as total_3p_attempted
    FROM player_box_scores pbs
    JOIN players p ON pbs.person_id = p.player_id
    JOIN game_details gd ON pbs.game_id = gd.game_id
    WHERE gd.season = :season
      AND LOWER(p.first_name) = :fn 
      AND LOWER(p.last_name) = :ln
    GROUP BY p.player_id, p.first_name, p.last_name
    """), {"season": season, "fn": fn, "ln": ln}).mappings().first()
    
    if ps and ps["total_3p_attempted"] > 0:
        three_pct = (ps["total_3p_made"] / ps["total_3p_attempted"]) * 100
        return {
            "player_name": f"{ps['first_name']} {ps['last_name']}",
            "3p_percentage": round(three_pct, 1),
            "total_3p_made": int(ps["total_3p_made"]),
            "total_3p_attempted": int(ps["total_3p_attempted"]),
            "season": season,
            "evidence": [{"table": "player_box_scores", "season": season}]
        }
    
    return None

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


# ─── STAT MAPPINGS ────────────────────────────────────────────────────────────
STAT_MAPPING = {
    "player_score": ("points", "points"),
    "player_assists": ("assists", "assists"),
    "player_rebounds": ("rebounds", "rebounds"),
    "player_steals": ("steals", "steals"),
    "player_blocks": ("blocks", "blocks"),
    "player_turnovers": ("turnovers", "turnovers"),
    "player_fg2_made": ("fg2_made", "fg2_made"),
    "player_fg2_attempted": ("fg2_attempted", "fg2_attempted"),
    "player_fg3_made": ("fg3_made", "fg3_made"),
    "player_fg3_attempted": ("fg3_attempted", "fg3_attempted"),
    "player_ft_made": ("ft_made", "ft_made"),
    "player_ft_attempted": ("ft_attempted", "ft_attempted"),
    "player_defensive_fouls": ("defensive_fouls", "defensive_fouls"),
    "player_offensive_fouls": ("offensive_fouls", "offensive_fouls"),
}

SEASON_STAT_MAPPING = {
    "player_season_points": ("points", "points"),
    "player_season_assists": ("assists", "assists"),
    "player_season_rebounds": ("rebounds", "rebounds"),
    "player_season_steals": ("steals", "steals"),
    "player_season_blocks": ("blocks", "blocks"),
    "player_season_turnovers": ("turnovers", "turnovers"),
    "player_season_fg2_made": ("fg2_made", "fg2_made"),
    "player_season_fg2_attempted": ("fg2_attempted", "fg2_attempted"),
    "player_season_fg3_made": ("fg3_made", "fg3_made"),
    "player_season_fg3_attempted": ("fg3_attempted", "fg3_attempted"),
    "player_season_ft_made": ("ft_made", "ft_made"),
    "player_season_ft_attempted": ("ft_attempted", "ft_attempted"),
    "player_season_defensive_fouls": ("defensive_fouls", "defensive_fouls"),
    "player_season_offensive_fouls": ("offensive_fouls", "offensive_fouls"),
}

# Mapping for human-readable stat names
STAT_DISPLAY_NAMES = {
    "points": "points",
    "assists": "assists",
    "rebounds": "rebounds",
    "steals": "steals",
    "blocks": "blocks",
    "turnovers": "turnovers",
    "fg2_made": "2-point field goals made",
    "fg2_attempted": "2-point field goals attempted",
    "fg3_made": "3-point field goals made",
    "fg3_attempted": "3-point field goals attempted",
    "ft_made": "free throws made",
    "ft_attempted": "free throws attempted",
    "defensive_fouls": "defensive fouls",
    "offensive_fouls": "offensive fouls",
}


@app.post("/api/chat")
def answer(q: Q):
    print(f'Received question: {q.question}')
       
    if not q.question or len(q.question.strip()) == 0:
        return {"answer": "Please ask a question about NBA statistics.", "evidence": []}
       
    try:
        with eng.begin() as cx:
            qtext = q.question
            
            # Check if it's a season-based query
            season = extract_season(qtext)
            if season and ('total' in qtext.lower() or 'season' in qtext.lower() or 'percentage' in qtext.lower()):
                qvec = ollama_embed(EMBED_MODEL, qtext)
                sims = {}
                for label, templ in QUESTION_TEMPLATES.items():
                    if 'season' in label:
                        vec = ollama_embed(EMBED_MODEL, templ)
                        sims[label] = cosine_sim(qvec, vec)
                
                if sims:
                    best = max(sims, key=sims.get)
                    
                    # Handle percentage queries specially
                    if best == "player_season_fg_percentage":
                        result = handle_player_season_fg_percentage(cx, season, qtext)
                        if result:
                            result["answer"] = f"{result['player_name']} shot {result['fg_percentage']}% from the field in the {result['season']} season ({result['total_fg_made']}/{result['total_fg_attempted']})"
                            return result
                    elif best == "player_season_3p_percentage":
                        result = handle_player_season_3p_percentage(cx, season, qtext)
                        if result:
                            result["answer"] = f"{result['player_name']} shot {result['3p_percentage']}% from 3-point range in the {result['season']} season ({result['total_3p_made']}/{result['total_3p_attempted']})"
                            return result
                    elif best in SEASON_STAT_MAPPING:
                        stat_field, stat_name = SEASON_STAT_MAPPING[best]
                        result = handle_player_season_stat(cx, season, qtext, stat_field, stat_name)
                        if result:
                            # Format result for frontend
                            stat_key = f"total_{stat_name}"
                            if stat_key in result:
                                display_name = STAT_DISPLAY_NAMES.get(stat_name, stat_name)
                                result["answer"] = f"{result['player_name']} had {result[stat_key]} total {display_name} in the {result['season']} season"
                            return result
            
            # Parse date and teams for game-based queries
            date = parse_date(qtext)
            teams = extract_teams(cx, qtext)

            if not date:
                result = fallback_llm(cx, qtext)
                return result

            if not validate_date_exists(cx, date):
                return {
                    "answer": "No game on that date, please ask about a game from the 2023-24 and 2024-25 seasons, and only matchups involving at least one Western Conference team",
                    "evidence": []
                }

            # Classify by embedding similarity
            qvec = ollama_embed(EMBED_MODEL, qtext)
            sims = {}
            for label, templ in QUESTION_TEMPLATES.items():
                if 'season' not in label:
                    vec = ollama_embed(EMBED_MODEL, templ)
                    sims[label] = cosine_sim(qvec, vec)
            best = max(sims, key=sims.get)

            # Route to appropriate handler
            result = None
            if best == "team_score":
                result = handle_team_score(cx, date, teams)
            elif best == "game_winner":
                result = handle_game_winner(cx, date, teams)
            elif best == "leading_scorer":
                result = handle_leading_scorer(cx, date, teams)
            elif best == "triple_double":
                result = handle_triple_double(cx, date, teams)
            elif best == "player_exact_points":
                result = handle_player_exact_points(cx, date, teams, qtext)
            elif best == "player_starter":
                result = handle_player_starter(cx, date, teams, qtext)
            elif best == "player_fg_percentage":
                result = handle_player_fg_percentage(cx, date, teams, qtext)
            elif best == "player_3p_percentage":
                result = handle_player_3p_percentage(cx, date, teams, qtext)
            elif best in STAT_MAPPING:
                stat_field, stat_name = STAT_MAPPING[best]
                result = handle_player_game_stat(cx, date, teams, qtext, stat_field, stat_name)

            if result is None:
                result = fallback_llm(cx, qtext)

            # Format result for frontend display
            if "answer" not in result:
                if "fg_percentage" in result and "3p_percentage" not in result:
                    result["answer"] = f"{result['player_name']} shot {result['fg_percentage']}% from the field ({result['fg_made']}/{result['fg_attempted']})"
                elif "3p_percentage" in result:
                    result["answer"] = f"{result['player_name']} shot {result['3p_percentage']}% from 3-point range ({result['3p_made']}/{result['3p_attempted']})"
                elif "starter" in result:
                    starter_text = "was a starter" if result["starter"] else "was not a starter"
                    result["answer"] = f"{result['player_name']} {starter_text}"
                elif "points" in result and "rebounds" in result and "assists" in result:
                    result["answer"] = f"{result['player_name']} recorded a triple-double with {result['points']} points, {result['rebounds']} rebounds, and {result['assists']} assists"
                elif "winner" in result and "score" in result:
                    result["answer"] = f"The {result['winner']} won with a final score of {result['score']}"
                else:
                    # Generic stat formatting
                    player_name = result.get("player_name", "")
                    for stat_name, stat_value in result.items():
                        if stat_name in STAT_DISPLAY_NAMES and isinstance(stat_value, int):
                            display_name = STAT_DISPLAY_NAMES[stat_name]
                            if player_name:
                                result["answer"] = f"{player_name} had {stat_value} {display_name}"
                            else:
                                result["answer"] = f"{stat_value} {display_name}"
                            break
                    else:
                        result["answer"] = str(result)

            return result
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return {"answer": "An error occurred while processing your question.", "evidence": []}