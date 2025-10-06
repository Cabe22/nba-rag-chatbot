import os
import re
import json
import math
import sqlalchemy as sa
from sqlalchemy import text
from datetime import datetime
from json import JSONDecoder
from typing import List, Dict, Optional, Tuple

from backend.config import DB_DSN, EMBED_MODEL, LLM_MODEL
from backend.utils import ollama_embed, ollama_generate

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(__file__)
QUESTIONS_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "part1", "questions.json"))
ANSWERS_PATH   = os.path.normpath(os.path.join(BASE_DIR, "..", "part1", "answers.json"))

# ─── TEAM ALIASES ─────────────────────────────────────────────────────────────
def load_team_aliases(cx):
    """
    Pulls team_id, abbreviation, name, and city from the DB
    Builds an alias→team_id map for every NBA team.
    """
    rows = cx.execute(text(
        "SELECT team_id, abbreviation, name, city FROM teams"
    )).mappings().all()
    aliases = {}
    team_info = {}
    for r in rows:
        tid = r["team_id"]
        team_info[tid] = {
            "city": r["city"],
            "name": r["name"],
            "abbreviation": r["abbreviation"]
        }
        for alias in (r["abbreviation"], r["name"], r["city"]):
            if alias:
                aliases[alias.lower()] = tid
        # Common nicknames
        if r["name"].lower() == "warriors":
            aliases["dubs"] = tid
        if r["name"].lower() == "mavericks":
            aliases["mavs"] = tid
        if r["name"].lower() == "heat":
            aliases["miami"] = tid
        if r["name"].lower() == "lakers":
            aliases["la"] = tid
            aliases["lal"] = tid
    return aliases, team_info

def extract_teams(cx, question: str):
    """
    Finds all team aliases in the question in order of appearance.
    """
    q = question.lower()
    aliases, _ = load_team_aliases(cx)
    matches = [(q.find(a), tid) for a, tid in aliases.items() if q.find(a) >= 0]
    ordered = []
    for pos, tid in sorted(matches, key=lambda x: x[0]):
        if tid not in ordered:
            ordered.append(tid)
    return ordered

# ─── PLAYER NAME EXTRACTION ──────────────────────────────────────────────────
def extract_player_names(question: str) -> List[str]:
    """
    Extract potential player names from question.
    Looks for capitalized sequences that could be names.
    """
    # Pattern for capitalized names (handles names like "LeBron James", "Nikola Jokić")
    patterns = [
        r'\b([A-Z][a-zÄ-ÿ]+(?:\s+[A-Z][a-zÄ-ÿ]+)+)\b',  # Multi-word names
        r'\b([A-Z][a-zÄ-ÿ]+)\b'  # Single word names
    ]
    
    names = []
    for pattern in patterns:
        matches = re.findall(pattern, question)
        names.extend(matches)
    
    # Filter out common words that aren't names
    excluded = {'NBA', 'Team', 'Game', 'Season', 'Christmas', 'New', 'Year', 'Years', 
                'Eve', 'January', 'February', 'March', 'April', 'May', 'June', 
                'July', 'August', 'September', 'October', 'November', 'December',
                'Who', 'What', 'When', 'Where', 'How', 'Many', 'Which', 'Points',
                'Rebounds', 'Assists', 'Steals', 'Blocks'}
    
    return [name for name in names if name not in excluded]

def fuzzy_match_player(cx, name: str, teams: List[int] = None) -> Optional[Dict]:
    """
    Fuzzy match player name to database, optionally filtered by teams.
    """
    name_parts = name.split()
    if not name_parts:
        return None
    
    fn = name_parts[0].lower()
    ln = name_parts[-1].lower() if len(name_parts) > 1 else fn
    
    # Try exact match first
    query = """
    SELECT player_id, first_name, last_name, team_id
    FROM players
    WHERE LOWER(first_name) = :fn AND LOWER(last_name) = :ln
    """
    if teams:
        query += " AND team_id IN :teams"
        result = cx.execute(text(query), {"fn": fn, "ln": ln, "teams": tuple(teams)}).mappings().first()
    else:
        result = cx.execute(text(query), {"fn": fn, "ln": ln}).mappings().first()
    
    if result:
        return dict(result)
    
    # Try partial match on last name (most distinctive)
    query = """
    SELECT player_id, first_name, last_name, team_id
    FROM players
    WHERE LOWER(last_name) LIKE :ln
    LIMIT 1
    """
    if teams:
        query = query.replace("LIMIT 1", "AND team_id IN :teams LIMIT 1")
        result = cx.execute(text(query), {"ln": f"%{ln}%", "teams": tuple(teams)}).mappings().first()
    else:
        result = cx.execute(text(query), {"ln": f"%{ln}%"}).mappings().first()
    
    if result:
        return dict(result)
    
    return None

# ─── Helpers ──────────────────────────────────────────────────────────────────
def cosine_sim(a, b):
    dot = sum(x*y for x,y in zip(a,b))
    mag = math.sqrt(sum(x*x for x in a)) * math.sqrt(sum(y*y for y in b))
    return dot/mag if mag else 0.0

# ─── DATE PARSING ────────────────────────────────────────────────────────────
def parse_date(question: str):
    """
    Extracts a date from the question in mm/dd/yyyy, Month d, yyyy, or yyyy-mm-dd.
    Also handles "Christmas" and "New Year's Eve."
    """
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

# ─── SEMANTIC SEARCH ─────────────────────────────────────────────────────────
def semantic_search_games(cx, question: str, limit: int = 10) -> List[Dict]:
    """
    Use embeddings to find semantically relevant games.
    """
    qvec = ollama_embed(EMBED_MODEL, question)
    
    # Convert list to PostgreSQL vector format string
    vec_str = '[' + ','.join(map(str, qvec)) + ']'
    
    # Use raw SQL to avoid parameter binding issues with ::vector cast
    query = f"""
    SELECT game_id, game_timestamp, home_team_id, away_team_id, 
           home_points, away_points, winning_team_id,
           (embedding <=> '{vec_str}'::vector) as distance
    FROM game_details
    WHERE embedding IS NOT NULL
    ORDER BY embedding <=> '{vec_str}'::vector
    LIMIT :limit
    """
    
    results = cx.execute(text(query), {"limit": limit}).mappings().all()
    return [dict(r) for r in results]

def get_games_by_filters(cx, date=None, teams=None, limit=20) -> List[Dict]:
    """
    Get games by specific filters (date, teams).
    """
    conditions = []
    params = {"limit": limit}
    
    if date:
        conditions.append("DATE(game_timestamp) = :date")
        params["date"] = date
    
    if teams:
        conditions.append("(home_team_id IN :teams OR away_team_id IN :teams)")
        params["teams"] = tuple(teams)
    
    where_clause = " AND ".join(conditions) if conditions else "1=1"
    
    query = f"""
    SELECT game_id, game_timestamp, home_team_id, away_team_id, 
           home_points, away_points, winning_team_id
    FROM game_details
    WHERE {where_clause}
    ORDER BY game_timestamp DESC
    LIMIT :limit
    """
    
    results = cx.execute(text(query), params).mappings().all()
    return [dict(r) for r in results]

def get_player_stats(cx, game_ids: List[int] = None, date=None, player_ids: List[int] = None, 
                     limit=30) -> List[Dict]:
    """
    Get player box scores with flexible filters.
    """
    conditions = []
    params = {"limit": limit}
    
    if game_ids:
        conditions.append("pbs.game_id IN :game_ids")
        params["game_ids"] = tuple(game_ids)
    
    if date:
        conditions.append("DATE(gd.game_timestamp) = :date")
        params["date"] = date
    
    if player_ids:
        conditions.append("pbs.person_id IN :player_ids")
        params["player_ids"] = tuple(player_ids)
    
    where_clause = " AND ".join(conditions) if conditions else "1=1"
    
    query = f"""
    SELECT pbs.game_id, pbs.person_id, pbs.team_id, pbs.points, 
           pbs.offensive_reb + pbs.defensive_reb as rebounds, 
           pbs.assists, pbs.steals, pbs.blocks, pbs.turnovers,
           pbs.fg2_made + pbs.fg3_made as field_goals_made,
           pbs.fg2_attempted + pbs.fg3_attempted as field_goals_attempted,
           pbs.fg3_made, pbs.fg3_attempted,
           pbs.ft_made, pbs.ft_attempted,
           p.first_name, p.last_name,
           gd.game_timestamp
    FROM player_box_scores pbs
    JOIN players p ON pbs.person_id = p.player_id
    JOIN game_details gd ON pbs.game_id = gd.game_id
    WHERE {where_clause}
    ORDER BY pbs.points DESC
    LIMIT :limit
    """
    
    results = cx.execute(text(query), params).mappings().all()
    return [dict(r) for r in results]

# ─── CONTEXT BUILDER ─────────────────────────────────────────────────────────
def build_context(games, players=None):
    """
    Turn game_details rows + optional player_box_scores rows into a text blob.
    """
    lines = []
    for g in games:
        lines.append(
            f"Game {g['game_id']} on {g['game_timestamp']}: "
            f"Team {g['home_team_id']} vs Team {g['away_team_id']} "
            f"({g['home_points']}-{g['away_points']})"
        )
    if players:
        for p in players:
            lines.append(
                f"{p['first_name']} {p['last_name']} in game {p['game_id']}: "
                f"{p['points']} pts, {p['rebounds']} reb, {p['assists']} ast, "
                f"{p['steals']} stl, {p['blocks']} blk"
            )
    return "\n".join(lines)

# ─── ENHANCED QUESTION HANDLERS ──────────────────────────────────────────────
def handle_points_query(cx, question: str, date, teams, players_info) -> Optional[Dict]:
    """
    Handle any question about points (team or player).
    """
    # Check if it's about a specific player
    if players_info:
        for player_info in players_info:
            stats = get_player_stats(
                cx, 
                date=date, 
                player_ids=[player_info['player_id']], 
                limit=1
            )
            if stats:
                ps = stats[0]
                return {
                    "player_name": f"{ps['first_name']} {ps['last_name']}",
                    "points": int(ps["points"]),
                    "evidence": [{"table": "player_box_scores", "id": int(ps["game_id"])}]
                }
    
    # Check if it's about team score
    if teams and date:
        games = get_games_by_filters(cx, date=date, teams=teams, limit=1)
        if games:
            g = games[0]
            tid = teams[0]
            pts = g["home_points"] if tid == g["home_team_id"] else g["away_points"]
            return {
                "points": int(pts),
                "evidence": [{"table": "game_details", "id": int(g["game_id"])}]
            }
    
    return None

def handle_winner_query(cx, date, teams) -> Optional[Dict]:
    """Handle questions about game winners."""
    if not (date and teams):
        return None
    
    games = get_games_by_filters(cx, date=date, teams=teams, limit=1)
    if not games:
        return None
    
    g = games[0]
    return {
        "winner": str(g["winning_team_id"]),
        "score": f"{g['home_points']}-{g['away_points']}",
        "evidence": [{"table": "game_details", "id": int(g["game_id"])}]
    }

def handle_stat_leader_query(cx, question: str, date, teams, stat_type: str) -> Optional[Dict]:
    """
    Handle questions about stat leaders (points, rebounds, assists, steals, blocks).
    """
    if not date:
        return None
    
    # Get games for context
    if teams:
        games = get_games_by_filters(cx, date=date, teams=teams, limit=5)
    else:
        games = get_games_by_filters(cx, date=date, limit=10)
    
    if not games:
        return None
    
    game_ids = [g['game_id'] for g in games]
    players = get_player_stats(cx, game_ids=game_ids, limit=50)
    
    if not players:
        return None
    
    # Sort by requested stat
    stat_map = {
        'points': 'points',
        'rebounds': 'rebounds',
        'assists': 'assists',
        'steals': 'steals',
        'blocks': 'blocks'
    }
    
    sort_key = stat_map.get(stat_type, 'points')
    top_player = max(players, key=lambda p: p[sort_key])
    
    result = {
        "player_name": f"{top_player['first_name']} {top_player['last_name']}",
        stat_type: int(top_player[sort_key]),
        "evidence": [{"table": "player_box_scores", "id": int(top_player["game_id"])}]
    }
    
    # Add additional context if it's leading scorer
    if stat_type == 'points':
        result["points"] = int(top_player["points"])
    
    return result

def handle_triple_double_query(cx, date, teams) -> Optional[Dict]:
    """Find triple-doubles in specified games."""
    if not (date and teams):
        return None
    
    games = get_games_by_filters(cx, date=date, teams=teams, limit=5)
    if not games:
        return None
    
    game_ids = [g['game_id'] for g in games]
    players = get_player_stats(cx, game_ids=game_ids, limit=50)
    
    for p in players:
        if p['points'] >= 10 and p['rebounds'] >= 10 and p['assists'] >= 10:
            return {
                "player_name": f"{p['first_name']} {p['last_name']}",
                "points": int(p["points"]),
                "rebounds": int(p["rebounds"]),
                "assists": int(p["assists"]),
                "evidence": [{"table": "player_box_scores", "id": int(p["game_id"])}]
            }
    
    return None

def handle_specific_stat_value_query(cx, question: str, date, teams) -> Optional[Dict]:
    """
    Handle questions like "Which player had X points/rebounds/assists?"
    """
    # Extract stat value
    patterns = [
        r'(\d+)\s*(points?|rebounds?|assists?|steals?|blocks?)',
        r'(points?|rebounds?|assists?|steals?|blocks?)\s*(?:of|:)?\s*(\d+)'
    ]
    
    stat_value = None
    stat_type = None
    
    for pattern in patterns:
        m = re.search(pattern, question.lower())
        if m:
            if m.group(1).isdigit():
                stat_value = int(m.group(1))
                stat_type = m.group(2).rstrip('s')  # Remove plural
            else:
                stat_type = m.group(1).rstrip('s')
                stat_value = int(m.group(2))
            break
    
    if stat_value is None or stat_type is None:
        return None
    
    # Map stat type to column
    stat_column_map = {
        'point': 'points',
        'rebound': 'rebounds',
        'assist': 'assists',
        'steal': 'steals',
        'block': 'blocks'
    }
    
    stat_column = stat_column_map.get(stat_type, 'points')
    
    # Build query
    if teams and date:
        games = get_games_by_filters(cx, date=date, teams=teams, limit=10)
    elif date:
        games = get_games_by_filters(cx, date=date, limit=20)
    else:
        return None
    
    if not games:
        return None
    
    game_ids = [g['game_id'] for g in games]
    players = get_player_stats(cx, game_ids=game_ids, limit=100)
    
    # Find player with exact stat value
    for p in players:
        if p[stat_column] == stat_value:
            return {
                "player_name": f"{p['first_name']} {p['last_name']}",
                stat_column: int(p[stat_column]),
                "evidence": [{"table": "player_box_scores", "id": int(p["game_id"])}]
            }
    
    return None

# ─── INTELLIGENT QUERY ROUTER ────────────────────────────────────────────────
def route_and_answer(cx, question: str) -> Dict:
    """
    Main routing logic that determines question type and calls appropriate handler.
    """
    q_lower = question.lower()
    
    # Extract entities
    date = parse_date(question)
    teams = extract_teams(cx, question)
    player_names = extract_player_names(question)
    players_info = [fuzzy_match_player(cx, name, teams) for name in player_names]
    players_info = [p for p in players_info if p is not None]
    
    # Detect question type by keywords
    handlers = []
    
    # Winner/result queries
    if any(word in q_lower for word in ['won', 'winner', 'win', 'final score', 'result']):
        result = handle_winner_query(cx, date, teams)
        if result:
            return result
    
    # Triple-double queries
    if 'triple' in q_lower or 'triple-double' in q_lower:
        result = handle_triple_double_query(cx, date, teams)
        if result:
            return result
    
    # Stat leader queries
    stat_keywords = {
        'points': ['points', 'scored', 'scoring', 'leading scorer', 'top scorer', 'most points'],
        'rebounds': ['rebounds', 'rebounding', 'leading rebounder', 'most rebounds'],
        'assists': ['assists', 'assisting', 'leading in assists', 'most assists'],
        'steals': ['steals', 'stealing', 'most steals'],
        'blocks': ['blocks', 'blocking', 'most blocks']
    }
    
    for stat_type, keywords in stat_keywords.items():
        if any(kw in q_lower for kw in keywords):
            # Check if it's asking for a leader or specific value
            if any(word in q_lower for word in ['leading', 'most', 'top', 'leader', 'who']):
                result = handle_stat_leader_query(cx, question, date, teams, stat_type)
                if result:
                    return result
            elif any(word in q_lower for word in ['had', 'scored', 'recorded', 'which player']):
                result = handle_specific_stat_value_query(cx, question, date, teams)
                if result:
                    return result
            else:
                # Generic stat query
                result = handle_points_query(cx, question, date, teams, players_info)
                if result:
                    return result
    
    # If no specific handler worked, use LLM with semantic search
    return fallback_llm_with_semantic_search(cx, question, date, teams)

# ─── ENHANCED LLM FALLBACK ───────────────────────────────────────────────────
def fallback_llm_with_semantic_search(cx, question: str, date=None, teams=None) -> Dict:
    """
    Use semantic search to find relevant games, then use LLM to answer.
    """
    # Get relevant games using multiple strategies
    games = []
    
    # Strategy 1: Semantic search
    semantic_games = semantic_search_games(cx, question, limit=5)
    games.extend(semantic_games)
    
    # Strategy 2: Filter-based search if we have date/teams
    if date or teams:
        filter_games = get_games_by_filters(cx, date=date, teams=teams, limit=10)
        games.extend(filter_games)
    
    # Deduplicate games
    seen_ids = set()
    unique_games = []
    for g in games:
        if g['game_id'] not in seen_ids:
            seen_ids.add(g['game_id'])
            unique_games.append(g)
    
    if not unique_games:
        # Last resort: get recent games
        unique_games = get_games_by_filters(cx, limit=20)
    
    # Get player stats for these games
    game_ids = [g['game_id'] for g in unique_games[:10]]
    players = get_player_stats(cx, game_ids=game_ids, limit=40)
    
    # Build context
    ctx = build_context(unique_games[:10], players[:40])
    
    # Create prompt
    prompt = (
        "You are an NBA statistics expert. Answer the question using ONLY the context provided below. "
        "Return a JSON object with your answer. Include game_ids in your evidence array. "
        "Be specific and cite the exact statistics.\n\n"
        f"Context:\n{ctx}\n\n"
        f"Question: {question}\n\n"
        "Answer (as JSON):"
    )
    
    raw = ollama_generate(LLM_MODEL, prompt).strip()
    
    # Try to parse JSON
    decoder = JSONDecoder()
    try:
        # Find JSON in response
        start = raw.find('{')
        if start != -1:
            obj, _ = decoder.raw_decode(raw[start:])
            return obj
        else:
            return {"answer": raw, "evidence": []}
    except json.JSONDecodeError:
        return {"answer": raw, "evidence": []}

# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    eng = sa.create_engine(DB_DSN)
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)

    outputs = []
    with eng.begin() as cx:
        for q in questions:
            qid = q["id"]
            qtext = q["question"]
            
            print(f"\nProcessing Q{qid}: {qtext}")
            
            try:
                result = route_and_answer(cx, qtext)
                outputs.append({"id": qid, "result": result})
                print(f"Answer: {result}")
            except Exception as e:
                print(f"Error processing Q{qid}: {e}")
                import traceback
                traceback.print_exc()
                # Fallback to LLM
                result = fallback_llm_with_semantic_search(cx, qtext)
                outputs.append({"id": qid, "result": result})

    with open(ANSWERS_PATH, "w", encoding="utf-8") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Saved {len(outputs)} answers to {ANSWERS_PATH}")