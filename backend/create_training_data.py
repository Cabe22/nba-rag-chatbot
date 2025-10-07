import os
import json
import random
import pandas as pd
import sqlalchemy as sa
from sqlalchemy import text
from backend.config import DB_DSN

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(__file__)
TRAINING_DATA_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "part4", "training_data.json"))
EVAL_DATA_PATH = os.path.normpath(os.path.join(BASE_DIR, "..", "part4", "eval_data.json"))

def generate_training_pairs():
    """Generate at least 20 question-context pairs from game data"""
    eng = sa.create_engine(DB_DSN)
    pairs = []
    
    with eng.connect() as cx:
        # Get game details with team names
        games_query = """
        SELECT 
            gd.game_id,
            gd.game_timestamp,
            gd.season,
            ht.name as home_team,
            ht.city as home_city,
            at.name as away_team,
            at.city as away_city,
            gd.home_points,
            gd.away_points
        FROM game_details gd
        JOIN teams ht ON gd.home_team_id = ht.team_id
        JOIN teams at ON gd.away_team_id = at.team_id
        ORDER BY gd.game_timestamp DESC
        LIMIT 50
        """
        games_df = pd.read_sql(games_query, cx)
        
        # Generate question-context pairs for games
        for _, game in games_df.iterrows():
            date = pd.to_datetime(game['game_timestamp']).strftime('%Y-%m-%d')
            home = f"{game['home_city']} {game['home_team']}"
            away = f"{game['away_city']} {game['away_team']}"
            
            # Pair 1: Score question
            question = f"How many points did the {home} score against the {away} on {date}?"
            context = f"On {date}, the {home} scored {game['home_points']} points against the {away}."
            pairs.append({"question": question, "context": context, "game_id": int(game['game_id'])})
            
            # Pair 2: Winner question
            winner = home if game['home_points'] > game['away_points'] else away
            margin = abs(game['home_points'] - game['away_points'])
            question = f"Who won the game between {home} and {away} on {date}?"
            context = f"The {winner} won the game on {date} by {margin} points. Final score: {home} {game['home_points']}, {away} {game['away_points']}."
            pairs.append({"question": question, "context": context, "game_id": int(game['game_id'])})
        
        # Get player stats
        player_query = """
        SELECT 
            pbs.person_id,
            pbs.game_id,
            p.first_name,
            p.last_name,
            pbs.points,
            pbs.assists,
            (pbs.offensive_reb + pbs.defensive_reb) as rebounds,
            gd.game_timestamp,
            ht.name as home_team,
            ht.city as home_city,
            at.name as away_team,
            at.city as away_city
        FROM player_box_scores pbs
        JOIN players p ON pbs.person_id = p.player_id
        JOIN game_details gd ON pbs.game_id = gd.game_id
        JOIN teams ht ON gd.home_team_id = ht.team_id
        JOIN teams at ON gd.away_team_id = at.team_id
        WHERE pbs.points > 20
        ORDER BY pbs.points DESC
        LIMIT 30
        """
        players_df = pd.read_sql(player_query, cx)
        
        # Generate player performance pairs
        for _, player in players_df.iterrows():
            date = pd.to_datetime(player['game_timestamp']).strftime('%Y-%m-%d')
            matchup = f"{player['home_city']} {player['home_team']} vs {player['away_city']} {player['away_team']}"
            full_name = f"{player['first_name']} {player['last_name']}"
            
            # Player scoring question
            question = f"How many points did {full_name} score in the {matchup} game on {date}?"
            context = f"{full_name} scored {player['points']} points in the game between {matchup} on {date}."
            pairs.append({"question": question, "context": context, "game_id": int(player['game_id'])})
            
            # If player had significant stats, add more pairs
            if player['assists'] > 5:
                question = f"How many assists did {full_name} have against the opponent on {date}?"
                context = f"{full_name} recorded {player['assists']} assists in the {matchup} game on {date}."
                pairs.append({"question": question, "context": context, "game_id": int(player['game_id'])})
    
    # Ensure we have at least 20 pairs
    if len(pairs) < 20:
        raise ValueError(f"Only generated {len(pairs)} pairs, need at least 20")
    
    # Split into train (80%) and eval (20%)
    random.shuffle(pairs)
    split_idx = int(len(pairs) * 0.8)
    train_pairs = pairs[:split_idx]
    eval_pairs = pairs[split_idx:]
    
    return train_pairs, eval_pairs

def main():
    print("Generating training data...")
    train_pairs, eval_pairs = generate_training_pairs()
    
    # Ensure part4 directory exists
    part4_dir = os.path.normpath(os.path.join(BASE_DIR, "..", "part4"))
    os.makedirs(part4_dir, exist_ok=True)
    
    # Save training data
    with open(TRAINING_DATA_PATH, 'w') as f:
        json.dump(train_pairs, f, indent=2)
    
    with open(EVAL_DATA_PATH, 'w') as f:
        json.dump(eval_pairs, f, indent=2)
    
    print(f"Generated {len(train_pairs)} training pairs and {len(eval_pairs)} evaluation pairs")
    print(f"Files saved to {TRAINING_DATA_PATH} and {EVAL_DATA_PATH}")

if __name__ == "__main__":
    main()