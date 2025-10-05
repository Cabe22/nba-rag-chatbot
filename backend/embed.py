import pandas as pd
import sqlalchemy as sa
from sqlalchemy import text
from backend.config import DB_DSN, EMBED_MODEL
from backend.utils import ollama_embed

# ─── GAME DETAILS EMBEDDING ──────────────────────────────────────────────────
def row_text_game(r):
    """
    Create rich text representation of a game for embedding.
    Includes game context, teams, scores, winner, and margin.
    """
    ts = pd.to_datetime(r.game_timestamp, utc=True)
    date = ts.strftime('%Y-%m-%d')
    day_name = ts.strftime('%A')
    month_name = ts.strftime('%B')
    
    home = int(r.home_team_id)
    away = int(r.away_team_id)
    hp = int(r.home_points)
    ap = int(r.away_points)

    winner = "home" if hp > ap else "away"
    winner_id = home if hp > ap else away
    margin = abs(hp - ap)
    
    # Determine game closeness
    if margin <= 5:
        closeness = "very close game"
    elif margin <= 10:
        closeness = "close game"
    elif margin <= 20:
        closeness = "competitive game"
    else:
        closeness = "blowout"
    
    # Determine scoring level
    total_points = hp + ap
    if total_points >= 240:
        pace = "high-scoring"
    elif total_points >= 220:
        pace = "moderate-scoring"
    else:
        pace = "low-scoring"
    
    return (
        f"NBA game on {date} ({day_name}, {month_name} {ts.day}) | "
        f"home_team:{home} scored {hp} points | "
        f"away_team:{away} scored {ap} points | "
        f"winner: team {winner_id} ({winner} team) | "
        f"margin: {margin} points | "
        f"total_score: {total_points} | "
        f"{closeness} | {pace} | "
        f"season: {int(r.season)}"
    )


# ─── PLAYER BOX SCORE EMBEDDING (OPTIONAL) ───────────────────────────────────
def row_text_player(r):
    """
    Create text representation of a player's performance for embedding.
    Useful for player-specific semantic searches.
    """
    ts = pd.to_datetime(r.game_timestamp, utc=True)
    date = ts.strftime('%Y-%m-%d')
    
    name = f"{r.first_name} {r.last_name}"
    pts = int(r.points)
    reb = int(r.rebounds)
    ast = int(r.assists)
    stl = int(r.steals)
    blk = int(r.blocks)
    
    # Determine performance level
    if pts >= 30:
        scoring = "high scorer"
    elif pts >= 20:
        scoring = "good scoring"
    elif pts >= 10:
        scoring = "moderate scoring"
    else:
        scoring = "limited scoring"
    
    # Triple-double check
    triple_double = ""
    if pts >= 10 and reb >= 10 and ast >= 10:
        triple_double = "TRIPLE-DOUBLE | "
    
    # Double-double check
    double_double = ""
    doubles = sum([pts >= 10, reb >= 10, ast >= 10, stl >= 10, blk >= 10])
    if doubles >= 2 and not triple_double:
        double_double = "double-double | "
    
    return (
        f"Player: {name} | game on {date} | "
        f"{triple_double}{double_double}"
        f"points: {pts} ({scoring}) | "
        f"rebounds: {reb} | assists: {ast} | "
        f"steals: {stl} | blocks: {blk} | "
        f"team: {int(r.team_id)} | game_id: {int(r.game_id)}"
    )


def embed_game_details(cx):
    """
    Generate and store embeddings for game_details table.
    """
    print("📊 Embedding game_details...")
    
    # Ensure vector column and index exist
    cx.execute(text(
        "ALTER TABLE IF EXISTS game_details "
        "ADD COLUMN IF NOT EXISTS embedding vector(768);"
    ))
    cx.execute(text(
        "CREATE INDEX IF NOT EXISTS idx_game_details_embedding "
        "ON game_details USING hnsw (embedding vector_cosine_ops);"
    ))
    
    # Fetch all game details
    df = pd.read_sql(
        """SELECT game_id, season, game_timestamp, home_team_id, away_team_id, 
                  home_points, away_points 
           FROM game_details 
           ORDER BY game_timestamp DESC, game_id DESC""",
        cx,
    )
    
    print(f"  Processing {len(df)} games...")
    
    # Generate embeddings
    for idx, r in df.iterrows():
        if idx % 100 == 0:
            print(f"  Progress: {idx}/{len(df)}")
        
        game_text = row_text_game(r)
        vec = ollama_embed(EMBED_MODEL, game_text)
        cx.execute(
            text("UPDATE game_details SET embedding = :v WHERE game_id = :gid"),
            {"v": vec, "gid": int(r.game_id)}
        )
    
    print(f"  ✓ Embedded {len(df)} games")


def embed_player_box_scores(cx, enable=False):
    """
    OPTIONAL: Generate and store embeddings for player_box_scores.
    This significantly improves player-specific queries but requires more storage.
    
    Set enable=True to activate this feature.
    """
    if not enable:
        print("⏭️  Skipping player_box_scores embeddings (disabled)")
        print("   To enable: set enable=True in embed_player_box_scores()")
        return
    
    print("📊 Embedding player_box_scores...")
    
    # Add embedding column to player_box_scores
    cx.execute(text(
        """ALTER TABLE IF EXISTS player_box_scores 
           ADD COLUMN IF NOT EXISTS embedding vector(768);"""
    ))
    
    # Create index
    cx.execute(text(
        """CREATE INDEX IF NOT EXISTS idx_player_box_scores_embedding 
           ON player_box_scores USING hnsw (embedding vector_cosine_ops);"""
    ))
    
    # Fetch player stats with game info
    query = """
    SELECT pbs.game_id, pbs.person_id, pbs.team_id, pbs.points,
           pbs.offensive_reb + pbs.defensive_reb as rebounds,
           pbs.assists, pbs.steals, pbs.blocks,
           p.first_name, p.last_name,
           gd.game_timestamp
    FROM player_box_scores pbs
    JOIN players p ON pbs.person_id = p.player_id
    JOIN game_details gd ON pbs.game_id = gd.game_id
    ORDER BY gd.game_timestamp DESC, pbs.points DESC
    """
    
    df = pd.read_sql(query, cx)
    print(f"  Processing {len(df)} player performances...")
    
    # Generate embeddings
    for idx, r in df.iterrows():
        if idx % 500 == 0:
            print(f"  Progress: {idx}/{len(df)}")
        
        text = row_text_player(r)
        vec = ollama_embed(EMBED_MODEL, text)
        cx.execute(
            text("""UPDATE player_box_scores 
                    SET embedding = :v 
                    WHERE game_id = :gid AND person_id = :pid"""),
            {"v": vec, "gid": int(r.game_id), "pid": int(r.person_id)}
        )
    
    print(f"  ✓ Embedded {len(df)} player performances")


def main():
    print("=" * 80)
    print("🚀 STARTING EMBEDDING PROCESS")
    print("=" * 80)
    print()
    
    eng = sa.create_engine(DB_DSN)
    
    with eng.begin() as cx:
        # Ensure pgvector is available
        cx.execute(text('CREATE EXTENSION IF NOT EXISTS vector'))
        
        # Refresh collation (PostgreSQL maintenance)
        try:
            cx.execute(text('ALTER DATABASE nba REFRESH COLLATION VERSION'))
        except Exception as e:
            print(f"  ⚠️  Could not refresh collation: {e}")
        
        # Embed game details (always)
        embed_game_details(cx)
        print()
        
        # Optionally embed player box scores
        # Set enable=True to activate this feature
        embed_player_box_scores(cx, enable=False)
        print()
    
    print("=" * 80)
    print("✅ EMBEDDING PROCESS COMPLETE")
    print("=" * 80)
    print()
    print("💡 Tips:")
    print("  - Game embeddings enable semantic game search")
    print("  - To enable player embeddings: set enable=True in embed_player_box_scores()")
    print("  - Player embeddings improve player-specific queries but use more storage")
    print()


if __name__ == "__main__":
    main()