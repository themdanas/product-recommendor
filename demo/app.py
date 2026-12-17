import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.recommender import Recommender

st.set_page_config(page_title="Appliance Recommender", layout="wide")


@st.cache_resource
def load_engine():
    return Recommender(
        data_path=str(ROOT / "demo/catalog.parquet"),
        model_dir=str(ROOT / "artifacts/models"),
    )


engine = load_engine()
st.title("Appliance Recommender")
st.caption(f"Explore {len(engine.df):,} Amazon appliance products.")
limit = st.sidebar.slider("Results count", 3, 24, 9, step=3)
min_rating = st.sidebar.slider("Minimum rating", 0.0, 5.0, 3.5, step=0.5)


def show_results(products):
    matches = [p for p in products if p["average_rating"] >= min_rating][:limit]
    if not matches:
        st.info("No matches at this rating. Try lowering the minimum rating.")
    for start in range(0, len(matches), 3):
        for column, item in zip(st.columns(3), matches[start:start + 3]):
            with column.container(border=True):
                st.image(item["image_url"], width=160)
                st.text(item["title"])
                st.caption(f"{item['price']} · {item['average_rating']:.1f} stars · {item['match_percentage']} match")
                st.caption(f"ASIN {item['parent_asin']}")


search, similar = st.tabs(["Natural language search", "Similar products"])
with search:
    with st.form("query_search"):
        query = st.text_input("Describe an appliance or part", placeholder="Refrigerator water filter")
        search_clicked = st.form_submit_button("Search")
    if search_clicked and query.strip():
        show_results(engine.recommend_by_query(query, top_k=limit * 2))

with similar:
    with st.form("seed_search"):
        seed = st.text_input("Product title or ASIN", placeholder="Countertop ice maker")
        similar_clicked = st.form_submit_button("Find similar")
    if similar_clicked and seed.strip():
        show_results(engine.recommend(seed, top_k=limit * 2))
