"""What's in My Kitchen? - Streamlit app.   Run:  streamlit run app.py"""
from __future__ import annotations

import html
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config import APP_NAME, IMAGES_DIR, PROCESSED_CSV, TAGLINE, USER_DATA_JSON
from src.features import UserStore, suggest_substitutions
from src.preprocess import load_processed, time_bucket
from src.recommender import InvalidInputError, RecipeRecommender, clean_user_input

GREEN, CREAM, ORANGE = "#1F4D36", "#FAF5E6", "#E8742C"
EMOJI = {"Desserts": "🍰", "Drinks": "🍹", "Soups & Stews": "🍲", "Salads": "🥗", "Breakfast & Brunch": "🥞",
         "Sauces, Dips & Preserves": "🫙", "Breads & Baking": "🍞", "Appetizers & Snacks": "🧆",
         "Pasta, Rice & Grains": "🍝", "Meat & Seafood Mains": "🍗", "Vegetable & Vegetarian Dishes": "🥦"}

st.set_page_config(page_title=APP_NAME, page_icon="🍳", layout="wide")

st.markdown(f"""
<style>
.stApp {{ background:{CREAM}; }}
section[data-testid="stSidebar"] {{ background:{GREEN}; }}
section[data-testid="stSidebar"] * {{ color:#FAF5E6 !important; }}
section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] [data-baseweb="select"] * {{ color:#1F3D2B !important; }}
h1,h2,h3,h4 {{ color:{GREEN}; font-family:Georgia,serif; }}
.hero {{ background:linear-gradient(120deg,{GREEN} 0%,#2E6B4A 100%); border-radius:20px; padding:28px 34px; margin-bottom:18px; }}
.hero h1 {{ color:{CREAM}; margin:0; font-size:2.4rem; }}
.hero p {{ color:{ORANGE}; font-size:1.2rem; margin:6px 0 0 0; font-style:italic; font-weight:600; }}
.badge {{ display:inline-block; padding:2px 10px; border-radius:12px; font-size:.78rem; margin:2px 4px 2px 0;
          background:#EFE6CB; color:{GREEN}; border:1px solid #DCCFA8; }}
.badge.match {{ background:{ORANGE}; color:white; border:none; font-weight:700; }}
.badge.diet {{ background:#DDEBDD; border-color:#B9D3BA; }}
.rtitle {{ font-family:Georgia,serif; font-size:1.12rem; font-weight:700; color:{GREEN}; margin:6px 0 2px 0; min-height:2.8rem; }}
.placeholder {{ height:170px; border-radius:12px; display:flex; align-items:center; justify-content:center;
                font-size:3.4rem; background:linear-gradient(135deg,#F3D9B1,#F7C59F); }}
.miss {{ color:#A23B0C; font-size:.85rem; }}
.have {{ color:#2E7D32; font-size:.85rem; }}
.stepbox {{ background:white; border-left:8px solid {ORANGE}; border-radius:14px; padding:26px 30px;
            font-size:1.45rem; line-height:1.6; color:{GREEN}; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ background:white; border-radius:16px; }}
.stButton>button {{ border-radius:10px; }}
.stButton>button[kind="primary"] {{ background:{ORANGE}; border:none; color:white; }}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Loading recipes and building the TF-IDF model…")
def load_engine():
    df = load_processed(PROCESSED_CSV)
    return df, RecipeRecommender(df)


@st.cache_data(show_spinner=False)
def ingredient_options(_rec: RecipeRecommender) -> list[str]:
    return _rec.suggest_ingredients(2000)


if not PROCESSED_CSV.exists():
    st.markdown(f'<div class="hero"><h1>🍳 {APP_NAME}</h1><p>{TAGLINE}</p></div>', unsafe_allow_html=True)
    st.error("The recipe dataset has not been prepared yet.")
    st.markdown("""
Run these commands in the VS Code terminal, then refresh this page:
```bash
python scripts/prepare_dataset.py --download     # or place the Kaggle files in data/raw/ first
```
See **README.md** (Step 5) for details.""")
    st.stop()

df, rec = load_engine()
store = UserStore(USER_DATA_JSON)

# ----------------------------------------------------------------------------- session state
ss = st.session_state
ss.setdefault("page", "🔍 Find Recipes")
ss.setdefault("open_id", None)
ss.setdefault("cook_id", None)
ss.setdefault("cook_step", 0)
ss.setdefault("results", None)
ss.setdefault("query", [])
ss.setdefault("surprise_id", None)
NAV = ["🔍 Find Recipes", "🎲 Surprise Me", "❤️ Favourites", "📖 My Cookbook", "🛒 Shopping List",
       "📊 Insights", "ℹ️ About"]


def go(page: str):
    ss.page, ss.open_id, ss.cook_id = page, None, None


def open_recipe(rid: int):
    ss.open_id, ss.cook_id = int(rid), None


def start_cooking(rid: int):
    ss.cook_id, ss.cook_step = int(rid), 0


def toggle_fav(rid: int):
    store.toggle_favourite(rid)


def get_recipe(rid: int) -> pd.Series:
    return df.loc[df["id"] == rid].iloc[0]


def fmt_time(m) -> str:
    if pd.isna(m):
        return "Time not stated"
    m = int(m)
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def fmt_serv(s) -> str:
    return "Servings not stated" if pd.isna(s) else f"{int(s)} servings"


def image_or_placeholder(row, height_px: int = 170):
    name = row.get("image_name")
    path = IMAGES_DIR / f"{name}.jpg" if isinstance(name, str) else None
    if path is not None and path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.markdown(f'<div class="placeholder" style="height:{height_px}px">{EMOJI.get(row["category"], "🍽️")}</div>',
                    unsafe_allow_html=True)


def badges(row, show_match: bool) -> str:
    out = ""
    if show_match and "match_pct" in row:
        out += f'<span class="badge match">{int(row["match_pct"])}% match</span>'
    out += f'<span class="badge">⏱ {fmt_time(row["time_min"])}</span>'
    out += f'<span class="badge">🍽 {fmt_serv(row["servings"])}</span>'
    if row["cuisine"] != "Unspecified":
        out += f'<span class="badge">🌍 {html.escape(row["cuisine"])}</span>'
    out += f'<span class="badge">{html.escape(row["category"])}</span>'
    for t in row["diet_tags"][:3]:
        out += f'<span class="badge diet">{html.escape(t)}</span>'
    return out


def recipe_card(row, prefix: str, show_match: bool = True):
    rid = int(row["id"])
    with st.container(border=True):
        image_or_placeholder(row)
        st.markdown(f'<div class="rtitle">{html.escape(row["title"])}</div>', unsafe_allow_html=True)
        st.markdown(badges(row, show_match), unsafe_allow_html=True)
        if show_match and "missing" in row:
            st.progress(int(row["match_pct"]) / 100)
            if row["missing"]:
                shown = ", ".join(row["missing"][:5]) + (f" +{len(row['missing']) - 5} more" if len(row["missing"]) > 5 else "")
                st.markdown(f'<div class="miss">🛍 Missing ({len(row["missing"])}): {html.escape(shown)}</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown('<div class="have">✅ You have everything!</div>', unsafe_allow_html=True)
        c1, c2 = st.columns([3, 1])
        c1.button("View recipe", key=f"{prefix}_open_{rid}", type="primary", use_container_width=True,
                  on_click=open_recipe, args=(rid,))
        c2.button("❤️" if store.is_favourite(rid) else "🤍", key=f"{prefix}_fav_{rid}",
                  on_click=toggle_fav, args=(rid,), help="Favourite")


def card_grid(frame: pd.DataFrame, prefix: str, show_match: bool = True, cols: int = 3):
    rows = [r for _, r in frame.iterrows()]
    for start in range(0, len(rows), cols):
        columns = st.columns(cols)
        for col, row in zip(columns, rows[start:start + cols]):
            with col:
                recipe_card(row, f"{prefix}{start}", show_match)


# ----------------------------------------------------------------------------- recipe detail
def recipe_detail(rid: int):
    row = get_recipe(rid)
    q = ss.query
    matched, missing = [], []
    if q:
        terms, _, _ = rec.resolve_terms(q)
        cov = rec.covered_vocab(terms) if terms else None
        if cov is not None:
            for p in row["main_ingredients"]:
                (matched if cov[rec._pos[p]] > 0 else missing).append(p)

    st.button("← Back", on_click=lambda: setattr(ss, "open_id", None))
    left, right = st.columns([1, 1.6])
    with left:
        image_or_placeholder(row, 300)
    with right:
        st.markdown(f"## {html.escape(row['title'])}")
        st.markdown(badges(row, False), unsafe_allow_html=True)
        if q:
            pct = round(100 * len(matched) / max(1, len(matched) + len(missing)))
            st.markdown(f"**Your ingredient match: {pct}%**")
            st.progress(pct / 100)
        b1, b2, b3, b4 = st.columns(4)
        b1.button("❤️ Unfavourite" if store.is_favourite(rid) else "🤍 Favourite", on_click=toggle_fav, args=(rid,),
                  use_container_width=True)
        b2.button("👩‍🍳 Cooking mode", on_click=start_cooking, args=(rid,), type="primary", use_container_width=True)
        if q and missing and b3.button("🛒 Add missing to list", use_container_width=True):
            n = store.add_to_shopping(missing, row["title"])
            st.toast(f"Added {n} item(s) to your shopping list")
        if not store.in_cookbook(rid) and b4.button("📖 Save to cookbook", use_container_width=True):
            store.add_to_cookbook(rid)
            st.toast("Saved to your cookbook")
            st.rerun()

    t1, t2, t3, t4 = st.tabs(["🧂 Ingredients", "📝 Instructions", "🔄 Substitutions", "✨ Similar recipes"])
    with t1:
        st.caption("Original ingredient lines from the dataset:")
        for raw_line in row["ingredients_raw"]:
            st.markdown(f"- {html.escape(str(raw_line))}")
        if q:
            st.markdown(f"**✅ You have:** {', '.join(matched) or '—'}")
            st.markdown(f"**🛍 Missing:** {', '.join(missing) or 'nothing!'}")
    with t2:
        for i, s in enumerate(row["steps"], 1):
            st.markdown(f"**Step {i}.** {s}")
        st.caption("Time is estimated from minutes/hours written in the instructions and may include resting time.")
    with t3:
        subs = suggest_substitutions(missing if missing else row["main_ingredients"])
        if not subs:
            st.info("No built-in substitution ideas for these ingredients.")
        for item, options in subs:
            st.markdown(f"**{item.title()}** → " + " · ".join(options))
        st.caption("Substitution tips are general cooking knowledge, not taken from the recipe dataset.")
    with t4:
        card_grid(rec.similar_recipes(rid, 3), f"sim{rid}", show_match=False)

    with st.expander("📖 Cookbook notes"):
        if store.in_cookbook(rid):
            entry = store.data["cookbook"][str(rid)]
            note = st.text_area("My note", entry["note"], key=f"note{rid}")
            rating = st.slider("My rating", 0, 5, entry["rating"], key=f"rate{rid}")
            if st.button("Save note", key=f"savenote{rid}"):
                store.add_to_cookbook(rid, note, rating, entry["tags"])
                st.toast("Saved")
        else:
            st.write("Save this recipe to your cookbook to add notes and a rating.")


# ----------------------------------------------------------------------------- cooking mode
def cooking_mode(rid: int):
    row = get_recipe(rid)
    steps = row["steps"] or ["No instructions available."]
    n, i = len(steps), min(ss.cook_step, len(steps) - 1)
    st.markdown(f"## 👩‍🍳 Cooking: {html.escape(row['title'])}")
    st.progress((i + 1) / n, text=f"Step {i + 1} of {n}")
    st.markdown(f'<div class="stepbox">{html.escape(steps[i])}</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.button("⬅ Previous", disabled=i == 0, use_container_width=True,
              on_click=lambda: ss.__setitem__("cook_step", i - 1))
    c2.button("✖ Exit", use_container_width=True, on_click=lambda: ss.__setitem__("cook_id", None))
    c3.button("Next ➡" if i < n - 1 else "🎉 Done", type="primary", use_container_width=True,
              on_click=lambda: ss.__setitem__("cook_step", min(i + 1, n - 1)) if i < n - 1
              else ss.__setitem__("cook_id", None))
    with st.expander("🧂 Ingredients checklist"):
        for j, line in enumerate(row["ingredients_raw"]):
            st.checkbox(str(line), key=f"chk{rid}_{j}")


# ----------------------------------------------------------------------------- pages
def page_find():
    st.markdown("### What do you have in your kitchen?")
    options = ingredient_options(rec)
    c1, c2 = st.columns([3, 2])
    picked = c1.multiselect("Search and select ingredients", options, placeholder="Type to search: tomato, rice, paneer…")
    typed = c2.text_input("…or type your own (comma separated)", placeholder="e.g. chicken, ginger, spinach")
    with st.expander("⚙️ Filters", expanded=False):
        f1, f2, f3 = st.columns(3)
        cuisines = f1.multiselect("Cuisine (inferred)", sorted(c for c in df["cuisine"].unique() if c != "Unspecified"))
        diets = f2.multiselect("Dietary needs", ["vegetarian", "vegan", "gluten-free", "dairy-free", "nut-free"])
        cats = f3.multiselect("Category", sorted(df["category"].unique()))
        g1, g2, g3, g4 = st.columns(4)
        max_time = g1.slider("Max time (min)", 10, 480, 480, step=10)
        min_match = g2.slider("Minimum match %", 0, 100, 0, step=10)
        top_n = g3.slider("Number of results", 3, 30, 9, step=3)
        staples = g4.checkbox("I have salt, pepper, water & cooking oil", value=True)
        unknown_t = st.checkbox("Include recipes with no stated time", value=True)
        st.caption("Dietary and cuisine labels are automatic keyword rules – always check ingredient labels for allergies.")

    if st.button("🔎 Find recipes", type="primary"):
        try:
            items = list(picked) + ([typed] if typed.strip() else [])
            res = rec.recommend(items, top_n=top_n, cuisines=cuisines or None, diets=diets or None,
                                categories=cats or None, max_time=None if max_time >= 480 else max_time,
                                include_unknown_time=unknown_t, min_match=min_match / 100, assume_staples=staples)
            ss.results, ss.query = res, res.attrs.get("query_terms", [])
            _, corr, _ = rec.resolve_terms(clean_user_input(items))
            ss.corrections = corr
        except InvalidInputError as e:
            ss.results = None
            st.warning(f"⚠️ {e}")
    res = ss.results
    if res is not None:
        if ss.query:
            st.markdown("**Understood as:** " + " ".join(f'<span class="badge">{html.escape(t)}</span>' for t in ss.query),
                        unsafe_allow_html=True)
        if ss.get("corrections"):
            st.info("Typo fixed: " + ", ".join(f"{a} → {b}" for a, b in ss.corrections.items()))
        unknown = res.attrs.get("unknown_terms", [])
        if unknown:
            st.warning("Not found in the dataset (ignored): " + ", ".join(unknown))
        if len(res) == 0:
            st.info("No recipes match. Try fewer filters, a lower minimum match, or more ingredients.")
        else:
            st.success(f"Top {len(res)} recipes for you")
            card_grid(res, "res")


def page_surprise():
    st.markdown("### 🎲 Surprise me!")
    c1, c2 = st.columns(2)
    diets = c1.multiselect("Dietary needs", ["vegetarian", "vegan", "gluten-free", "dairy-free", "nut-free"], key="sd")
    use_q = c2.checkbox("Prefer recipes using my last ingredients", value=bool(ss.query), disabled=not ss.query)
    if st.button("🎲 Pick a random recipe", type="primary"):
        pick = rec.surprise(ss.query if use_q else None, diets=diets or None)
        ss.surprise_id = None if pick is None else int(pick["id"])
        if pick is None:
            st.info("No recipe matched those filters.")
    if ss.surprise_id is not None:
        row = get_recipe(ss.surprise_id)
        recipe_card(row, "sur", show_match=False)


def page_favourites():
    st.markdown("### ❤️ Your favourite recipes")
    ids = store.data["favourites"]
    if not ids:
        st.info("Nothing here yet. Tap 🤍 on any recipe card.")
        return
    card_grid(df[df["id"].isin(ids)], "fav", show_match=False)


def page_cookbook():
    st.markdown("### 📖 My personal cookbook")
    book = store.data["cookbook"]
    if not book:
        st.info("Open a recipe and choose “Save to cookbook”. You can add notes and ratings there.")
        return
    for sid, entry in book.items():
        row = get_recipe(int(sid))
        with st.container(border=True):
            a, b = st.columns([1, 3])
            with a:
                image_or_placeholder(row, 120)
            with b:
                st.markdown(f"**{html.escape(row['title'])}**  ·  {'⭐' * entry['rating'] or 'not rated'}")
                if entry["note"]:
                    st.write(entry["note"])
                st.caption(f"Added {entry['added']}")
                b1, b2 = st.columns(2)
                b1.button("Open", key=f"cb_open_{sid}", on_click=open_recipe, args=(int(sid),))
                b2.button("Remove", key=f"cb_rm_{sid}", on_click=store.remove_from_cookbook, args=(int(sid),))


def page_shopping():
    st.markdown("### 🛒 Shopping list")
    items = store.data["shopping"]
    if not items:
        st.info("Empty. Open a recipe and press “Add missing to list”.")
        return
    for i, it in enumerate(items):
        checked = st.checkbox(f"{it['item']}" + (f"  — _{it['recipe']}_" if it["recipe"] else ""),
                              value=it["done"], key=f"shop{i}")
        if checked != it["done"]:
            store.set_shopping_done(i, checked)
            st.rerun()
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇ Download list (.txt)", store.shopping_as_text(), "shopping_list.txt")
    c2.button("Remove ticked", on_click=store.clear_shopping, args=(True,))
    c3.button("Clear all", on_click=store.clear_shopping)


@st.cache_data(show_spinner=False)
def compute_stats(_df: pd.DataFrame):
    ing = Counter(p for L in _df["main_ingredients"] for p in L)
    top = [p for p, _ in ing.most_common(15)]
    co = Counter()
    for L in _df["main_ingredients"]:
        for a, b in combinations(sorted(set(L) & set(top)), 2):
            co[(a, b)] += 1
    mat = pd.DataFrame(0, index=top, columns=top)
    for (a, b), n in co.items():
        mat.loc[a, b] = mat.loc[b, a] = n
    return ing, mat


def page_insights():
    st.markdown("### 📊 Dataset insights")
    ing, co = compute_stats(df)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recipes", f"{len(df):,}")
    k2.metric("Unique ingredients", f"{len(ing):,}")
    k3.metric("Avg ingredients / recipe", f"{df['n_ingredients'].mean():.1f}")
    k4.metric("Recipes with stated time", f"{100 * df['time_min'].notna().mean():.0f}%")
    seq = [GREEN, ORANGE, "#6FA287", "#F4A261", "#A7C4B5", "#C97B3A"]
    n_top = st.slider("How many top ingredients?", 10, 40, 20)
    top = pd.DataFrame(ing.most_common(n_top), columns=["ingredient", "recipes"]).iloc[::-1]
    fig = px.bar(top, x="recipes", y="ingredient", orientation="h", title="Most popular ingredients",
                 color_discrete_sequence=[GREEN])
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    cui = df["cuisine"].value_counts().reset_index()
    cui.columns = ["cuisine", "recipes"]
    hide = st.checkbox("Hide 'Unspecified' cuisine", value=True)
    cui_plot = cui[cui["cuisine"] != "Unspecified"] if hide else cui
    c1.plotly_chart(px.bar(cui_plot, x="cuisine", y="recipes", title="Recipes by cuisine (inferred by keyword rules)",
                           color_discrete_sequence=[ORANGE]), use_container_width=True)
    cat = df["category"].value_counts().reset_index()
    cat.columns = ["category", "recipes"]
    c2.plotly_chart(px.pie(cat, names="category", values="recipes", hole=0.45, title="Recipe categories",
                           color_discrete_sequence=seq * 3), use_container_width=True)

    c3, c4 = st.columns(2)
    t = df["time_min"].dropna().clip(upper=240)
    c3.plotly_chart(px.histogram(t, nbins=40, title="Cooking time mentioned in instructions (minutes, capped at 240)",
                                 color_discrete_sequence=[GREEN], labels={"value": "minutes"}), use_container_width=True)
    c4.plotly_chart(px.histogram(df, x="n_ingredients", nbins=25, title="Main ingredients per recipe",
                                 color_discrete_sequence=[ORANGE]), use_container_width=True)

    diet_counts = Counter(t for L in df["diet_tags"] for t in L)
    dd = pd.DataFrame({"diet": list(diet_counts), "share %": [100 * v / len(df) for v in diet_counts.values()]})
    c5, c6 = st.columns(2)
    c5.plotly_chart(px.bar(dd, x="diet", y="share %", title="Dietary tags (heuristic) – % of recipes",
                           color_discrete_sequence=[GREEN]), use_container_width=True)
    buckets = df["time_min"].map(time_bucket).value_counts().reset_index()
    buckets.columns = ["time", "recipes"]
    c6.plotly_chart(px.bar(buckets, x="time", y="recipes", title="Quick vs long recipes",
                           color_discrete_sequence=[ORANGE]), use_container_width=True)

    st.plotly_chart(px.imshow(co, color_continuous_scale=["#FAF5E6", ORANGE, GREEN],
                              title="Which top ingredients appear together? (number of recipes)"),
                    use_container_width=True)
    pick = st.selectbox("Top ingredients of one cuisine", sorted(c for c in df["cuisine"].unique() if c != "Unspecified"))
    sub = Counter(p for L in df.loc[df["cuisine"] == pick, "main_ingredients"] for p in L).most_common(12)
    st.plotly_chart(px.bar(pd.DataFrame(sub, columns=["ingredient", "recipes"]), x="ingredient", y="recipes",
                           title=f"Popular ingredients in {pick} recipes", color_discrete_sequence=[GREEN]),
                    use_container_width=True)


def page_about():
    st.markdown("### ℹ️ About this project")
    st.markdown(f"""
**{APP_NAME}** is a *content-based recommender system*. It is **not generative AI** – it never invents recipes;
it only ranks real recipes from the dataset.

**How it works:** every recipe's ingredient list becomes a TF-IDF vector → your ingredients become a vector →
cosine similarity finds the closest recipes → the final score also rewards recipes whose ingredients you already own.

**Dataset:** *Food Ingredients and Recipe Dataset with Images* (Kaggle, originally from Epicurious), {len(df):,} cleaned
recipes. Check the licence on the Kaggle page (the Hugging Face mirror states CC BY-SA 3.0) and give attribution.

**Honest limitations:** cuisine, category, diet tags, time and servings are *derived* from text with simple rules.
Servings are only shown when the recipe text states them; time is the sum of minutes mentioned in the instructions.
Not medical or allergy advice.""")


# ----------------------------------------------------------------------------- layout
with st.sidebar:
    st.markdown(f"## 🍳 {APP_NAME}")
    st.caption(TAGLINE)
    st.radio("Menu", NAV, key="page", label_visibility="collapsed",
             on_change=lambda: (ss.__setitem__("open_id", None), ss.__setitem__("cook_id", None)))
    st.markdown("---")
    st.caption(f"📚 {len(df):,} recipes · ❤️ {len(store.data['favourites'])} favourites · "
               f"🛒 {sum(not x['done'] for x in store.data['shopping'])} to buy")

st.markdown(f'<div class="hero"><h1>🍳 {APP_NAME}</h1><p>{TAGLINE}</p></div>', unsafe_allow_html=True)

if ss.cook_id is not None:
    cooking_mode(ss.cook_id)
elif ss.open_id is not None:
    recipe_detail(ss.open_id)
else:
    {"🔍 Find Recipes": page_find, "🎲 Surprise Me": page_surprise, "❤️ Favourites": page_favourites,
     "📖 My Cookbook": page_cookbook, "🛒 Shopping List": page_shopping, "📊 Insights": page_insights,
     "ℹ️ About": page_about}[ss.page]()
