"""
LILA BLACK – Player Journey Visualization Tool
Real schema (confirmed from screenshot):
  user_id   : object  (bytes-encoded player id)
  match_id  : object
  map_id    : object  ('GrandRift', 'AmbroseValley', 'Lockdown')
  x, y, z   : float32
  ts        : datetime64[ms]
  event     : object  (bytes, e.g. b'BotPosition')

Bot detection: event name starts with 'Bot'
Run: streamlit run app_lila.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import base64

st.set_page_config(
    page_title="LILA BLACK – Player Journey Visualizer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

MINIMAP_PATHS = {
    "GrandRift":     "data/player_data/minimaps/GrandRift_Minimap.png",
    "AmbroseValley": "data/player_data/minimaps/AmbroseValley_Minimap.png",
    "Lockdown":      "data/player_data/minimaps/Lockdown_Minimap.jpg",
}

EVENT_COLORS = {
    "position":    "#3498DB",
    "kill":        "#FF4444",
    "death":       "#FF8C00",
    "storm_death": "#9B59B6",
    "loot":        "#2ECC71",
    "other":       "#BDC3C7",
}
EVENT_SYMBOLS = {
    "position":    "circle",
    "kill":        "x",
    "death":       "circle-open",
    "storm_death": "diamond",
    "loot":        "star",
    "other":       "square",
}

def normalise_event(raw) -> str:
    if isinstance(raw, bytes):
        s = raw.decode("utf-8", errors="replace")
    else:
        s = str(raw)
    if s.startswith("Bot"):
        s = s[3:]
    sl = s.lower().strip()
    if "position" in sl or sl == "pos" or "move" in sl:
        return "position"
    if sl.startswith("kill"):
        return "kill"
    if "storm" in sl:
        return "storm_death"
    if "death" in sl or "die" in sl or "eliminated" in sl:
        return "death"
    if "loot" in sl or "pickup" in sl or "item" in sl:
        return "loot"
    return "other"

@st.cache_data(show_spinner="Loading telemetry data...")
def load_data(data_dir: str = "data/player_data") -> pd.DataFrame:
    files = list(Path(data_dir).rglob("*.nakama-0"))
    if not files:
        st.error(f"No .nakama-0 files found under '{data_dir}/'")
        st.stop()

    dfs = []
    for f in files:
        try:
            dfs.append(pd.read_parquet(f))
        except Exception as e:
            st.warning(f"Skipped {f.name}: {e}")

    df = pd.concat(dfs, ignore_index=True)

    # Decode bytes columns
    for col in df.select_dtypes(["object"]).columns:
        sample = df[col].dropna().head(10)
        if sample.apply(lambda v: isinstance(v, bytes)).any():
            df[col] = df[col].apply(lambda v: v.decode("utf-8", errors="replace") if isinstance(v, bytes) else v)

    # Bot detection from event name prefix
    df["is_bot"] = df["event"].astype(str).str.startswith("Bot")
    df["player_type"] = df["is_bot"].map({True: "bot", False: "human"})

    # Normalise event → category
    df["event_cat"] = df["event"].apply(normalise_event)

    # Rename to standard names
    df = df.rename(columns={"user_id": "player_id", "ts": "timestamp"})

    # Parse timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["date"]      = df["timestamp"].dt.date

    # Per-match elapsed seconds
    df["time_sec"] = df.groupby("match_id")["timestamp"].transform(
        lambda s: (s - s.min()).dt.total_seconds()
    )

    # Clean match_id display
    df["match_short"] = df["match_id"].astype(str).str[:8]

    return df

@st.cache_data(show_spinner="Computing coordinate bounds per map...")
def get_map_bounds(df: pd.DataFrame) -> dict:
    bounds = {}
    for map_id, grp in df.groupby("map_id"):
        x_range = float(grp["x"].max() - grp["x"].min()) or 1.0
        y_range = float(grp["y"].max() - grp["y"].min()) or 1.0
        pad_x = x_range * 0.04
        pad_y = y_range * 0.04
        bounds[map_id] = {
            "wx_min": float(grp["x"].min()) - pad_x,
            "wx_max": float(grp["x"].max()) + pad_x,
            "wy_min": float(grp["y"].min()) - pad_y,
            "wy_max": float(grp["y"].max()) + pad_y,
        }
    return bounds

def world_to_img(x, y, b: dict, img_w=1024, img_h=1024):
    wx_r = b["wx_max"] - b["wx_min"]
    wy_r = b["wy_max"] - b["wy_min"]
    if wx_r == 0 or wy_r == 0:
        return img_w / 2, img_h / 2
    px = (x - b["wx_min"]) / wx_r * img_w
    py = (1.0 - (y - b["wy_min"]) / wy_r) * img_h
    return float(px), float(py)

def img_to_b64(path: str):
    p = Path(path)
    if not p.exists():
        return None, None
    ext  = p.suffix.lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
    return mime, base64.b64encode(p.read_bytes()).decode()

def build_figure(df, map_id, bounds, show_paths, show_heatmap, hm_event, play_match, img_w=1024, img_h=1024):
    fig  = go.Figure()
    b    = bounds.get(map_id, {"wx_min": 0, "wx_max": 1, "wy_min": 0, "wy_max": 1})
    mime, b64 = img_to_b64(MINIMAP_PATHS.get(map_id, ""))

    if b64:
        fig.add_layout_image(
            source=f"data:{mime};base64,{b64}",
            xref="x", yref="y", x=0, y=img_h,
            sizex=img_w, sizey=img_h,
            sizing="stretch", opacity=1.0, layer="below",
        )
    else:
        fig.add_shape(type="rect", x0=0, y0=0, x1=img_w, y1=img_h, fillcolor="#2a2a2a", line_color="#555")

    df_m = df[df["map_id"] == map_id].copy()
    if df_m.empty:
        _axes(fig, img_w, img_h)
        return fig

    coords = df_m.apply(lambda r: pd.Series(world_to_img(r["x"], r["y"], b, img_w, img_h)), axis=1)
    df_m[["px", "py"]] = coords

    # Heatmap
    if show_heatmap:
        dh = df_m if hm_event == "all" else df_m[df_m["event_cat"] == hm_event]
        if not dh.empty:
            fig.add_trace(go.Histogram2dContour(
                x=dh["px"], y=dh["py"],
                colorscale="Hot", reversescale=True,
                opacity=0.55, ncontours=20, contours_showlines=False,
                name=f"Heatmap: {hm_event}", showscale=True,
                colorbar=dict(title="Density", x=1.02),
            ))

    # Paths
    if show_paths and play_match:
        paths = df_m[(df_m["match_short"] == play_match) & (df_m["event_cat"] == "position")]
        for pid, grp in paths.groupby("player_id"):
            g     = grp.sort_values("timestamp")
            human = g["player_type"].iloc[0] == "human"
            a     = 0.80 if human else 0.22
            col   = f"rgba(52,152,219,{a})" if human else f"rgba(149,165,166,{a})"
            fig.add_trace(go.Scatter(x=g["px"], y=g["py"], mode="lines",
                line=dict(color=col, width=1.5 if human else 0.7),
                showlegend=False, hoverinfo="skip"))

    # Event markers
    non_pos = df_m[df_m["event_cat"] != "position"]
    for ecat, eg in non_pos.groupby("event_cat"):
        for ptype, pg in eg.groupby("player_type"):
            alpha = 0.90 if ptype == "human" else 0.35
            size  = 9    if ptype == "human" else 5
            fig.add_trace(go.Scatter(
                x=pg["px"], y=pg["py"], mode="markers",
                marker=dict(
                    size=size,
                    color=EVENT_COLORS.get(ecat, "#BDC3C7"),
                    symbol=EVENT_SYMBOLS.get(ecat, "circle"),
                    opacity=alpha,
                    line=dict(width=0.5, color="rgba(255,255,255,0.4)"),
                ),
                name=f"{ecat} · {ptype}", legendgroup=ecat,
                hovertemplate=(
                    f"<b>{ecat.replace('_',' ').title()}</b>  [{ptype}]<br>"
                    "Player: %{customdata[0]}<br>"
                    "x=%{customdata[1]:.1f}  y=%{customdata[2]:.1f}<extra></extra>"
                ),
                customdata=np.column_stack([pg["player_id"].values, pg["x"].values, pg["y"].values]),
            ))

    _axes(fig, img_w, img_h)
    return fig

def _axes(fig, img_w, img_h):
    fig.update_layout(
        xaxis=dict(range=[0,img_w], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(range=[0,img_h], showgrid=False, zeroline=False, showticklabels=False,
                   scaleanchor="x", scaleratio=1),
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="#1a1a1a", plot_bgcolor="#1a1a1a",
        legend=dict(bgcolor="rgba(20,20,20,0.88)", font=dict(color="#eee", size=11),
                    x=0.01, y=0.99, bordercolor="#444", borderwidth=1),
        height=700,
    )

st.markdown("""<style>
body,.stApp{background:#111;color:#eee}
[data-testid="stSidebar"]{background:#1a1a1a}
h1,h2,h3,h4{color:#f0f0f0}
[data-testid="metric-container"]{background:#1e1e1e;border:1px solid #333;border-radius:8px;padding:8px 14px}
.stTabs [data-baseweb="tab"]{color:#aaa}
.stTabs [aria-selected="true"]{color:#fff;border-bottom:2px solid #3498DB}
</style>""", unsafe_allow_html=True)

def main():
    st.title("🎯  LILA BLACK — Player Journey Visualizer")
    st.caption("Level Design Intelligence Tool · LILA Games · Internal")

    df     = load_data("data/player_data")
    bounds = get_map_bounds(df)

    with st.sidebar:
        st.header("🗂  Filters")

        avail_maps = sorted(df["map_id"].dropna().unique())
        sel_map    = st.selectbox("Map", avail_maps)

        dates     = sorted(df["date"].dropna().unique())
        sel_dates = st.multiselect("Date(s)", dates, default=dates,
                                   help="Feb 14 is a partial day")

        map_matches = sorted(
            df[(df["map_id"]==sel_map) & (df["date"].isin(sel_dates))]
            ["match_short"].dropna().unique()
        )
        sel_matches = st.multiselect("Match(es)", map_matches,
                                     default=map_matches[:5],
                                     help="Select 1 match for path tracing & timeline")

        st.subheader("👤  Players")
        show_humans = st.checkbox("Humans", True)
        show_bots   = st.checkbox("Bots", False, help="Bots are ~85% of events — hide to reduce noise")

        st.subheader("🎮  Events")
        all_ecats  = sorted(df["event_cat"].dropna().unique())
        sel_events = st.multiselect("Show events", all_ecats,
                                    default=[e for e in all_ecats if e != "position"])

        st.divider()
        st.subheader("🔆  Overlays")
        show_paths   = st.checkbox("Player Paths", True)
        show_heatmap = st.checkbox("Heatmap Overlay", False)
        hm_event = "kill"
        if show_heatmap:
            hm_event = st.selectbox("Heatmap event", ["all","kill","death","storm_death","loot"])

    # Filter
    df_f = df.copy()
    if sel_dates:   df_f = df_f[df_f["date"].isin(sel_dates)]
    if sel_matches: df_f = df_f[df_f["match_short"].isin(sel_matches)]
    ptypes = (["human"] if show_humans else []) + (["bot"] if show_bots else [])
    df_f   = df_f[df_f["player_type"].isin(ptypes)]
    events_for_map = list(set(sel_events) | ({"position"} if show_paths else set()))
    df_f   = df_f[df_f["event_cat"].isin(events_for_map)]
    df_map = df_f[df_f["map_id"] == sel_map]

    # Metrics
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.metric("Events",       f"{len(df_map):,}")
    c2.metric("Players",      f"{df_map['player_id'].nunique():,}")
    c3.metric("Matches",      f"{df_map['match_short'].nunique():,}")
    c4.metric("Kills",        f"{len(df_map[df_map['event_cat']=='kill']):,}")
    c5.metric("Deaths",       f"{len(df_map[df_map['event_cat']=='death']):,}")
    c6.metric("Storm Deaths", f"{len(df_map[df_map['event_cat']=='storm_death']):,}")
    st.divider()

    tab_map, tab_tl, tab_stats, tab_raw = st.tabs(
        ["🗺  Map View","▶  Timeline Playback","📊  Stats","🔍  Raw Data"]
    )

    with tab_map:
        pm = sel_matches[0] if len(sel_matches) == 1 else None
        if len(sel_matches) > 1 and show_paths:
            st.info("Select a single match for cleaner path tracing.")
        fig = build_figure(df_f, sel_map, bounds, show_paths, show_heatmap, hm_event, pm)
        st.plotly_chart(fig, use_container_width=True)
        with st.expander("📌  Event Legend"):
            cols = st.columns(len(EVENT_COLORS))
            for i,(ec,col) in enumerate(EVENT_COLORS.items()):
                cols[i].markdown(f'<span style="color:{col};font-size:18px;">■</span>  **{ec.replace("_"," ").title()}**', unsafe_allow_html=True)
            st.markdown("**Humans** → larger, opaque  |  **Bots** → smaller, faded")

    with tab_tl:
        if not sel_matches:
            st.info("Select a match in the sidebar.")
        else:
            play_match = st.selectbox("Playback Match", sel_matches)
            dm = df_f[df_f["match_short"] == play_match].copy()
            if "time_sec" in dm.columns and not dm.empty:
                t_min, t_max = float(dm["time_sec"].min()), float(dm["time_sec"].max())
                col_sl, col_win = st.columns([3,1])
                with col_sl:
                    t_sel = st.slider(f"Match Time ({(t_max-t_min)/60:.1f} min total)",
                                      t_min, t_max, t_min, 5.0, format="%.0fs")
                with col_win:
                    window = st.number_input("Window ±s", 5, 120, 30, 5)
                ds = dm[(dm["time_sec"]>=t_sel-window)&(dm["time_sec"]<=t_sel+window)]
                st.plotly_chart(build_figure(ds,sel_map,bounds,True,False,"kill",play_match), use_container_width=True)
                kills_now = ds[ds["event_cat"]=="kill"][["player_id","player_type","x","y","time_sec"]].sort_values("time_sec")
                if not kills_now.empty:
                    st.markdown("**Kill Feed**")
                    st.dataframe(kills_now, use_container_width=True, hide_index=True)
            else:
                st.warning("No timestamp data for this match.")

    with tab_stats:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Combat Events by Map")
            kd = df[df["event_cat"].isin(["kill","death","storm_death"])]
            if not kd.empty:
                chart = kd.groupby(["map_id","event_cat"]).size().reset_index(name="count")
                st.plotly_chart(px.bar(chart,x="map_id",y="count",color="event_cat",
                    color_discrete_map=EVENT_COLORS, barmode="group",template="plotly_dark"),
                    use_container_width=True)
        with col_b:
            st.subheader("Event Volume Over Match Time")
            if "time_sec" in df_map.columns and not df_map.empty:
                tmp = df_map[df_map["event_cat"]!="position"].copy()
                tmp["bucket"] = (tmp["time_sec"]//30)*30
                tc = tmp.groupby(["bucket","event_cat"]).size().reset_index(name="count")
                st.plotly_chart(px.line(tc,x="bucket",y="count",color="event_cat",
                    color_discrete_map=EVENT_COLORS,template="plotly_dark",
                    labels={"bucket":"Elapsed seconds","count":"Events"}),
                    use_container_width=True)

        st.subheader("Human vs Bot Breakdown")
        hb = df_map.groupby(["player_type","event_cat"]).size().reset_index(name="count")
        st.plotly_chart(px.bar(hb,x="event_cat",y="count",color="player_type",
            color_discrete_map={"human":"#3498DB","bot":"#95A5A6"},
            barmode="group",template="plotly_dark"), use_container_width=True)

        st.subheader("All Raw Event Types")
        raw_events = df["event"].value_counts().reset_index()
        raw_events.columns = ["raw_event","count"]
        st.dataframe(raw_events, use_container_width=True, hide_index=True)

    with tab_raw:
        st.subheader("Filtered Data (first 500 rows)")
        show_cols = [c for c in ["player_id","player_type","map_id","event_cat","event","x","y","z","time_sec","match_short","date"] if c in df_map.columns]
        st.dataframe(df_map[show_cols].head(500), use_container_width=True, hide_index=True)
        st.caption(f"Showing 500 of {len(df_map):,} rows")

if __name__ == "__main__":
    main()
