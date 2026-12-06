import io
import os
import requests
import pandas as pd
import streamlit as st
from google import genai

st.set_page_config(page_title="AI Library Discovery", layout="wide")

CATALOG_FILE = "catalog.xlsx"
REQUIRED_COLS = [
    "id",
    "title",
    "authors",
    "year",
    "source",
    "call_number",
    "abstract",
    "url",
]

# --- Secrets Helper ---
def get_secret(key: str, default: str = "") -> str:
    if key in st.secrets:
        return str(st.secrets[key])
    return os.getenv(key, default)

# --- Sample / Fallback Dataset ---
def default_catalog_df() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "id": "CAT-101",
            "title": "Digital Libraries and Cultural Heritage Preservation",
            "authors": "R. Sharma, T. Dasaiah",
            "year": 2025,
            "source": "Local Catalog (Koha)",
            "call_number": "025.04 SHA",
            "abstract": "Metadata standards including Dublin Core and MARC21 for institutional repositories and archival preservation.",
            "url": "https://library.example.edu/record/101",
        },
        {
            "id": "IR-204",
            "title": "Bibliometric Mapping of Institutional Research Output",
            "authors": "P. Verma",
            "year": 2026,
            "source": "Institutional Repository (DSpace)",
            "call_number": "Repository / Thesis",
            "abstract": "Co-authorship network analysis and citation clustering using OpenAlex and Scopus metadata.",
            "url": "https://ir.example.edu/handle/204",
        },
    ])

# --- Cached Catalog Loader ---
@st.cache_data(ttl=600)
def load_local_catalog() -> pd.DataFrame:
    if os.path.exists(CATALOG_FILE):
        df = pd.read_excel(CATALOG_FILE)
        for col in REQUIRED_COLS:
            if col not in df.columns:
                df[col] = ""
        return df[REQUIRED_COLS].fillna("")
    return default_catalog_df()

# --- 1. Search Local Catalog / Repository ---
def search_local(df: pd.DataFrame, query: str) -> list[dict]:
    terms = [t for t in query.lower().strip().split() if len(t) > 1]
    if not terms or df.empty:
        return []
    searchable = (
        df["title"].astype(str) + " " +
        df["authors"].astype(str) + " " +
        df["abstract"].astype(str) + " " +
        df["call_number"].astype(str)
    ).str.lower()
    mask = searchable.apply(lambda text: all(t in text for t in terms))
    if not mask.any():
        mask = searchable.apply(lambda text: any(t in text for t in terms))
    return df[mask].to_dict(orient="records")

# --- 2. Search Scopus API ---
@st.cache_data(ttl=600)
def search_scopus(query: str, count: int = 6) -> list[dict]:
    api_key = get_secret("SCOPUS_API_KEY")
    if not api_key:
        return []

    inst_token = get_secret("SCOPUS_INSTTOKEN")
    url = "https://api.elsevier.com/content/search/scopus"
    headers = {
        "X-ELS-APIKey": api_key,
        "Accept": "application/json",
    }
    if inst_token:
        headers["X-ELS-Insttoken"] = inst_token

    params = {
        "query": f"TITLE-ABS-KEY({query})",
        "count": count,
        "view": "COMPLETE" if inst_token else "STANDARD",
    }

    try:
        resp = requests.get(url, headers=headers, params=params, timeout=12)
        if resp.status_code == 401 or resp.status_code == 403:
            st.warning("Scopus API authorization warning: check `SCOPUS_API_KEY` or `SCOPUS_INSTTOKEN` entitlement.")
            return []
        resp.raise_for_status()

        entries = resp.json().get("search-results", {}).get("entry", [])
        results = []
        for item in entries:
            if "error" in item:
                continue
            eid = item.get("eid", "")
            cover_date = str(item.get("prism:coverDate", ""))
            year = int(cover_date[:4]) if len(cover_date) >= 4 and cover_date[:4].isdigit() else 0
            doi = item.get("prism:doi", "")
            scopus_link = next(
                (lnk.get("@href") for lnk in item.get("link", []) if lnk.get("@ref") == "scopus"),
                f"https://doi.org/{doi}" if doi else "",
            )
            abstract_text = item.get("dc:description") or (
                f"Published in {item.get('prism:publicationName', 'Scopus Indexed Source')} • "
                f"Cited by {item.get('citedby-count', 0)}"
            )
            results.append({
                "id": eid,
                "title": item.get("dc:title") or "Untitled",
                "authors": item.get("dc:creator") or "Unknown",
                "year": year,
                "source": "Scopus (Indexed Research)",
                "call_number": f"DOI: {doi}" if doi else f"EID: {eid}",
                "abstract": abstract_text,
                "url": scopus_link,
            })
        return results
    except Exception as e:
        st.warning(f"Scopus search skipped: {e}")
        return []

# --- 3. Search OpenAlex API ---
@st.cache_data(ttl=600)
def search_openalex(query: str, per_page: int = 5) -> list[dict]:
    url = "https://api.openalex.org/works"
    params = {"search": query, "per-page": per_page}
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        results = []
        for work in resp.json().get("results", []):
            authors = ", ".join(
                a["author"]["display_name"]
                for a in work.get("authorships", [])[:3]
                if a.get("author")
            )
            results.append({
                "id": work.get("id", "").split("/")[-1],
                "title": work.get("title") or "Untitled",
                "authors": authors or "Unknown",
                "year": int(work.get("publication_year") or 0),
                "source": "OpenAlex (Open Scholarly)",
                "call_number": "Open Access" if work.get("open_access", {}).get("is_oa") else "Online Metadata",
                "abstract": f"Cited by {work.get('cited_by_count', 0)} works • Type: {work.get('type', 'article')}",
                "url": work.get("doi") or work.get("id") or "",
            })
        return results
    except Exception:
        return []

# --- 4. AI Grounded Overview ---
def summarize_results(query: str, records: list[dict]) -> str:
    api_key = get_secret("GEMINI_API_KEY")
    if not api_key:
        return "Add `GEMINI_API_KEY` in `.streamlit/secrets.toml` or **Streamlit Cloud → Secrets** to enable AI summaries."
    if not records:
        return "No matching records found to summarize."

    context_lines = [
        f"[{idx}] {r['title']} | {r['authors']} ({r['year']}) | {r['source']} | {r['abstract']}"
        for idx, r in enumerate(records[:8], start=1)
    ]
    prompt = (
        "You are an academic library discovery assistant. Summarize the key findings "
        "for the user's query using ONLY the retrieved records below. Cite sources inline as [1], [2], etc. "
        "Never invent citations or links.\n\n"
        f"User Query: {query}\n\n"
        "Retrieved Records:\n" + "\n".join(context_lines)
    )
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return response.text

# --- Sidebar Navigation & Filters ---
with st.sidebar:
    page = st.radio("Navigation", ["Discovery Search", "Admin Data Refresh"])
    st.divider()
    if page == "Discovery Search":
        st.header("Filter Results")
        all_sources = [
            "Local Catalog (Koha)",
            "Institutional Repository (DSpace)",
            "Scopus (Indexed Research)",
            "OpenAlex (Open Scholarly)",
        ]
        selected_sources = st.multiselect("Source", all_sources, default=all_sources)
        min_year = st.slider("Published From", 2000, 2026, 2018)

        st.divider()
        st.caption(
            f"Scopus API: {'Connected' if get_secret('SCOPUS_API_KEY') else 'Missing Key'} | "
            f"Gemini AI: {'Connected' if get_secret('GEMINI_API_KEY') else 'Missing Key'}"
        )

# ==========================================
# PAGE 1: PUBLIC DISCOVERY SEARCH
# ==========================================
if page == "Discovery Search":
    st.title("AI Library Discovery")
    st.caption("Unified search across Local Catalog, Institutional Repository, Scopus, and OpenAlex")

    query = st.text_input(
        "Search books, theses, and scholarly articles:",
        placeholder="e.g., bibliometric network analysis or digital preservation",
    )

    if query:
        local_df = load_local_catalog()
        combined = (
            search_local(local_df, query)
            + search_scopus(query)
            + search_openalex(query)
        )
        filtered = [
            r for r in combined
            if r["source"] in selected_sources and (int(r["year"] or 0) == 0 or int(r["year"] or 0) >= min_year)
        ]

        with st.expander("AI Research Synthesis", expanded=True):
            st.markdown(summarize_results(query, filtered))

        st.subheader(f"Results ({len(filtered)})")
        for idx, item in enumerate(filtered, start=1):
            with st.container(border=True):
                link = item["url"] if str(item["url"]).startswith("http") else "#"
                st.markdown(f"**[{idx}] [{item['title']}]({link})**")
                st.caption(f"{item['authors']} • {item['year']} • **{item['source']}** • `{item['call_number']}`")
                st.write(item["abstract"])

# ==========================================
# PAGE 2: ADMIN DATA REFRESH PANEL
# ==========================================
elif page == "Admin Data Refresh":
    st.title("Admin: Catalog & Cache Management")

    admin_pwd = get_secret("ADMIN_PASSWORD")
    if not admin_pwd:
        st.error("`ADMIN_PASSWORD` is not configured in `secrets.toml` / Streamlit Cloud Secrets.")
        st.stop()

    if "admin_authenticated" not in st.session_state:
        st.session_state.admin_authenticated = False

    if not st.session_state.admin_authenticated:
        with st.form("admin_login"):
            entered = st.text_input("Enter Admin Password", type="password")
            submitted = st.form_submit_button("Login")
            if submitted:
                if entered == admin_pwd:
                    st.session_state.admin_authenticated = True
                    st.rerun()
                else:
                    st.error("Invalid admin password.")
        st.stop()

    col_top1, col_top2 = st.columns([4, 1])
    with col_top1:
        st.success("Authenticated as Library Administrator")
    with col_top2:
        if st.button("Logout"):
            st.session_state.admin_authenticated = False
            st.rerun()

    st.subheader("1. Refresh Data Cache")
    if st.button("Force Refresh & Clear Cache", type="primary"):
        st.cache_data.clear()
        st.success("All cached catalog, Scopus, and OpenAlex results cleared.")

    st.divider()

    st.subheader("2. Upload Updated Catalog (`catalog.xlsx`)")
    buf = io.BytesIO()
    default_catalog_df().to_excel(buf, index=False)
    st.download_button(
        label="Download Sample Excel Template",
        data=buf.getvalue(),
        file_name="catalog_template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    uploaded = st.file_uploader("Upload replacement Excel file (.xlsx)", type=["xlsx"])
    if uploaded is not None:
        try:
            new_df = pd.read_excel(uploaded)
            missing = [c for c in REQUIRED_COLS if c not in new_df.columns]
            if missing:
                st.error(f"Missing required columns: {', '.join(missing)}")
            else:
                new_df[REQUIRED_COLS].to_excel(CATALOG_FILE, index=False)
                st.cache_data.clear()
                st.success(f"Uploaded {len(new_df)} records and refreshed live search index.")
                st.dataframe(new_df[REQUIRED_COLS].head(10), use_container_width=True)
        except Exception as e:
            st.error(f"Failed to read Excel file: {e}")

    st.divider()

    st.subheader("3. Current Active Catalog Preview")
    current_df = load_local_catalog()
    st.metric("Total Indexed Local Records", len(current_df))
    st.dataframe(current_df.head(20), use_container_width=True)
