
import streamlit as st
import pickle
import os
import requests
from dotenv import load_dotenv
from datetime import datetime

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="NewsVerify AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()
API_KEY = os.getenv("GOOGLE_FACTCHECK_API_KEY")

# ---------------- SESSION STATE ----------------

if "history" not in st.session_state:
    st.session_state.history = []

if "analysis" not in st.session_state:
    st.session_state.analysis = None

if "fact_checks" not in st.session_state:
    st.session_state.fact_checks = None

# ---------------- CUSTOM CSS ----------------


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7FB;
}

/* Main content text */
.stApp p,
.stApp label,
.stApp li {
    color: #24364B;
}

/* Main headings */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #14243B !important;
    font-weight: 750;
}

/* Subtitle */
.subtitle {
    color: #52657D !important;
    font-size: 16px;
    line-height: 1.7;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #101C32;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #F1F5F9 !important;
}

/* Sidebar navigation */
[data-testid="stSidebar"] [role="radiogroup"] label {
    background-color: #1C2B45;
    border-radius: 9px;
    padding: 10px;
    margin-bottom: 7px;
}

/* Cards */
.metric-card {
    background: #FFFFFF;
    padding: 24px;
    border-radius: 14px;
    border: 1px solid #DCE5EF;
    box-shadow: 0 4px 14px rgba(20,36,59,0.06);
}

.metric-label {
    color: #52657D !important;
    font-size: 13px;
    font-weight: 700;
}

.metric-value {
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

/* Section headings */
.section-heading {
    color: #14243B !important;
    font-size: 23px;
    font-weight: 750;
}

/* Buttons */
div.stButton > button {
    background-color: #1769AA;
    color: white !important;
    border-radius: 9px;
    border: none;
    height: 46px;
    font-weight: 700;
}

div.stButton > button:hover {
    background-color: #12558B;
    color: white !important;
}

/* Alerts */
[data-testid="stAlert"] p {
    color: inherit !important;
}

/* Footer */
.footer-text {
    color: #64748B !important;
    text-align: center;
    font-size: 13px;
}

/* Spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

model_path = os.path.join(
    os.path.dirname(__file__),
    "model.pkl"
)

try:
    with open(model_path, "rb") as f:
        model, vectorizer = pickle.load(f)

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# ---------------- FACT CHECK FUNCTION ----------------

def search_fact_checks(query):

    if not API_KEY:
        return {
            "error": "API key missing. Check your .env file."
        }

    url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

    params = {
        "query": query[:500],
        "key": API_KEY,
        "languageCode": "en",
        "pageSize": 5
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=20
        )

        if response.status_code != 200:
            return {
                "error": f"Google API error: {response.status_code}",
                "details": response.text[:500]
            }

        return response.json()

    except requests.exceptions.RequestException as e:
        return {"error": str(e)}

# ---------------- SIDEBAR NAVIGATION ----------------

with st.sidebar:

    st.markdown("## 🛡️ NewsVerify AI")
    st.caption("NEWS INTELLIGENCE PLATFORM")

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Select Page",
        [
            "🏠 Home",
            "🔍 News Analysis",
            "🌐 Fact Verification",
            "📊 Model Insights",
            "ℹ️ About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Project Information")

    st.caption(
        "AI-based news analysis platform using "
        "Machine Learning and Google Fact Check API."
    )

    st.divider()

    st.caption("Developed by Saloni")
    st.caption("B.Tech CSE | 2027")

# ---------------- HEADER FUNCTION ----------------

def show_header(title, subtitle):

    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )

    st.write("")

# ---------------- HOME PAGE ----------------

if page == "🏠 Home":

    show_header(
        "Welcome to NewsVerify AI 🛡️",
        "An intelligent platform to analyze news and explore fact-check sources."
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">TOTAL ANALYSES</div>
            <div class="metric-value" style="color:#1769AA">
                {}
            </div>
        </div>
        """.format(len(st.session_state.history)),
        unsafe_allow_html=True)

    with col2:
        fake_count = sum(
            1 for x in st.session_state.history
            if x["prediction"] == "Fake"
        )

        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">FAKE PREDICTIONS</div>
            <div class="metric-value" style="color:#DC5555">
                {}
            </div>
        </div>
        """.format(fake_count),
        unsafe_allow_html=True)

    with col3:
        real_count = sum(
            1 for x in st.session_state.history
            if x["prediction"] == "Real"
        )

        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">REAL PREDICTIONS</div>
            <div class="metric-value" style="color:#15966A">
                {}
            </div>
        </div>
        """.format(real_count),
        unsafe_allow_html=True)

    st.write("")
    st.markdown("### What can you do with NewsVerify AI?")

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("### 🔍 News Analysis")
            st.write(
                "Analyze a news headline or article using "
                "a Machine Learning classification model."
            )

    with col2:
        with st.container(border=True):
            st.markdown("### 🌐 Fact Verification")
            st.write(
                "Search available fact-check reviews "
                "from Google Fact Check sources."
            )

    st.info(
        "Start by selecting News Analysis from the sidebar."
    )

# ---------------- NEWS ANALYSIS PAGE ----------------

elif page == "🔍 News Analysis":

    show_header(
        "News Analysis Dashboard",
        "Analyze news credibility using Machine Learning."
    )

    with st.container(border=True):

        st.markdown("### 🔎 Enter News Details")

        headline = st.text_input(
            "News Headline",
            placeholder="Enter news headline here..."
        )

        news = st.text_area(
            "News Article",
            placeholder="Paste the complete news article here...",
            height=190
        )

        analyze = st.button(
            "🔍 Analyze & Verify News",
            use_container_width=True
        )

    if analyze:

        if not headline.strip() and not news.strip():

            st.warning(
                "Please enter a headline or news article."
            )

        else:

            combined_news = (
                headline + " " + news
            ).strip()

            with st.spinner("Analyzing news..."):

                news_vector = vectorizer.transform(
                    [combined_news]
                )

                prediction = model.predict(
                    news_vector
                )[0]

                probabilities = model.predict_proba(
                    news_vector
                )[0]

                fake_index = list(model.classes_).index(0)
                real_index = list(model.classes_).index(1)

                fake_percent = probabilities[fake_index] * 100
                real_percent = probabilities[real_index] * 100

                result = {
                    "headline": headline or combined_news[:65],
                    "prediction": "Fake" if prediction == 0 else "Real",
                    "fake_percent": fake_percent,
                    "real_percent": real_percent
                }

                st.session_state.analysis = result

                st.session_state.history.insert(0, {
                    "headline": result["headline"],
                    "prediction": result["prediction"],
                    "time": datetime.now().strftime(
                        "%d-%m-%Y %H:%M"
                    )
                })

                st.session_state.history = (
                    st.session_state.history[:10]
                )

                search_query = (
                    headline.strip()
                    if headline.strip()
                    else news.strip()[:300]
                )

                st.session_state.fact_checks = search_fact_checks(
                    search_query
                )

    # DISPLAY SAVED ANALYSIS

    result = st.session_state.analysis

    if result:

        st.write("")
        st.markdown("### 📊 Machine Learning Results")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">FAKE PROBABILITY</div>
                <div class="metric-value" style="color:#DC5555">
                    {result["fake_percent"]:.2f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">REAL PROBABILITY</div>
                <div class="metric-value" style="color:#15966A">
                    {result["real_percent"]:.2f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        if result["prediction"] == "Fake":
            st.error("ML RESULT: FAKE NEWS")
        else:
            st.success("ML RESULT: REAL NEWS")

        st.caption(
            "These are model predictions based on dataset patterns, "
            "not confirmed truth scores."
        )

        st.info(
            "To view available fact-check results, "
            "open Fact Verification from the sidebar."
        )

# ---------------- FACT VERIFICATION PAGE ----------------

elif page == "🌐 Fact Verification":

    show_header(
        "Internet Fact Verification",
        "Explore available fact-check reviews for your analyzed news."
    )

    result = st.session_state.fact_checks

    if result is None:

        st.info(
            "No news analysis available. First analyze news "
            "from the News Analysis page."
        )

    elif "error" in result:

        st.error(result["error"])

        if "details" in result:
            st.code(result["details"])

    else:

        claims = result.get("claims", [])

        if not claims:

            st.warning(
                "No matching fact-check found. "
                "This does not mean the news is true."
            )

        else:

            st.success(
                f"{len(claims)} matching fact-check result(s) found."
            )

            for i, claim in enumerate(claims, start=1):

                with st.container(border=True):

                    st.markdown(f"### Fact Check {i}")

                    st.write(
                        "**Claim:**",
                        claim.get("text", "Not available")
                    )

                    reviews = claim.get("claimReview", [])

                    if not reviews:
                        st.info("No review details available.")

                    for review in reviews:

                        publisher = review.get("publisher", {})

                        st.write(
                            "**Publisher:**",
                            publisher.get("name", "Not available")
                        )

                        st.write(
                            "**Rating:**",
                            review.get(
                                "textualRating",
                                "Not available"
                            )
                        )

                        st.write(
                            "**Review date:**",
                            review.get(
                                "reviewDate",
                                "Not available"
                            )
                        )

                        review_url = review.get("url")

                        if review_url:
                            st.link_button(
                                "Read Original Fact Check ↗",
                                review_url
                            )

# ---------------- MODEL INSIGHTS PAGE ----------------

elif page == "📊 Model Insights":

    show_header(
        "Model Insights",
        "Technical information about the Machine Learning model."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Model Algorithm",
            "Logistic Regression"
        )

    with col2:
        st.metric(
            "Feature Extraction",
            "TF-IDF"
        )

    st.write("")

    with st.container(border=True):

        st.markdown("### ⚙️ Model Information")

        st.write("**Algorithm:** Logistic Regression")
        st.write("**Vectorization:** TF-IDF")
        st.write("**N-grams:** Unigrams and Bigrams")
        st.write("**Dataset:** ISOT Fake News Dataset")
        st.write("**Classes:** Fake News (0), Real News (1)")
        st.write(
            f"**Vocabulary Features:** {len(vectorizer.vocabulary_):,}"
        )

    st.warning(
        "Model predictions depend on patterns learned from the "
        "training dataset. They do not independently establish "
        "whether a news claim is factually true."
    )

# ---------------- ABOUT PROJECT PAGE ----------------

elif page == "ℹ️ About Project":

    show_header(
        "About NewsVerify AI",
        "Understanding the project, technology and its purpose."
    )

    with st.container(border=True):

        st.markdown("### 🛡️ Project Overview")

        st.write(
            "NewsVerify AI is a Fake News Detection and "
            "Fact Verification project. It combines a "
            "Machine Learning classifier with available "
            "Google Fact Check results."
        )

        st.markdown("### 💻 Technologies Used")

        st.write(
            "- Python\n"
            "- Streamlit\n"
            "- Pandas\n"
            "- Scikit-learn\n"
            "- TF-IDF Vectorizer\n"
            "- Logistic Regression\n"
            "- Google Fact Check Tools API"
        )

        st.markdown("### 👩‍💻 Developer")

        st.write("**Name:** Saloni")
        st.write("**Course:** B.Tech Computer Science")
        st.write("**Batch:** 2023–2027")

# ---------------- RECENT HISTORY ----------------

st.divider()

with st.expander("📋 Recent News Analysis History"):

    if st.session_state.history:

        for item in st.session_state.history:

            st.write(
                f"**{item['headline']}** | "
                f"{item['prediction']} | {item['time']}"
            )

    else:
        st.info("No analysis history yet.")

# ---------------- FOOTER ----------------

st.divider()

st.markdown("""
<div style="text-align:center; color:#64748B; font-size:13px;">
    <b>NewsVerify AI</b> | Machine Learning + Google Fact Check API
    <br>
    AI predictions are not independent verification of factual claims.
</div>
""", unsafe_allow_html=True)
