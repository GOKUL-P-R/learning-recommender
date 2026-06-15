import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

DATA_PATH = Path("Data/online_courses.csv")

st.set_page_config(
    page_title="Personalized Learning Recommendation System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b0f19;
        color: #f8fafc;
    }

    .stSidebar {
        background: rgba(15, 23, 42, 0.95);
        padding: 1rem 1rem 2rem 1rem;
        border-radius: 1rem;
        backdrop-filter: blur(10px);
    }

    .stButton>button {
        background: linear-gradient(135deg, #6366f1 0%, #ec4899 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.85rem 1.35rem;
        font-weight: 700;
        box-shadow: 0 10px 30px rgba(99, 102, 241, 0.25);
    }

    .stButton>button:hover {
        opacity: 0.95;
        transform: translateY(-1px);
    }

    .header-container {
        background: linear-gradient(135deg, #0d1b3e 0%, #1a0b2e 100%);
        padding: 25px;
        border-radius: 12px;
        margin-bottom: 25px;
        border: 1px solid #2d1b54;
        border-left: 6px solid #a855f7;
    }

    .header-title {
        color: #38bdf8 !important;
        font-size: 2.4rem !important;
        font-weight: 700 !important;
        margin: 0 !important;
        letter-spacing: 0.5px;
    }

    .header-subtitle {
        color: #94a3b8 !important;
        margin-top: 6px !important;
        font-size: 1.1rem !important;
    }

    div[data-testid="stMetricSimpleValue"] {
        color: #f472b6 !important;
        font-size: 2rem !important;
        font-weight: 700 !important;
    }

    div[data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-size: 0.95rem !important;
    }

    .section-card {
        background-color: #111827;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #1f2937;
        margin-bottom: 20px;
    }

    div.stButton > button:first-child {
        background: linear-gradient(90deg, #d946ef 0%, #a855f7 100%) !important;
        color: white !important;
    }

    .hero-card {
        border-radius: 1.5rem;
        padding: 3rem;
        margin-bottom: 2rem;
        background: rgba(15, 23, 42, 0.82);
        box-shadow: 0 30px 80px rgba(15, 23, 42, 0.35);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }

    .hero-card h1 {
        margin: 0;
        font-size: 3rem;
        line-height: 1.05;
        letter-spacing: -0.03em;
        color: #f8fafc;
    }

    .hero-card p {
        margin: 1rem 0 0;
        font-size: 1.05rem;
        color: #cbd5e1;
    }

    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 1rem;
        padding: 0.6rem 1rem;
        border-radius: 999px;
        background: rgba(99, 102, 241, 0.15);
        color: #e0e7ff;
        font-size: 0.95rem;
        font-weight: 600;
    }

    .feature-grid {
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
        margin-top: 1.75rem;
    }

    .feature-card {
        flex: 1 1 250px;
        min-width: 220px;
        border-radius: 1rem;
        padding: 1.3rem;
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: inset 0 0 0 1px rgba(148, 163, 184, 0.05);
    }

    .feature-card h3 {
        margin: 0 0 0.5rem;
        font-size: 1.1rem;
        color: #f8fafc;
    }

    .feature-card p {
        margin: 0;
        color: #cbd5e1;
        font-size: 0.95rem;
    }

    .course-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
        gap: 1.25rem;
        margin-top: 1.5rem;
    }

    .course-card {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 1.25rem;
        padding: 1.5rem;
        box-shadow: 0 25px 55px rgba(15, 23, 42, 0.25);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }

    .course-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 35px 80px rgba(15, 23, 42, 0.35);
    }

    .course-card .card-header {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: 1rem;
    }

    .course-card .card-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.3;
    }

    .course-card .card-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.45rem 0.85rem;
        background: rgba(99, 102, 241, 0.18);
        border-radius: 999px;
        color: #e0e7ff;
        font-size: 0.85rem;
        font-weight: 700;
    }

    .course-card .card-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 1.5rem;
        height: 1.5rem;
        border-radius: 50%;
        background: rgba(236, 72, 153, 0.16);
        color: #fce7f3;
        font-size: 0.95rem;
    }

    .course-card .card-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-bottom: 1rem;
        color: #94a3b8;
        font-size: 0.96rem;
    }

    .course-card .card-meta span {
        background: rgba(148, 163, 184, 0.12);
        padding: 0.45rem 0.75rem;
        border-radius: 999px;
    }

    .course-card .card-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-bottom: 1rem;
    }

    .course-card .card-tags span {
        background: rgba(99, 102, 241, 0.16);
        color: #e0e7ff;
        padding: 0.35rem 0.65rem;
        border-radius: 999px;
        font-size: 0.84rem;
    }

    .course-card .card-description {
        margin: 0;
        color: #cbd5e1;
        line-height: 1.65;
        font-size: 0.96rem;
        min-height: 4.5rem;
    }

    .app-footer {
        margin-top: 2.5rem;
        padding: 1rem 1.25rem;
        border-radius: 1rem;
        background: rgba(15, 23, 42, 0.8);
        color: #cbd5e1;
        text-align: center;
        font-size: 0.95rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }

    .syllabus-card {
        margin-top: 2rem;
        padding: 1.8rem;
        border-radius: 1.5rem;
        background: rgba(15, 23, 42, 0.9);
        border: 1px solid rgba(99, 102, 241, 0.18);
        box-shadow: 0 30px 70px rgba(15, 23, 42, 0.28);
    }

    .syllabus-card h2 {
        margin: 0 0 0.65rem;
        color: #f8fafc;
        font-size: 1.8rem;
    }

    .syllabus-card p {
        color: #cbd5e1;
        line-height: 1.7;
        margin: 0.35rem 0 1rem;
    }

    .syllabus-card .syllabus-section {
        margin-bottom: 1.2rem;
    }

    .syllabus-card .syllabus-section h3 {
        margin: 0 0 0.5rem;
        color: #e2e8f0;
        font-size: 1rem;
    }

    .syllabus-card .syllabus-list {
        list-style: none;
        padding: 0;
        margin: 0;
        display: grid;
        gap: 0.55rem;
    }

    .syllabus-card .syllabus-list li {
        padding: 0.8rem 1rem;
        border-radius: 0.9rem;
        background: rgba(148, 163, 184, 0.08);
        color: #e2e8f0;
    }

    .syllabus-card .syllabus-meta {
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
        color: #94a3b8;
        margin-bottom: 1rem;
    }

    .syllabus-card .syllabus-meta span {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.45rem 0.75rem;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.12);
    }

    .app-footer a {
        color: #a78bfa;
        text-decoration: none;
        font-weight: 600;
    }

    .app-footer a:hover {
        text-decoration: underline;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-card">
      <div class="hero-badge">✨ Curated for learners like you</div>
      <h1>Discover your next learning journey in minutes</h1>
      <p>Use personalized course recommendations and content similarity to unlock the most relevant training paths for your goals.</p>
      <div class="feature-grid">
        <div class="feature-card">
          <h3>Smart recommendations</h3>
          <p>Get tailored course suggestions using content similarity and user interest matching.</p>
        </div>
        <div class="feature-card">
          <h3>Interactive dashboard</h3>
          <p>Choose your learning goal or build on prior courses to discover the next best steps.</p>
        </div>
        <div class="feature-card">
          <h3>Modern visual style</h3>
          <p>Enjoy a polished interface with gradient buttons, glassmorphism cards, and a bold hero experience.</p>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.title("🎓 Personalized Learning Recommendation System")
st.subheader("Powered by Machine Learning | Innovexa Batch 2026")
st.write("---")

@st.cache_resource
def load_and_initialize():
    df = pd.read_csv(DATA_PATH)
    df['Description'] = df['Description'].fillna('')
    df['Category/Subject'] = df['Category/Subject'].fillna('')
    df['Skills/Tags'] = df['Skills/Tags'].fillna('')

    df['soup'] = (
        df['Course Title']
        + " "
        + df['Description']
        + " "
        + df['Category/Subject']
        + " "
        + df['Skills/Tags']
    )
    df['soup'] = df['soup'].str.lower()

    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['soup'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    return df, cosine_sim


def slugify_title(title):
    return (
        title.lower()
        .strip()
        .replace(" ", "-")
        .replace("/", "")
        .replace("'", "")
        .replace('.', '')
        .replace(',', '')
    )


def find_course_by_slug(df, slug):
    for _, row in df.iterrows():
        if slugify_title(str(row.get('Course Title', ''))) == slug:
            return row
    return None


def render_syllabus_page(df, slug):
    row = find_course_by_slug(df, slug)
    if row is None:
        st.error("Course not found. Return to the home page to try another course.")
        st.markdown("<a href='/' style='color:#a78bfa;'>← Back to recommendations</a>", unsafe_allow_html=True)
        return

    st.title(f"{row.get('Course Title', 'Course')} Syllabus")
    st.markdown("---")
    details = build_syllabus_details(row)
    topics_html = ''.join(f"<li>{topic}</li>" for topic in details['topics'])
    outcomes_html = ''.join(f"<li>{outcome}</li>" for outcome in details['outcomes'])

    st.markdown(
        f"""
        <div class='syllabus-card'>
          <h2>{details['title']} — Syllabus overview</h2>
          <div class='syllabus-meta'>
            <span>⏳ {details['duration']}</span>
            <span>📘 {len(details['topics'])} key topics</span>
          </div>
          <div class='syllabus-section'>
            <h3>Course overview</h3>
            <p>{details['overview']}</p>
          </div>
          <div class='syllabus-section'>
            <h3>Core topics</h3>
            <ul class='syllabus-list'>
              {topics_html}
            </ul>
          </div>
          <div class='syllabus-section'>
            <h3>What you'll achieve</h3>
            <ul class='syllabus-list'>
              {outcomes_html}
            </ul>
          </div>
          <div class='syllabus-section'>
            <a href='/' style='color:#a78bfa; font-weight:700;'>← Back to recommendations</a>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def recommend_by_interest(df, interest):
    return df[df['Category/Subject'] == interest].sort_values(by='Rating & Reviews', ascending=False)


def recommend_by_history(df, cosine_sim, course_title, top_n=3):
    if course_title not in df['Course Title'].values:
        return pd.DataFrame()

    idx = df[df['Course Title'] == course_title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    course_indices = [i[0] for i in sim_scores[1:top_n + 1]]

    return df.iloc[course_indices]


def build_syllabus_details(row):
    title = row.get('Course Title', 'Unnamed Course')
    category = row.get('Category/Subject', 'General')
    skills = str(row.get('Skills/Tags', 'General')).strip()
    skill_tags = [tag.strip() for tag in skills.split(',') if tag.strip()]
    description = str(row.get('Description', 'No description available')).strip()

    difficulty = row.get('Difficulty Level', 'N/A')
    duration = {
        'Beginner': '3-5 weeks',
        'Intermediate': '6-8 weeks',
        'Advanced': '8-10 weeks',
    }.get(difficulty, '5-7 weeks')

    return {
        'title': title,
        'overview': description,
        'topics': [category] + skill_tags,
        'duration': duration,
        'outcomes': [
            f'Master practical {skill_tags[0] if skill_tags else "skills"} techniques',
            f'Apply knowledge in {category} projects',
            'Build confidence with real-world examples',
        ],
    }


def render_course_cards(recs):
    if recs.empty:
        return

    cols = st.columns(2)
    for index, (_, row) in enumerate(recs.iterrows()):
        title = row.get('Course Title', 'Untitled course')
        category = row.get('Category/Subject', 'Unknown category')
        rating = row.get('Rating & Reviews', 'N/A')
        difficulty = row.get('Difficulty Level', 'N/A')
        description = str(row.get('Description', 'No description available')).strip()
        description = description[:150] + '...' if len(description) > 150 else description

        difficulty_icon = {
            'Beginner': '🟢',
            'Intermediate': '🟡',
            'Advanced': '🔴',
        }.get(difficulty, '⭐')
        skills = str(row.get('Skills/Tags', 'General')).strip()
        skill_tags = [tag.strip() for tag in skills.split(',') if tag.strip()]

        progress_value = {
            'Beginner': 35,
            'Intermediate': 65,
            'Advanced': 90,
        }.get(difficulty, 50)
        progress_text = {
            35: 'Beginner-friendly pace',
            65: 'Structured intermediate path',
            90: 'In-depth advanced track',
            50: 'Solid learning journey',
        }.get(progress_value, 'Solid learning journey')

        with cols[index % 2]:
            st.markdown(f"""
                <div class='course-card'>
                  <div class='card-header'>
                    <div class='card-title'>{title}</div>
                    <div class='card-badge'><span class='card-icon'>{difficulty_icon}</span>{difficulty}</div>
                  </div>
                  <div class='card-meta'>
                    <span>📚 {category}</span>
                    <span>⭐ {rating}</span>
                  </div>
                  <div class='card-tags'>
                    {''.join(f"<span>#{tag}</span>" for tag in skill_tags)}
                  </div>
                  <p class='card-description'>{description}</p>
                  <div class='card-footer'>
                    <div class='course-progress'>
                      <span class='progress-label'>{progress_text}</span>
                      <div class='progress-track'>
                        <div class='progress-fill' style='width: {progress_value}%;'></div>
                      </div>
                    </div>
                    <div class='card-action'>
                      <a class='card-action-link' href='?page=syllabus&course={slugify_title(title)}'>View syllabus →</a>
                    </div>
                  </div>
                </div>
            """,
                unsafe_allow_html=True,
            )



def render_syllabus_details():
    details = st.session_state.get('selected_syllabus_details')
    if not details:
        return

    topics_html = ''.join(f"<li>{topic}</li>" for topic in details['topics'])
    outcomes_html = ''.join(f"<li>{outcome}</li>" for outcome in details['outcomes'])

    st.markdown(
        f"""
        <div class='syllabus-card'>
          <h2>{details['title']} — Syllabus overview</h2>
          <div class='syllabus-meta'>
            <span>⏳ {details['duration']}</span>
            <span>📘 {len(details['topics'])} key topics</span>
          </div>
          <div class='syllabus-section'>
            <h3>Course overview</h3>
            <p>{details['overview']}</p>
          </div>
          <div class='syllabus-section'>
            <h3>Core topics</h3>
            <ul class='syllabus-list'>
              {topics_html}
            </ul>
          </div>
          <div class='syllabus-section'>
            <h3>What you'll achieve</h3>
            <ul class='syllabus-list'>
              {outcomes_html}
            </ul>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

try:
    df, cosine_sim = load_and_initialize()

    query_params = st.experimental_get_query_params()
    page = query_params.get("page", ["home"])[0]
    course_slug = query_params.get("course", [""])[0]

    if page == "syllabus" and course_slug:
        render_syllabus_page(df, course_slug)
        st.stop()

    st.sidebar.header("👤 User Profiling Dashboard")
    user_mode = st.sidebar.radio(
        "Select Mode:",
        ["New User (Interests)", "Existing User (History)"],
    )

    if user_mode == "New User (Interests)":
        st.header("🎯 Discover New Courses Based on Your Goal")
        categories = sorted(df['Category/Subject'].dropna().unique().tolist())
        selected_interest = st.selectbox(
            "What domain or skill do you want to learn?",
            categories,
        )

        if st.button("Generate Learning Path"):
            recs = recommend_by_interest(df, selected_interest)
            if recs.empty:
                st.warning("No courses found for that interest.")
            else:
                st.success("Here are your personalized recommended tracks:")
                render_course_cards(recs.head(6))
    else:
        st.header("📚 Expand on Your Completed Courses")
        course_list = sorted(df['Course Title'].dropna().unique().tolist())
        selected_course = st.selectbox(
            "Select a course you have completed or liked:",
            course_list,
        )

        if st.button("Find Next Courses"):
            recs = recommend_by_history(df, cosine_sim, selected_course)
            if recs.empty:
                st.warning("No recommendations found. Check the course selection.")
            else:
                st.success("Based on your history, we suggest targeting these next:")
                render_course_cards(recs.head(6))

    st.markdown(
        """
        <div class='app-footer'>
            Built with love for lifelong learners • Explore courses, discover growth paths, and keep learning in style.
            <br>
            <a href='https://streamlit.io' target='_blank'>Powered by Streamlit</a>
        </div>
        """,
        unsafe_allow_html=True,
    )
except Exception as e:
    st.error(
        f"Make sure your data file exists and contains the expected columns. Error: {e}"
    )
