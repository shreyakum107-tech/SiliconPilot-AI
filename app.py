"""
SiliconPilot AI — Main Streamlit Application
AI-Assisted Analog IC Layout Analysis, Prediction and Optimization System
"""
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

# Configure modern page settings
st.set_page_config(
    page_title="SiliconPilot AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark theme custom CSS styling
st.markdown(
    """
    <style>
        .main {
            background-color: #0B0F19;
            color: #E2E8F0;
        }
        .stSidebar {
            background-color: #111827;
            border-right: 1px solid #1F2937;
        }
        .stMetric {
            background-color: #1E293B;
            padding: 12px 16px;
            border-radius: 8px;
            border: 1px solid #334155;
        }
        div[data-testid="stExpander"] {
            border: 1px solid #334155;
            background-color: #111827;
            border-radius: 8px;
        }
        .stButton>button {
            border-radius: 6px;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar navigation
with st.sidebar:
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 20px;">
            <div style="background-color: #0284C7; width: 36px; height: 36px; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 20px;">
                ⚡
            </div>
            <div>
                <h2 style="margin: 0; color: #38BDF8; font-size: 1.2rem; font-weight: 700;">SiliconPilot AI</h2>
                <p style="margin: 0; color: #94A3B8; font-size: 0.75rem;">Analog IC Layout Intelligence</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "1. Project Overview",
            "2. Dataset Explorer",
            "3. Model Training & Evaluation",
            "4. Layout Prediction",
            "5. Candidate Comparison",
            "6. AI Engineering Assistant",
            "7. System Information",
            "8. Electrical Simulation & SPICE Validation",
        ],
        index=0,
    )

# Page Routing
if page == "1. Project Overview":
    from dashboard.pages import overview
    overview.render()

elif page == "2. Dataset Explorer":
    from dashboard.pages import dataset_explorer
    dataset_explorer.render()

elif page == "3. Model Training & Evaluation":
    from dashboard.pages import model_training
    model_training.render()

elif page == "4. Layout Prediction":
    from dashboard.pages import layout_prediction
    layout_prediction.render()

elif page == "5. Candidate Comparison":
    from dashboard.pages import candidate_comparison
    candidate_comparison.render()

elif page == "6. AI Engineering Assistant":
    from dashboard.pages import ai_assistant
    ai_assistant.render()

elif page == "7. System Information":
    from dashboard.pages import system_info
    system_info.render()

elif page == "8. Electrical Simulation & SPICE Validation":
    from dashboard.pages import simulation_studio
    simulation_studio.render()

