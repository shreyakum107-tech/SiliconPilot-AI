"""
Header & UI Components — SiliconPilot AI Dashboard
"""
import streamlit as st


def render_header(title: str, subtitle: str = ""):
    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, #111827 0%, #1E293B 100%);
                    padding: 24px 28px; border-radius: 12px; margin-bottom: 24px;
                    border: 1px solid #334155; box-shadow: 0 4px 12px rgba(0,0,0,0.3);">
            <div>
                <h1 style="color: #38BDF8; margin: 0; font-size: 1.85rem; font-weight: 700; letter-spacing: -0.5px;">
                    ⚡ {title}
                </h1>
                <p style="color: #94A3B8; margin: 6px 0 0 0; font-size: 0.95rem;">
                    {subtitle}
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

