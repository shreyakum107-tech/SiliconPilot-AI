"""
Page 6: AI Engineering Assistant — SiliconPilot AI
"""
import streamlit as st
from dashboard.components.header import render_header
from dashboard.chat import SiliconPilotChatbot


def render():
    render_header("AI Engineering Assistant", "Interactive Copilot for Analog Layout, Verification & Circuit Questions")

    st.markdown(
        """
        Ask questions about **MOSFET matching, differential pairs, current mirrors, DRC/LVS physical verification, 
        parasitic RC mitigation, or inspect current ML model registry status**.
        """
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {"role": "assistant", "content": "👋 Hello! I am SiliconPilot AI. Ask me an analog layout question, or ask 'What models are currently trained?'."}
        ]

    chatbot = SiliconPilotChatbot()

    # Pre-canned quick prompt buttons
    st.markdown("**Quick Topics:**")
    qc1, qc2, qc3, qc4 = st.columns(4)
    if qc1.button("How to layout a Differential Pair?"):
        st.session_state.chat_history.append({"role": "user", "content": "How do I layout a differential pair?"})
        ans = chatbot.respond("How do I layout a differential pair?")
        st.session_state.chat_history.append({"role": "assistant", "content": ans})

    if qc2.button("Explain DRC vs LVS verification"):
        st.session_state.chat_history.append({"role": "user", "content": "Explain DRC vs LVS"})
        ans = chatbot.respond("Explain DRC vs LVS")
        st.session_state.chat_history.append({"role": "assistant", "content": ans})

    if qc3.button("How to reduce Parasitic Capacitance?"):
        st.session_state.chat_history.append({"role": "user", "content": "How to reduce parasitic capacitance?"})
        ans = chatbot.respond("How to reduce parasitic capacitance?")
        st.session_state.chat_history.append({"role": "assistant", "content": ans})

    if qc4.button("Show Trained Model Registry"):
        st.session_state.chat_history.append({"role": "user", "content": "What models are currently trained?"})
        ans = chatbot.respond("What models are currently trained?")
        st.session_state.chat_history.append({"role": "assistant", "content": ans})

    st.markdown("---")

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    user_query = st.chat_input("Enter your analog IC layout or model question here...")
    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            response = chatbot.respond(user_query)
            st.markdown(response)
        st.session_state.chat_history.append({"role": "assistant", "content": response})

