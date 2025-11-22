# app.py – 100% fonctionnel novembre 2025
import streamlit as st
from langgraph.prebuilt import create_react_agent
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_community.tools import GoogleSerperRun
from langchain_core.messages import HumanMessage
import os

# CLÉS CORRIGÉES (c’est ça qui manquait)
os.environ["HUGGINGFACEHUB_API_TOKEN"] = ""  # TOKEN pas KEY
os.environ["SERPER_API_KEY"] = ""

st.set_page_config(page_title="Agent Google IA 2025", page_icon="brain")
st.title("Agent IA avec Google Search en temps réel")
st.caption("Pose n’importe quelle question – je cherche sur Google si besoin")

@st.cache_resource
def get_agent():
    llm = ChatHuggingFace(llm=HuggingFaceEndpoint(
        repo_id="HuggingFaceH4/zephyr-7b-beta",
        task="text-generation",
        max_new_tokens=1024,
        temperature=0.1,
    ))
    search_tool = GoogleSerperRun(api_wrapper=GoogleSerperAPIWrapper())
    return create_react_agent(llm, [search_tool])

agent_executor = get_agent()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Salut ! Pose-moi n’importe quelle question"}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if prompt := st.chat_input("Ta question ici..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Je réfléchis ..."):
            result = agent_executor.invoke({
                "messages": [HumanMessage(content=prompt)]
            })
        answer = result["messages"][-1].content
        st.write(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})