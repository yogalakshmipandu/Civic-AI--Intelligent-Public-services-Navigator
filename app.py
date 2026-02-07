import streamlit as st
import requests
from bs4 import BeautifulSoup
import pickle
import os
import json
from embeddings import VectorStore
from rag_pipeline import generate_response

st.set_page_config(page_title="CivicAI", layout="wide")
st.title("🧠 CivicAI - Intelligent Public Service Navigator")

# -------------------------
# Load official service links JSON
# -------------------------
with open("service_links.json", "r") as f:
    SERVICE_LINKS = json.load(f)

# -------------------------
# Load Preloaded Vector Store
# -------------------------
VECTOR_STORE_FILE = "vector_store.pkl"
if os.path.exists(VECTOR_STORE_FILE):
    with open(VECTOR_STORE_FILE, "rb") as f:
        vector_store = pickle.load(f)
else:
    st.warning("Vector store not found. Run PDF preprocessing first.")
    vector_store = VectorStore()

# -------------------------
# Persistent states
# -------------------------
if "checkbox_states" not in st.session_state:
    st.session_state.checkbox_states = {}

if "result" not in st.session_state:
    st.session_state.result = None

# -------------------------
# Scraper function
# -------------------------
def scrape_website(url):
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/112.0.0.0 Safari/537.36"
        }
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        return soup.get_text(separator="\n", strip=True)
    except Exception as e:
        print("Scraper Error:", e)
        return None

# -------------------------
# UI Inputs
# -------------------------
url = st.text_input("Optional: Enter official website URL")
query = st.text_area("Enter your civic question (or leave blank)")

# Dropdown from JSON keys
service_keys = list(SERVICE_LINKS.keys())
selected_service_key = st.selectbox("Select a service", service_keys)
selected_service = SERVICE_LINKS[selected_service_key]["name"]
official_link = SERVICE_LINKS[selected_service_key]["url"]

# -------------------------
# Generate Civic Plan
# -------------------------
if st.button("Generate Civic Plan"):

    # 1️⃣ Scrape website if URL provided
    if url:
        text = scrape_website(url)
        if text:
            vector_store.add_documents_from_pdf(text)  # Dynamic update
        else:
            st.warning("Failed to scrape website. Using preloaded documents.")

    # 2️⃣ Construct query if empty
    if not query:
        query = (
            f"Provide a detailed structured response for {selected_service} services. "
            f"Include:\n"
            f"1. Steps for applying\n"
            f"2. Required documents\n"
            f"3. Estimated cost for all types of applications (as dictionary)\n"
            f"4. Estimated time\n"
            f"5. Risk factors\n"
            f"Return only structured data suitable for JSON parsing."
        )

    # 3️⃣ Retrieve relevant chunks from vector store
    retrieved_chunks = vector_store.search(query, top_k=5)
    if not retrieved_chunks:
        retrieved_chunks = [f"{selected_service} official process and documents information."]

    # 4️⃣ Generate structured response using RAG + LLM
    result = generate_response(query, retrieved_chunks)

    # Attach official link from JSON
    result["official_links"] = [official_link]

    # Save response in session_state
    st.session_state.result = result

# -------------------------
# Display results (if available)
# -------------------------
if st.session_state.result:
    result = st.session_state.result

    # -------------------------
    # Steps
    # -------------------------
    st.subheader("📋 Steps")
    for i, step in enumerate(result.get("steps", []), 1):
        st.write(f"{i}. {step}")

    # -------------------------
    # Required Documents (Persistent Checkboxes)
    # -------------------------
    st.subheader("📄 Required Documents")
    for doc in result.get("documents", []):
        key = f"{selected_service_key}_{doc}"
        if key not in st.session_state.checkbox_states:
            st.session_state.checkbox_states[key] = False
        st.session_state.checkbox_states[key] = st.checkbox(
            doc, value=st.session_state.checkbox_states[key]
        )

    # Save button for document selection
    if st.button("💾 Save Document Selection"):
        st.success("Document selection saved!")

    # -------------------------
    # Estimated Cost
    # -------------------------
    st.subheader("💰 Estimated Cost")
    estimated_cost = result.get("estimated_cost", {})
    if isinstance(estimated_cost, dict):
        for item, cost in estimated_cost.items():
            st.write(f"- {item}: {cost}")
    else:
        st.write(estimated_cost)

    # -------------------------
    # Estimated Time
    # -------------------------
    st.subheader("⏳ Estimated Time")
    st.write(result.get("estimated_time", "N/A"))

    # -------------------------
    # Risk Factors
    # -------------------------
    st.subheader("⚠ Risk Factors")
    for risk in result.get("risk_factors", []):
        st.write(f"- {risk}")

    # -------------------------
    # Official Links
    # -------------------------
    st.subheader("🔗 Official Links")
    for link in result.get("official_links", []):
        if link:
            st.write(link)
