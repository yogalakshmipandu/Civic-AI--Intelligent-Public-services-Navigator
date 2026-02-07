# rag_pipeline.py

from groq import Groq
import os
import json
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL_NAME = "llama-3.3-70b-versatile"  # Updated working model


def generate_response(query, retrieved_chunks):
    """
    Generates a structured civic service response using RAG + LLM.

    Returns JSON:
    {
      "steps": ["Step 1", ..., "Step N"],
      "documents": ["Doc 1", "Doc 2", ...],
      "estimated_cost": {"Type 1": "₹...", "Type 2": "₹..."},  # dictionary for multiple types
      "estimated_time": "X days/weeks",
      "official_links": ["URL if present in context"],
      "risk_factors": ["Possible delays or issues"]
    }
    """
    context = "\n\n".join(retrieved_chunks)

    # -----------------------------
    # Updated prompt for 5–7 steps
    # -----------------------------
    prompt = f"""
You are a government civic assistant.

Use ONLY the provided context to answer.  

Context:
{context}

User Query:
{query}

Instructions for the JSON:
- Provide **5–7 sequential steps** needed to complete the service.
- Include all required documents.
- Include estimated cost for **all types of applications**, return as a dictionary.
- Include estimated time.
- Include official links if mentioned in the context.
- Include risk factors like possible delays.

Return JSON exactly in this format:

{{
  "steps": ["Step 1", "Step 2", "Step 3", "Step 4", "Step 5", "Step 6", "Step 7"],
  "documents": ["Doc 1", "Doc 2"],
  "estimated_cost": {{"Type 1": "₹...", "Type 2": "₹..."}},
  "estimated_time": "X days/weeks",
  "official_links": ["URL if present in context"],
  "risk_factors": ["Possible delay reasons"]
}}
"""

    # -----------------------------
    # Call Groq LLM
    # -----------------------------
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0  # deterministic output
    )

    response_text = completion.choices[0].message.content.strip()

    # -----------------------------
    # CLEANING LOGIC
    # -----------------------------
    if response_text.startswith("```"):
        response_text = response_text.split("```")[1]

    start = response_text.find("{")
    end = response_text.rfind("}") + 1
    response_text = response_text[start:end]

    # -----------------------------
    # PARSING
    # -----------------------------
    try:
        parsed_json = json.loads(response_text)
        # Ensure steps array has at least 5 entries
        if "steps" in parsed_json and len(parsed_json["steps"]) < 5:
            while len(parsed_json["steps"]) < 5:
                parsed_json["steps"].append("Step omitted")
        return parsed_json
    except Exception as e:
        print("RAW MODEL OUTPUT:\n", response_text)
        return {"error": "Invalid JSON from model"}
