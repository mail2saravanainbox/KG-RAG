import streamlit as st
import networkx as nx
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# ----------------------------
# Initialize LLM
# ----------------------------
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ----------------------------
# Tax Calculation Logic
# ----------------------------
def calculate_tax_old_regime(income, total_deduction, standard_deduction):
    taxable_income = max(income - total_deduction - standard_deduction, 0)

    tax = 0
    if taxable_income <= 250000:
        tax = 0
    elif taxable_income <= 500000:
        tax = (taxable_income - 250000) * 0.05
    elif taxable_income <= 1000000:
        tax = 12500 + (taxable_income - 500000) * 0.20
    else:
        tax = 112500 + (taxable_income - 1000000) * 0.30

    return taxable_income, tax


# ----------------------------
# Build Knowledge Graph
# ----------------------------
def build_graph(user_data):
    G = nx.DiGraph()

    # User Node
    G.add_node("User", type="Person")

    # Income Node
    G.add_node("Income", type="Income", value=user_data["income"])
    G.add_edge("User", "Income", relation="HAS_INCOME")

    # Tax Sections
    G.add_node("80C", type="TaxSection", limit=150000)
    G.add_node("24B", type="TaxSection", limit=200000)
    G.add_node("80D", type="TaxSection", limit=25000)

    G.add_edge("User", "80C", relation="CLAIMS")
    G.add_edge("User", "24B", relation="CLAIMS")
    G.add_edge("User", "80D", relation="CLAIMS")

    # Tax Regime
    G.add_node("OldRegime", type="TaxRegime", standard_deduction=50000)
    G.add_edge("User", "OldRegime", relation="USES_REGIME")

    # Risk Profile
    G.add_node("RiskProfile", type="Risk", value=user_data["risk_profile"])
    G.add_edge("User", "RiskProfile", relation="HAS_RISK")

    return G


# ----------------------------
# Streamlit UI
# ----------------------------
st.title("Personal Finance Graph RAG Advisor")

st.header("Enter Your Financial Details")

age = st.number_input("Age", min_value=18, max_value=100, value=30)
income = st.number_input("Annual Income (₹)", value=1500000)
investment_80c = st.number_input("Total 80C Investment (₹)", value=200000)
home_loan_interest = st.number_input("Home Loan Interest Paid (₹)", value=180000)
health_insurance = st.number_input("Health Insurance Premium (₹)", value=30000)
risk_profile = st.selectbox("Risk Profile", ["Low", "Moderate", "High"])

if st.button("Get Advice"):

    user_data = {
        "age": age,
        "income": income,
        "investment_80c": investment_80c,
        "home_loan_interest": home_loan_interest,
        "health_insurance": health_insurance,
        "risk_profile": risk_profile
    }

    # Build Graph
    graph = build_graph(user_data)

    # Retrieve deduction limits from graph
    limit_80c = graph.nodes["80C"]["limit"]
    limit_24b = graph.nodes["24B"]["limit"]
    limit_80d = graph.nodes["80D"]["limit"]

    # Apply caps using graph values
    eligible_80c = min(investment_80c, limit_80c)
    eligible_24b = min(home_loan_interest, limit_24b)
    eligible_80d = min(health_insurance, limit_80d)

    total_deduction = eligible_80c + eligible_24b + eligible_80d

    # Retrieve standard deduction from graph
    regime_node = next(
        target for source, target, data in graph.edges(data=True)
        if source == "User" and data["relation"] == "USES_REGIME"
    )

    standard_deduction = graph.nodes[regime_node]["standard_deduction"]

    # Tax calculation
    taxable_income, tax = calculate_tax_old_regime(
        income, total_deduction, standard_deduction
    )

    # Structured output for LLM
    structured_data = f"""
User Age: {age}
Income: ₹{income}

Eligible Deductions:
80C: ₹{eligible_80c}
24B: ₹{eligible_24b}
80D: ₹{eligible_80d}
Standard Deduction: ₹{standard_deduction}

Total Deduction: ₹{total_deduction}
Taxable Income: ₹{taxable_income}
Estimated Tax: ₹{tax}

Risk Profile: {risk_profile}
"""

    prompt = f"""
You are a financial advisor.

Use the structured financial data below.
Do NOT change any numbers.

Explain:
1. How deductions were capped
2. How taxable income was calculated
3. Whether tax burden is reasonable
4. Investment suggestion based on risk profile

Structured Data:
{structured_data}
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )

    st.subheader("Advisor Response")
    st.write(response.choices[0].message.content)

    st.subheader("Debug: Graph Nodes")
    st.write(graph.nodes(data=True))

    st.subheader("Debug: Graph Relationships")
    st.write(list(graph.edges(data=True)))
