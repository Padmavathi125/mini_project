
import streamlit as st
import pandas as pd
import os
from pathlib import Path
from groq import Groq
from dotenv import load_dotenv

# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="InsureCheck | AI Claims Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()

# ============================================================
# 2. APPLICATION SETTINGS
# ============================================================

REQUIRED_COLUMNS = [
    "claim_id",
    "policy_type",
    "claim_amount",
    "incident_date",
    "filed_date",
    "documents",
    "description"
]

DOCUMENT_RULES = {
    "Motor": [
        "Driving License",
        "Vehicle Registration",
        "Repair Estimate",
        "FIR",
        "Insurance Policy"
    ],
    "Health": [
        "Medical Bills",
        "Discharge Summary",
        "Prescription",
        "Diagnostic Reports",
        "Insurance Policy"
    ],
    "Home": [
        "Property Ownership Proof",
        "Damage Photos",
        "Repair Estimate",
        "FIR",
        "Insurance Policy"
    ]
}

MODEL_NAME = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

# ============================================================
# 3. SESSION STATE
# ============================================================

if "claims_data" not in st.session_state:
    st.session_state.claims_data = None

if "loaded_source" not in st.session_state:
    st.session_state.loaded_source = None

if "ai_summary" not in st.session_state:
    st.session_state.ai_summary = ""

if "ai_request" not in st.session_state:
    st.session_state.ai_request = ""

if "ai_date_review" not in st.session_state:
    st.session_state.ai_date_review = ""


# ============================================================
# 4. GROQ API CONFIGURATION
# ============================================================

def get_groq_api_key():

    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_key = ""

    return secret_key or os.getenv("GROQ_API_KEY", "")


def get_groq_client():

    api_key = get_groq_api_key()

    if not api_key:
        return None

    return Groq(api_key=api_key)


def generate_ai_response(prompt):

    client = get_groq_client()

    if client is None:
        return (
            "Groq API key not found. "
            "Please configure GROQ_API_KEY in your "
            ".streamlit/secrets.toml file or .env file."
        )

    try:

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an insurance documentation "
                        "assistant. You only help with document "
                        "completeness and communication. "
                        "Never approve or reject insurance claims. "
                        "Use polite, professional and simple language. "
                        "Never make unsupported assumptions."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3,
            max_tokens=700
        )

        return response.choices[0].message.content.strip()

    except Exception as error:

        return (
            "Unable to generate the AI response.\n\n"
            f"Error: {str(error)}"
        )


# ============================================================
# 5. DATA VALIDATION
# ============================================================

def validate_csv(data):

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:

        return False, (
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    if data.empty:
        return False, "The uploaded CSV file is empty."

    if data["claim_id"].isna().any():
        return False, "Some claims have missing claim IDs."

    valid_policies = ["Motor", "Health", "Home"]

    data["policy_type"] = (
        data["policy_type"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    invalid_policies = ~data["policy_type"].isin(valid_policies)

    if invalid_policies.any():
        return False, (
            "Invalid policy types found. "
            "Use Motor, Health or Home."
        )

    data["claim_amount"] = pd.to_numeric(
        data["claim_amount"],
        errors="coerce"
    )

    if data["claim_amount"].isna().any():
        return False, "Some claim amounts are invalid."

    data["incident_date"] = pd.to_datetime(
        data["incident_date"],
        errors="coerce"
    )

    data["filed_date"] = pd.to_datetime(
        data["filed_date"],
        errors="coerce"
    )

    if data["incident_date"].isna().any():
        return False, "Some incident dates are invalid."

    if data["filed_date"].isna().any():
        return False, "Some filed dates are invalid."

    data["documents"] = (
        data["documents"]
        .fillna("")
        .astype(str)
    )

    data["description"] = (
        data["description"]
        .fillna("")
        .astype(str)
    )

    return True, "Dataset validated successfully."


# ============================================================
# 6. DOCUMENT COMPLETENESS CHECKER
# ============================================================

def get_missing_documents(row):

    policy = str(row["policy_type"]).strip().title()

    required_documents = DOCUMENT_RULES.get(policy, [])

    submitted_documents = [
        document.strip().lower()
        for document in str(row["documents"]).split(";")
        if document.strip()
    ]

    missing_documents = []

    for document in required_documents:

        if document.lower() not in submitted_documents:
            missing_documents.append(document)

    return missing_documents


def process_claims(data):

    data = data.copy()

    data["missing_documents"] = data.apply(
        get_missing_documents,
        axis=1
    )

    data["status"] = data["missing_documents"].apply(
        lambda documents:
        "Complete" if len(documents) == 0
        else "Incomplete"
    )

    data["date_issue"] = (
        data["filed_date"] < data["incident_date"]
    )

    return data


# ============================================================
# 7. SAMPLE DATASET
# ============================================================

def load_sample_dataset():

    sample_path = Path("data/claims.csv")

    if not sample_path.exists():

        st.error(
            "Sample dataset not found. "
            "Please place claims.csv inside the data folder."
        )

        return

    try:

        data = pd.read_csv(sample_path)

        valid, message = validate_csv(data)

        if not valid:
            st.error(message)
            return

        st.session_state.claims_data = process_claims(data)

        st.session_state.loaded_source = "Sample Dataset"

        st.session_state.ai_summary = ""
        st.session_state.ai_request = ""
        st.session_state.ai_date_review = ""

        st.success("Sample dataset loaded successfully!")

    except Exception as error:

        st.error(f"Unable to load sample dataset: {error}")


# ============================================================
# 8. DATASET UPLOAD
# ============================================================

def upload_dataset(uploaded_file):

    try:

        data = pd.read_csv(uploaded_file)

        valid, message = validate_csv(data)

        if not valid:

            st.session_state.claims_data = None
            st.error(message)

            return

        st.session_state.claims_data = process_claims(data)

        st.session_state.loaded_source = uploaded_file.name

        st.session_state.ai_summary = ""
        st.session_state.ai_request = ""
        st.session_state.ai_date_review = ""

        st.success("CSV uploaded and validated successfully!")

    except Exception as error:

        st.error(f"Unable to read the CSV file: {error}")


# ============================================================
# 9. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 🛡️ InsureCheck")

    st.caption("AI Claims Assistant")

    st.divider()

    st.markdown("### Workspace")

    page = st.radio(
        "Navigate",
        [
            "Dashboard",
            "Claims Explorer",
            "AI Claim Assistant",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Dataset Management")

    st.caption("Upload your insurance claims CSV file.")

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"],
        help="Upload a CSV containing the required claim columns."
    )

    if uploaded_file is not None:

        if st.session_state.loaded_source != uploaded_file.name:

            upload_dataset(uploaded_file)

    if st.button(
        "📁 Load Sample Dataset",
        use_container_width=True
    ):

        load_sample_dataset()

    if st.button(
        "🗑️ Clear Dataset",
        use_container_width=True
    ):

        st.session_state.claims_data = None
        st.session_state.loaded_source = None

        st.session_state.ai_summary = ""
        st.session_state.ai_request = ""
        st.session_state.ai_date_review = ""

        st.rerun()

    st.divider()

    st.markdown("### AI Engine")

    st.markdown("✨ **Groq AI**")

    st.caption("AI-52 Mini Project")

    if get_groq_api_key():

        st.success("API key configured")

    else:

        st.warning("API key not configured")


# ============================================================
# 10. COMMON HEADER
# ============================================================

st.title("🛡️ InsureCheck")

st.caption(
    "Intelligent insurance claim completeness "
    "and documentation assistant"
)

st.divider()


# ============================================================
# 11. DASHBOARD
# ============================================================

if page == "Dashboard":

    st.subheader("Welcome to your claims workspace.")

    st.write(
        "Simplify insurance documentation reviews with "
        "intelligent completeness checking, AI-generated "
        "summaries and professional communication drafts."
    )

    st.divider()

    st.subheader("Dashboard Overview")

    st.caption(
        "A quick summary of your insurance claim submissions."
    )

    data = st.session_state.claims_data

    if data is None:

        st.info(
            "No data available. Upload your claims CSV or "
            "load the sample dataset from the sidebar to get started."
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            with st.container(border=True):

                st.markdown("### 📁 Document Verification")

                st.write(
                    "Identify missing documents using "
                    "policy-specific rules."
                )

        with col2:

            with st.container(border=True):

                st.markdown("### ✨ AI Assistance")

                st.write(
                    "Generate summaries and professional "
                    "request drafts."
                )

        with col3:

            with st.container(border=True):

                st.markdown("### 📊 Claim Analytics")

                st.write(
                    "Explore claim counts, amounts and "
                    "documentation status."
                )

    else:

        total_claims = len(data)

        complete_claims = (
            data["status"] == "Complete"
        ).sum()

        incomplete_claims = (
            data["status"] == "Incomplete"
        ).sum()

        total_amount = data["claim_amount"].sum()

        average_amount = data["claim_amount"].mean()

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Total Claims",
                f"{total_claims:,}"
            )

        with col2:

            st.metric(
                "Complete Claims",
                f"{complete_claims:,}"
            )

        with col3:

            st.metric(
                "Incomplete Claims",
                f"{incomplete_claims:,}"
            )

        with col4:

            st.metric(
                "Total Claim Amount",
                f"₹{total_amount:,.0f}"
            )

        st.divider()

        left, right = st.columns(2)

        with left:

            st.markdown("#### Documentation Status")

            status_chart = (
                data["status"]
                .value_counts()
                .reindex(
                    ["Complete", "Incomplete"],
                    fill_value=0
                )
            )

            st.bar_chart(status_chart)

        with right:

            st.markdown("#### Claims by Policy Type")

            policy_chart = data["policy_type"].value_counts()

            st.bar_chart(policy_chart)

        st.divider()

        st.markdown("#### Claim Amount Overview")

        st.write(
            f"Average claim amount: **₹{average_amount:,.2f}**"
        )

        amount_chart = (
            data.groupby("policy_type")["claim_amount"]
            .sum()
        )

        st.bar_chart(amount_chart)

        st.divider()

        st.markdown("#### Recent Claims")

        st.dataframe(
            data[
                [
                    "claim_id",
                    "policy_type",
                    "claim_amount",
                    "status"
                ]
            ].head(10),
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# 12. CLAIMS EXPLORER
# ============================================================

elif page == "Claims Explorer":

    st.subheader("Claims Explorer")

    st.write(
        "Search, filter and review the documentation "
        "completeness of individual claims."
    )

    data = st.session_state.claims_data

    if data is None:

        st.warning(
            "Please upload a CSV file or load the sample dataset."
        )

    else:

        col1, col2, col3 = st.columns(3)

        with col1:

            policy_filter = st.selectbox(
                "Policy Type",
                ["All", "Motor", "Health", "Home"]
            )

        with col2:

            status_filter = st.selectbox(
                "Documentation Status",
                ["All", "Complete", "Incomplete"]
            )

        with col3:

            search_value = st.text_input(
                "Search Claim ID",
                placeholder="Enter claim ID"
            )

        filtered_data = data.copy()

        if policy_filter != "All":

            filtered_data = filtered_data[
                filtered_data["policy_type"] == policy_filter
            ]

        if status_filter != "All":

            filtered_data = filtered_data[
                filtered_data["status"] == status_filter
            ]

        if search_value:

            filtered_data = filtered_data[
                filtered_data["claim_id"]
                .astype(str)
                .str.contains(
                    search_value,
                    case=False,
                    na=False
                )
            ]

        st.divider()

        st.markdown(
            f"**Showing {len(filtered_data)} claims**"
        )

        display_data = filtered_data.copy()

        display_data["missing_documents"] = (
            display_data["missing_documents"]
            .apply(
                lambda documents:
                ", ".join(documents) if documents
                else "None"
            )
        )

        st.dataframe(
            display_data[
                [
                    "claim_id",
                    "policy_type",
                    "claim_amount",
                    "incident_date",
                    "filed_date",
                    "status",
                    "missing_documents",
                    "date_issue"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.markdown("#### Claim Details")

        claim_ids = filtered_data["claim_id"].astype(str).tolist()

        if claim_ids:

            selected_claim = st.selectbox(
                "Select a claim",
                claim_ids
            )

            selected_row = filtered_data[
                filtered_data["claim_id"].astype(str)
                == selected_claim
            ].iloc[0]

            col1, col2 = st.columns(2)

            with col1:

                st.write(
                    f"**Claim ID:** {selected_row['claim_id']}"
                )

                st.write(
                    f"**Policy:** {selected_row['policy_type']}"
                )

                st.write(
                    f"**Claim Amount:** ₹{selected_row['claim_amount']:,.2f}"
                )

            with col2:

                st.write(
                    f"**Incident Date:** "
                    f"{selected_row['incident_date'].date()}"
                )

                st.write(
                    f"**Filed Date:** "
                    f"{selected_row['filed_date'].date()}"
                )

                st.write(
                    f"**Status:** {selected_row['status']}"
                )

            st.markdown("**Submitted Documents**")

            st.write(selected_row["documents"] or "No documents listed.")

            st.markdown("**Missing Documents**")

            if selected_row["missing_documents"]:

                for document in selected_row["missing_documents"]:

                    st.warning(document)

            else:

                st.success("All required documents are listed.")

            if selected_row["date_issue"]:

                st.warning(
                    "The filing date is earlier than the incident date. "
                    "This requires human review."
                )

        else:

            st.info("No claims match your selected filters.")

        st.divider()

        csv_data = filtered_data.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Filtered Claims",
            data=csv_data,
            file_name="insurecheck_claims.csv",
            mime="text/csv"
        )


# ============================================================
# 13. AI CLAIM ASSISTANT
# ============================================================

elif page == "AI Claim Assistant":

    st.subheader("AI Claim Assistant")

    st.write(
        "Use Groq AI to understand claim descriptions, "
        "review date concerns and draft requests for "
        "missing documents."
    )

    data = st.session_state.claims_data

    if data is None:

        st.warning(
            "Upload a claims CSV or load the sample dataset "
            "to use the AI Claim Assistant."
        )

    else:

        claim_ids = data["claim_id"].astype(str).tolist()

        selected_claim = st.selectbox(
            "Select Claim ID",
            claim_ids
        )

        row = data[
            data["claim_id"].astype(str) == selected_claim
        ].iloc[0]

        st.divider()

        st.markdown("### Selected Claim Information")

        col1, col2 = st.columns(2)

        with col1:

            st.write(f"**Claim ID:** {row['claim_id']}")

            st.write(f"**Policy Type:** {row['policy_type']}")

            st.write(
                f"**Claim Amount:** ₹{row['claim_amount']:,.2f}"
            )

        with col2:

            st.write(
                f"**Incident Date:** {row['incident_date'].date()}"
            )

            st.write(
                f"**Filed Date:** {row['filed_date'].date()}"
            )

            st.write(f"**Status:** {row['status']}")

        st.divider()

        st.markdown("### 1. Incident Summary")

        st.write(
            "Generate a short summary of the incident "
            "using the claim description."
        )

        if st.button(
            "✨ Generate Incident Summary",
            use_container_width=True
        ):

            prompt = f"""
            Summarise this insurance incident in exactly
            two short sentences.

            Policy type: {row['policy_type']}

            Incident description:
            {row['description']}

            Do not approve or reject the claim.
            Only summarise the incident.
            """

            with st.spinner("Generating incident summary..."):

                st.session_state.ai_summary = (
                    generate_ai_response(prompt)
                )

        if st.session_state.ai_summary:

            st.info(st.session_state.ai_summary)

        st.divider()

        st.markdown("### 2. Missing Document Request")

        missing_documents = row["missing_documents"]

        if missing_documents:

            st.warning(
                "Missing documents: "
                + ", ".join(missing_documents)
            )

            if st.button(
                "✨ Draft Document Request",
                use_container_width=True
            ):

                document_list = "\n".join(
                    "- " + document
                    for document in missing_documents
                )

                prompt = f"""
                Draft a polite and professional email
                requesting the following missing documents.

                Policy type: {row['policy_type']}

                Missing documents:
                {document_list}

                Keep the message simple and respectful.
                Do not say that the claim is rejected.
                Do not make any approval decision.
                """

                with st.spinner("Preparing request draft..."):

                    st.session_state.ai_request = (
                        generate_ai_response(prompt)
                    )

        else:

            st.success(
                "No missing documents were identified "
                "by the configured policy rules."
            )

        if st.session_state.ai_request:

            st.markdown("#### Request Draft")

            st.text_area(
                "AI-generated message",
                value=st.session_state.ai_request,
                height=220
            )

            st.download_button(
                "⬇️ Download Request Draft",
                data=st.session_state.ai_request,
                file_name="document_request.txt",
                mime="text/plain"
            )

        st.divider()

        st.markdown("### 3. Date Inconsistency Review")

        st.write(
            "Check whether the claim filing date is earlier "
            "than the incident date."
        )

        if st.button(
            "🔍 Review Claim Dates",
            use_container_width=True
        ):

            prompt = f"""
            Review these insurance claim dates.

            Incident date: {row['incident_date'].date()}

            Filed date: {row['filed_date'].date()}

            Explain whether the dates appear inconsistent.

            If the filing date is earlier than the incident date,
            phrase the concern as a polite question for a human
            reviewer to verify.

            Do not accuse anyone of wrongdoing.
            Do not approve or reject the claim.
            """

            with st.spinner("Reviewing claim dates..."):

                st.session_state.ai_date_review = (
                    generate_ai_response(prompt)
                )

        if st.session_state.ai_date_review:

            st.info(st.session_state.ai_date_review)

        if row["date_issue"]:

            st.warning(
                "Rule-based check: The filed date is earlier "
                "than the incident date. Please verify this "
                "information manually."
            )

        else:

            st.success(
                "Rule-based check: The filed date is not "
                "earlier than the incident date."
            )

        st.divider()

        st.caption(
            "AI-generated content is for assistance only. "
            "All claim decisions must be made by authorised "
            "human reviewers."
        )


# ============================================================
# 14. ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.subheader("About InsureCheck")

    st.write(
        "InsureCheck is an AI-powered insurance claim "
        "documentation assistant designed to help identify "
        "missing information in insurance claim submissions."
    )

    st.divider()

    st.markdown("### Project Objective")

    st.write(
        "To simplify the initial documentation review process "
        "by identifying missing documents, summarising incident "
        "descriptions and preparing professional communication "
        "drafts."
    )

    st.markdown("### Key Features")

    st.markdown(
        """
        - CSV-based insurance claim data upload.
        - Policy-specific document verification.
        - Complete and incomplete claim classification.
        - AI-generated incident summaries.
        - Professional missing-document request drafts.
        - Date inconsistency identification.
        - Claim analytics and downloadable reports.
        """
    )

    st.divider()

    st.markdown("### Technologies Used")

    col1, col2, col3 = st.columns(3)

    with col1:

        with st.container(border=True):

            st.markdown("### 🐍 Python")

            st.write("Core programming language.")

    with col2:

        with st.container(border=True):

            st.markdown("### 📊 Pandas")

            st.write("Data processing and analysis.")

    with col3:

        with st.container(border=True):

            st.markdown("### ✨ Groq AI")

            st.write("AI-powered text generation.")

    st.divider()

    st.markdown("### Responsible AI")

    st.info(
        "InsureCheck does not approve or reject insurance claims. "
        "It only assists with documentation completeness and "
        "highlights information that requires human review."
    )


# ============================================================
# 15. FOOTER
# ============================================================

st.divider()

footer_left, footer_right = st.columns([2, 1])

with footer_left:

    st.markdown("### 🛡️ InsureCheck")

    st.caption(
        "AI Claims Assistant · AI-52 Generative AI Mini Project"
    )

with footer_right:

    st.markdown("**Built with**")

    st.caption(
        "Python · Streamlit · Pandas · Groq AI"
    )

st.caption(
    "Intelligent assistance. Human decisions."
)
