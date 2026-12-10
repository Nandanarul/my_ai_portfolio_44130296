
import os
import io
import re
import hashlib
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
from groq import Groq


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="NGO Donation Insight",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_NAME = "openai/gpt-oss-20b"

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "donations.csv"

REQUIRED_COLUMNS = [
    "donation_id",
    "donor_ref",
    "campaign",
    "amount",
    "donated_on",
    "donor_type",
    "first_time"
]


# =========================================================
# 2. CUSTOM PAGE DESIGN
# =========================================================

st.markdown("""
<style>
.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #2563EB;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
div[data-testid="stMetric"] {
    background-color: rgba(100, 116, 139, 0.08);
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">❤️ NGO Donation Insight</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered Donation Analytics & Thank-You Writer'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =========================================================
# 3. GROQ API CONNECTION
# =========================================================

def get_groq_client():

    api_key = None

    # First try Streamlit Secrets
    try:
        api_key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        api_key = None

    # Then try environment variable
    if not api_key:
        api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "Groq API key not found. Add GROQ_API_KEY "
            "to .streamlit/secrets.toml or Streamlit Cloud Secrets."
        )

    return Groq(api_key=api_key)


# =========================================================
# 4. GROQ TEXT GENERATION
# =========================================================

def generate_ai_text(prompt, max_tokens=2048):

    client = get_groq_client()

    response = client.chat.completions.create(
        model=MODEL_NAME,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        # Important for GPT-OSS reasoning models
        reasoning_effort="low",
        include_reasoning=False,

        max_completion_tokens=max_tokens,
        temperature=0.6,
        stream=False
    )

    if not response.choices:
        raise ValueError("Groq returned no response choices.")

    choice = response.choices[0]
    message = choice.message
    content = message.content

    if not content or not content.strip():

        finish_reason = choice.finish_reason

        raise ValueError(
            "Groq returned empty text. "
            f"Finish reason: {finish_reason}. "
            "The model may have used its token allowance "
            "during reasoning. Try again."
        )

    return content.strip()


# =========================================================
# 5. DATASET VALIDATION
# =========================================================

def validate_dataset(data):

    if data is None or data.empty:
        raise ValueError("The uploaded CSV file is empty.")

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    df = data.copy()

    # Validate donation IDs
    if df["donation_id"].isna().any():
        raise ValueError("Donation IDs cannot be empty.")

    df["donation_id"] = (
        df["donation_id"].astype(str).str.strip()
    )

    if df["donation_id"].eq("").any():
        raise ValueError("Donation IDs cannot be blank.")

    if df["donation_id"].duplicated().any():
        raise ValueError("Duplicate donation IDs detected.")

    # Validate donor references
    if df["donor_ref"].isna().any():
        raise ValueError("Donor references cannot be empty.")

    df["donor_ref"] = (
        df["donor_ref"].astype(str).str.strip()
    )

    if df["donor_ref"].eq("").any():
        raise ValueError("Donor references cannot be blank.")

    # Validate amounts
    df["amount"] = pd.to_numeric(
        df["amount"],
        errors="coerce"
    )

    if df["amount"].isna().any():
        raise ValueError(
            "Donation amounts contain invalid values."
        )

    if (df["amount"] < 0).any():
        raise ValueError(
            "Donation amounts cannot be negative."
        )

    # Validate donation dates
    df["donated_on"] = pd.to_datetime(
        df["donated_on"],
        errors="coerce"
    )

    if df["donated_on"].isna().any():
        raise ValueError(
            "Invalid donation dates found."
        )

    # Handle missing campaigns safely
    df["campaign"] = (
        df["campaign"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    missing_campaigns = df["campaign"].eq("").sum()

    df["campaign"] = df["campaign"].replace(
        "", "Unspecified"
    )

    # Validate donor type
    df["donor_type"] = (
        df["donor_type"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.title()
    )

    if not df["donor_type"].isin(
        ["Individual", "Corporate"]
    ).all():

        raise ValueError(
            "Donor type must be Individual or Corporate."
        )

    # Validate first-time status
    df["first_time"] = (
        df["first_time"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.title()
    )

    if not df["first_time"].isin(
        ["Yes", "No"]
    ).all():

        raise ValueError(
            "first_time must contain Yes or No."
        )

    return df, missing_campaigns


# =========================================================
# 6. LOAD CSV DATASET
# =========================================================

st.sidebar.header("📂 Dataset Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload donations.csv",
    type=["csv"]
)

use_sample = st.sidebar.checkbox(
    "Load sample dataset automatically",
    value=True
)

df = None

try:

    if uploaded_file is not None:

        raw_df = pd.read_csv(uploaded_file)

        df, missing_campaigns = validate_dataset(raw_df)

        st.sidebar.success("Uploaded CSV loaded.")

    elif use_sample:

        if DATA_FILE.exists():

            raw_df = pd.read_csv(DATA_FILE)

            df, missing_campaigns = validate_dataset(raw_df)

            st.sidebar.success("Sample CSV loaded.")

        else:

            st.warning(
                "Sample dataset not found. "
                "Run python generate_data.py first."
            )

    else:

        st.info(
            "Upload donations.csv or enable sample dataset."
        )

except Exception as error:

    st.error(f"Dataset error: {error}")
    st.stop()


# =========================================================
# 7. MAIN DASHBOARD
# =========================================================

if df is not None:

    if len(df) < 100:
        st.warning(
            "The assignment requires at least 100 records. "
            f"Current records: {len(df)}."
        )

    if missing_campaigns:
        st.warning(
            f"{missing_campaigns} donation record(s) had "
            "a missing campaign. They are labelled "
            "'Unspecified' for analysis."
        )

    st.success(
        f"Dataset loaded successfully: {len(df)} records."
    )

    # -----------------------------------------------------
    # DATA PREVIEW
    # -----------------------------------------------------

    st.header("📋 Donation Records")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Only masked donor references should be used "
        "in the dataset."
    )

    # -----------------------------------------------------
    # FILTERS
    # -----------------------------------------------------

    st.sidebar.divider()
    st.sidebar.header("🔎 Donation Filters")

    campaigns = sorted(df["campaign"].unique().tolist())

    selected_campaigns = st.sidebar.multiselect(
        "Select Campaign",
        campaigns,
        default=campaigns
    )

    donor_types = sorted(
        df["donor_type"].unique().tolist()
    )

    selected_types = st.sidebar.multiselect(
        "Select Donor Type",
        donor_types,
        default=donor_types
    )

    filtered_df = df[
        df["campaign"].isin(selected_campaigns)
        & df["donor_type"].isin(selected_types)
    ].copy()

    if filtered_df.empty:

        st.warning(
            "No donation records match the selected filters."
        )

        st.stop()

    # -----------------------------------------------------
    # ANALYTICS USING PANDAS
    # -----------------------------------------------------

    st.divider()
    st.header("📊 Donation Analytics")

    total_amount = float(
        filtered_df["amount"].sum()
    )

    donation_count = int(
        filtered_df["donation_id"].nunique()
    )

    average_gift = float(
        filtered_df["amount"].mean()
    )

    unique_donors = int(
        filtered_df["donor_ref"].nunique()
    )

    donor_counts = filtered_df.groupby(
        "donor_ref"
    )["donation_id"].nunique()

    repeat_donors = int(
        (donor_counts > 1).sum()
    )

    repeat_rate = (
        repeat_donors / unique_donors * 100
        if unique_donors > 0 else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Donations",
        f"₹{total_amount:,.2f}"
    )

    col2.metric(
        "Donation Records",
        f"{donation_count:,}"
    )

    col3.metric(
        "Average Gift Size",
        f"₹{average_gift:,.2f}"
    )

    col4.metric(
        "Repeat Donor Rate",
        f"{repeat_rate:.2f}%"
    )

    st.caption(
        "Repeat donor rate = donors with more than one "
        "donation record divided by unique donors "
        "within the filtered dataset."
    )

    # -----------------------------------------------------
    # CAMPAIGN ANALYSIS
    # -----------------------------------------------------

    st.divider()
    st.header("🎯 Campaign Performance")

    campaign_totals = (
        filtered_df.groupby("campaign")["amount"]
        .sum()
        .sort_values(ascending=False)
    )

    st.subheader("Donation Amount by Campaign")

    st.bar_chart(campaign_totals)

    campaign_summary = (
        filtered_df.groupby("campaign")
        .agg(
            total_amount=("amount", "sum"),
            donation_count=("donation_id", "count"),
            average_gift=("amount", "mean")
        )
        .reset_index()
    )

    st.subheader("Campaign Statistics")

    st.dataframe(
        campaign_summary,
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------------------------------
    # MONTHLY ANALYSIS
    # -----------------------------------------------------

    st.divider()
    st.header("📅 Monthly Fundraising Trends")

    filtered_df["month"] = (
        filtered_df["donated_on"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly_totals = (
        filtered_df.groupby("month")["amount"]
        .sum()
        .sort_index()
    )

    st.subheader("Monthly Donation Chart")

    st.line_chart(monthly_totals)

    monthly_summary = (
        filtered_df.groupby("month")
        .agg(
            total_amount=("amount", "sum"),
            donation_count=("donation_id", "count"),
            average_gift=("amount", "mean")
        )
        .reset_index()
    )

    st.subheader("Monthly Statistics")

    st.dataframe(
        monthly_summary,
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------------------------------
    # MASK DONOR REFERENCE FOR AI
    # -----------------------------------------------------

    def get_masked_reference(donor_ref):

        value = hashlib.sha256(
            str(donor_ref).encode("utf-8")
        ).hexdigest()[:8]

        return f"MASKED-{value}"

    # -----------------------------------------------------
    # THANK-YOU LETTER GENERATOR
    # -----------------------------------------------------

    st.divider()
    st.header("💌 AI Thank-You Letter Writer")

    st.write(
        "Create a personalised thank-you letter "
        "using Groq AI."
    )

    donation_ids = filtered_df[
        "donation_id"
    ].tolist()

    selected_id = st.selectbox(
        "Select Donation ID",
        donation_ids
    )

    selected_row = filtered_df[
        filtered_df["donation_id"] == selected_id
    ].iloc[0]

    def generate_thank_you_letter(row):

        masked_ref = get_masked_reference(
            row["donor_ref"]
        )

        first_time = row["first_time"]

        if first_time == "Yes":

            tone = (
                "warm, welcoming and appreciative, "
                "suitable for a first-time donor"
            )

        else:

            tone = (
                "personal and grateful, recognising "
                "the donor's continued support"
            )

        prompt = f"""
You are a professional NGO thank-you letter writer.

Write a short, sincere appreciation message.

Masked donor reference: {masked_ref}
Donor relationship: {first_time}
Required tone: {tone}

STRICT RULES:
- Write approximately 50 to 80 words.
- Return only the letter body.
- Do not include a greeting or signature.
- Do not mention any donation amount.
- Do not mention the campaign name.
- Do not include digits or numerical figures.
- Do not invent statistics or achievements.
- Do not promise specific social outcomes.
- Do not claim that a project has achieved results
  unless those results are verified.
- Use natural, professional language.
- Return plain text only.
"""

        body = generate_ai_text(
            prompt,
            max_tokens=2048
        )

        # Reject unwanted numeric claims
        if re.search(r"\d", body):

            raise ValueError(
                "AI generated numerical figures. "
                "The letter was rejected for safety."
            )

        # Python inserts exact verified CSV values
        amount = float(row["amount"])
        campaign = str(row["campaign"])

        letter = f"""
Dear Donor,

Thank you for your generous contribution of
₹{amount:,.2f} towards our {campaign} campaign.

{body}

Your generosity and support are sincerely appreciated.

With gratitude,
The NGO Team
"""

        return letter.strip()

    if st.button(
        "✨ Generate Thank-You Letter",
        type="primary",
        use_container_width=False
    ):

        try:

            with st.spinner(
                "Groq AI is generating your letter..."
            ):

                generated_letter = (
                    generate_thank_you_letter(selected_row)
                )

                st.session_state["current_letter"] = (
                    generated_letter
                )

                st.session_state["current_letter_id"] = (
                    selected_id
                )

            st.success(
                "Thank-you letter generated successfully!"
            )

        except Exception as error:

            st.error(
                f"Letter generation failed: {error}"
            )

    if "current_letter" in st.session_state:

        st.subheader("📝 Letter Preview")

        st.text_area(
            "Generated Letter",
            value=st.session_state["current_letter"],
            height=260,
            key="letter_preview"
        )

        st.download_button(
            "⬇️ Download Thank-You Letter",
            data=st.session_state["current_letter"],
            file_name=(
                f"{st.session_state['current_letter_id']}"
                "_thank_you.txt"
            ),
            mime="text/plain"
        )

    # -----------------------------------------------------
    # BULK LETTER GENERATION
    # -----------------------------------------------------

    st.divider()
    st.header("📦 Bulk Thank-You Letter Generation")

    st.write(
        "Generate personalised letters for multiple donors "
        "and download them together."
    )

    bulk_ids = st.multiselect(
        "Select Donation IDs",
        donation_ids,
        max_selections=20
    )

    if st.button("Generate Bulk Letters"):

        if not bulk_ids:

            st.warning(
                "Please select at least one donation."
            )

        else:

            generated_letters = {}

            progress = st.progress(0)

            try:

                for index, donation_id in enumerate(bulk_ids):

                    row = filtered_df[
                        filtered_df["donation_id"] == donation_id
                    ].iloc[0]

                    letter = generate_thank_you_letter(row)

                    generated_letters[donation_id] = letter

                    progress.progress(
                        (index + 1) / len(bulk_ids)
                    )

                st.session_state["bulk_letters"] = (
                    generated_letters
                )

                st.success(
                    f"{len(generated_letters)} letters generated!"
                )

            except Exception as error:

                st.error(
                    f"Bulk generation failed: {error}"
                )

    if "bulk_letters" in st.session_state:

        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(
            zip_buffer,
            mode="w",
            compression=zipfile.ZIP_DEFLATED
        ) as zip_file:

            for donation_id, letter in (
                st.session_state["bulk_letters"].items()
            ):

                zip_file.writestr(
                    f"{donation_id}_thank_you.txt",
                    letter
                )

        st.download_button(
            "⬇️ Download All Letters (ZIP)",
            data=zip_buffer.getvalue(),
            file_name="NGO_Thank_You_Letters.zip",
            mime="application/zip"
        )

    # -----------------------------------------------------
    # MONTHLY BOARD SUMMARY
    # -----------------------------------------------------

    st.divider()
    st.header("🤖 AI Monthly Fundraising Summary")

    st.write(
        "Generate a professional fundraising report "
        "for the NGO management board."
    )

    if st.button(
        "Generate Board Summary",
        type="primary"
    ):

        try:

            # Pandas calculates all figures
            # Only aggregated information is sent to Groq

            board_data = {
                "total_donations": donation_count,
                "total_amount_INR": round(total_amount, 2),
                "average_gift_INR": round(average_gift, 2),
                "unique_donors": unique_donors,
                "repeat_donors": repeat_donors,
                "repeat_donor_rate_percent": round(
                    repeat_rate, 2
                ),
                "campaign_totals_INR": {
                    str(key): round(float(value), 2)
                    for key, value in campaign_totals.items()
                },
                "monthly_totals_INR": {
                    str(key): round(float(value), 2)
                    for key, value in monthly_totals.items()
                }
            }

            prompt = f"""
You are an NGO fundraising analyst.

Prepare a professional fundraising summary
for the NGO management board.

Use ONLY the following verified Pandas results:

{board_data}

REPORT REQUIREMENTS:

1. Explain the fundraising overview.
2. Discuss campaign performance.
3. Discuss monthly donation trends.
4. Explain donor retention observations.
5. Identify trends supported by the data.
6. Suggest practical fundraising improvements.
7. Do not invent donation amounts or statistics.
8. Do not promise social impact or project outcomes.
9. Clearly label recommendations as suggestions.
10. Write in clear professional language.
"""

            with st.spinner(
                "Preparing the board report..."
            ):

                board_report = generate_ai_text(
                    prompt,
                    max_tokens=3000
                )

                st.session_state["board_report"] = (
                    board_report
                )

            st.success(
                "Monthly fundraising summary generated!"
            )

        except Exception as error:

            st.error(
                f"Board summary generation failed: {error}"
            )

    if "board_report" in st.session_state:

        st.subheader("📄 Board Report Preview")

        st.markdown(
            st.session_state["board_report"]
        )

        st.download_button(
            "⬇️ Download Board Summary",
            data=st.session_state["board_report"],
            file_name="monthly_fundraising_summary.txt",
            mime="text/plain"
        )

    # -----------------------------------------------------
    # CSV EXPORT
    # -----------------------------------------------------

    st.divider()
    st.header("📥 Export Donation Data")

    export_df = filtered_df.drop(
        columns=["month"],
        errors="ignore"
    )

    csv_output = export_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Filtered CSV",
        data=csv_output,
        file_name="filtered_donations.csv",
        mime="text/csv"
    )

    # -----------------------------------------------------
    # RESPONSIBLE AI NOTICE
    # -----------------------------------------------------

    st.divider()

    st.subheader("🛡️ Responsible AI & Data Privacy")

    st.info("""
    - Donor references are masked before being sent to Groq.
    - Real personal or confidential information must not be uploaded.
    - Donation amounts and campaign names are inserted by Python.
    - AI does not calculate donation totals or averages.
    - AI must not invent statistics or promise impact figures.
    - AI-generated content should be reviewed before sending.
    """)

    st.caption(
        "NGO Donation Insight & Thank-You Writer | "
        "Streamlit + Pandas + Groq API"
    )

else:

    st.info(
        "Upload a valid donations.csv file "
        "to start the application."
    )

    st.markdown("""
    ### Required CSV columns

    - donation_id
    - donor_ref
    - campaign
    - amount
    - donated_on
    - donor_type
    - first_time
    """)
