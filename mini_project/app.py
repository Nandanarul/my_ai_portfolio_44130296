
import os
import re
import io
import zipfile
from datetime import datetime

import pandas as pd
import streamlit as st
from groq import Groq


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="NGO Donation Insight",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ NGO Donation Insight & Thank-You Writer")
st.markdown(
    "### AI-powered donation analytics and personalised donor appreciation"
)

st.markdown("---")


# =====================================================
# 2. CONSTANTS
# =====================================================

REQUIRED_COLUMNS = [
    "donation_id",
    "donor_ref",
    "campaign",
    "amount",
    "donated_on",
    "donor_type",
    "first_time"
]

MODEL_NAME = "openai/gpt-oss-20b"


# =====================================================
# 3. GROQ API CONFIGURATION
# =====================================================

def get_groq_client():

    try:
        api_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        api_key = ""

    if not api_key:
        api_key = os.getenv("GROQ_API_KEY", "")

    if not api_key:
        raise ValueError(
            "Groq API key not found. Configure "
            "GROQ_API_KEY in .streamlit/secrets.toml."
        )

    return Groq(api_key=api_key)


# =====================================================
# 4. DATA VALIDATION
# =====================================================

def validate_data(df):

    if df is None or df.empty:
        return False, "The uploaded CSV is empty."

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        return False, (
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    if df["donation_id"].isna().any():
        return False, "Donation IDs cannot be empty."

    if df["donor_ref"].isna().any():
        return False, "Donor references cannot be empty."

    if df["donation_id"].duplicated().any():
        return False, "Duplicate donation IDs found."

    df["amount"] = pd.to_numeric(
        df["amount"], errors="coerce"
    )

    if df["amount"].isna().any():
        return False, "Invalid or missing donation amounts found."

    if (df["amount"] < 0).any():
        return False, "Donation amounts cannot be negative."

    df["donated_on"] = pd.to_datetime(
        df["donated_on"], errors="coerce"
    )

    if df["donated_on"].isna().any():
        return False, "Invalid donation dates found."

    df["campaign"] = (
        df["campaign"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df["campaign"] = df["campaign"].replace(
        "", "Unspecified"
    )

    df["donor_type"] = (
        df["donor_type"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.title()
    )

    df["first_time"] = (
        df["first_time"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.title()
    )

    if not df["donor_type"].isin(
        ["Individual", "Corporate"]
    ).all():
        return False, "Invalid donor type found."

    if not df["first_time"].isin(["Yes", "No"]).all():
        return False, "first_time must contain Yes or No."

    return True, "Dataset validated successfully."


# =====================================================
# 5. LOAD DATASET
# =====================================================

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

        df = pd.read_csv(uploaded_file)

    elif use_sample:

        sample_path = "data/donations.csv"

        if os.path.exists(sample_path):
            df = pd.read_csv(sample_path)
        else:
            st.warning(
                "Sample dataset not found. "
                "Run python generate_data.py first."
            )

    else:
        st.info("Upload a donation CSV to continue.")

except Exception as e:
    st.error(f"Unable to read CSV: {e}")


# =====================================================
# 6. MAIN APPLICATION
# =====================================================

if df is not None:

    valid, message = validate_data(df)

    if not valid:

        st.error(message)
        st.stop()

    st.success(message)

    # ================================================
    # DATA PREVIEW
    # ================================================

    st.header("📋 Donation Dataset")

    st.write(
        f"Total records: **{len(df)}**"
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    # ================================================
    # SIDEBAR FILTERS
    # ================================================

    st.sidebar.header("🔎 Filters")

    available_campaigns = sorted(
        df["campaign"].unique().tolist()
    )

    selected_campaigns = st.sidebar.multiselect(
        "Select Campaigns",
        available_campaigns,
        default=available_campaigns
    )

    available_types = sorted(
        df["donor_type"].unique().tolist()
    )

    selected_types = st.sidebar.multiselect(
        "Donor Type",
        available_types,
        default=available_types
    )

    filtered_df = df[
        df["campaign"].isin(selected_campaigns)
        & df["donor_type"].isin(selected_types)
    ].copy()

    if filtered_df.empty:
        st.warning("No donations match your selected filters.")
        st.stop()

    # ================================================
    # DONATION ANALYTICS
    # ================================================

    st.markdown("---")
    st.header("📊 Donation Analytics")

    total_donations = len(filtered_df)

    total_amount = filtered_df["amount"].sum()

    average_donation = filtered_df["amount"].mean()

    unique_donors = filtered_df["donor_ref"].nunique()

    # Repeat donors are donors with multiple donation records
    donation_counts = filtered_df.groupby(
        "donor_ref"
    )["donation_id"].count()

    repeat_donors = (
        donation_counts > 1
    ).sum()

    repeat_rate = (
        repeat_donors / unique_donors * 100
        if unique_donors else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Donations",
        f"₹{total_amount:,.2f}"
    )

    col2.metric(
        "Donation Records",
        f"{total_donations:,}"
    )

    col3.metric(
        "Average Gift Size",
        f"₹{average_donation:,.2f}"
    )

    col4.metric(
        "Repeat Donor Rate",
        f"{repeat_rate:.2f}%"
    )

    st.caption(
        "Repeat donor rate = donors with more than one "
        "donation record divided by unique donors "
        "in the currently filtered dataset."
    )

    # ================================================
    # CAMPAIGN ANALYSIS
    # ================================================

    st.markdown("---")
    st.header("🎯 Campaign Donation Analysis")

    campaign_totals = (
        filtered_df.groupby("campaign")["amount"]
        .sum()
        .sort_values(ascending=False)
    )

    st.bar_chart(
        campaign_totals,
        horizontal=True
    )

    st.subheader("Campaign Summary")

    campaign_summary = (
        filtered_df.groupby("campaign")
        .agg(
            total_amount=("amount", "sum"),
            donation_count=("donation_id", "count"),
            average_amount=("amount", "mean")
        )
        .reset_index()
    )

    st.dataframe(
        campaign_summary,
        use_container_width=True,
        hide_index=True
    )

    # ================================================
    # MONTHLY ANALYSIS
    # ================================================

    st.markdown("---")
    st.header("📅 Monthly Donation Trends")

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

    st.line_chart(monthly_totals)

    monthly_summary = (
        filtered_df.groupby("month")
        .agg(
            total_amount=("amount", "sum"),
            donation_count=("donation_id", "count"),
            average_amount=("amount", "mean")
        )
        .reset_index()
    )

    st.subheader("Monthly Fundraising Data")

    st.dataframe(
        monthly_summary,
        use_container_width=True,
        hide_index=True
    )

    # ================================================
    # AI THANK-YOU LETTER
    # ================================================

    st.markdown("---")
    st.header("💌 AI Thank-You Letter Writer")

    st.write(
        "Generate a personalised thank-you letter "
        "for an individual donor."
    )

    donation_options = filtered_df[
        "donation_id"
    ].tolist()

    selected_id = st.selectbox(
        "Select Donation ID",
        donation_options
    )

    selected_row = filtered_df[
        filtered_df["donation_id"] == selected_id
    ].iloc[0]

    donor_ref = str(selected_row["donor_ref"])
    campaign = str(selected_row["campaign"])
    amount = float(selected_row["amount"])
    first_time = str(selected_row["first_time"])

    donor_tone = (
        "warm, welcoming and appreciative, "
        "suitable for a first-time donor"
        if first_time == "Yes"
        else
        "warm, personal and appreciative, "
        "recognising an ongoing relationship"
    )

    def generate_thank_you_letter(
        donor_ref, campaign, amount, first_time
    ):

        client = get_groq_client()

        prompt = f"""
You are a professional NGO communication writer.

Write one short, warm thank-you message for an NGO donor.

Donor reference: {donor_ref}
Donor type: {first_time}

Tone: {donor_tone}

Rules:
1. Write only the main message body.
2. Do not write a greeting or signature.
3. Do not mention donation amounts.
4. Do not mention campaign names.
5. Do not use any digits or numerical figures.
6. Do not promise specific results or impact.
7. Do not invent statistics or achievements.
8. Do not claim that a particular project outcome
   has already been achieved.
9. Use approximately 50 to 80 words.
10. Return plain text only.

The campaign name and exact donation amount
will be inserted separately by Python.
"""

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You write accurate and responsible "
                        "NGO donor appreciation messages."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.4,
            max_completion_tokens=250
        )

        body = response.choices[0].message.content

        if not body or not body.strip():
            raise ValueError("AI returned an empty letter.")

        body = body.strip()

        # Reject AI output containing numbers
        if re.search(r"\d", body):
            raise ValueError(
                "AI output contained numerical figures. "
                "Please generate the letter again."
            )

        # Insert exact CSV values using Python
        letter = f"""
Dear Donor,

Thank you for your generous contribution of
₹{amount:,.2f} towards our {campaign} campaign.

{body}

With gratitude,
The NGO Team
"""

        return letter.strip()

    if st.button(
        "✨ Generate Thank-You Letter",
        type="primary"
    ):

        try:

            with st.spinner(
                "Groq AI is writing your thank-you letter..."
            ):

                letter = generate_thank_you_letter(
                    donor_ref,
                    campaign,
                    amount,
                    first_time
                )

                st.session_state["current_letter"] = letter

            st.success("Thank-you letter generated!")

        except Exception as e:
            st.error(f"Letter generation failed: {e}")

    if "current_letter" in st.session_state:

        st.subheader("Letter Preview")

        st.text_area(
            "Generated Letter",
            value=st.session_state["current_letter"],
            height=250
        )

        st.download_button(
            "⬇️ Download Thank-You Letter",
            data=st.session_state["current_letter"],
            file_name=f"{selected_id}_thank_you.txt",
            mime="text/plain"
        )

    # ================================================
    # BULK LETTER GENERATION
    # ================================================

    st.markdown("---")
    st.header("📦 Bulk Thank-You Letter Generation")

    st.write(
        "Select multiple donations to generate "
        "individual letters and download them together."
    )

    bulk_ids = st.multiselect(
        "Select Donation IDs",
        donation_options,
        max_selections=20
    )

    if st.button("Generate Bulk Letters"):

        if not bulk_ids:

            st.warning("Select at least one donation.")

        else:

            generated_letters = {}

            progress = st.progress(0)

            try:

                for index, donation_id in enumerate(bulk_ids):

                    row = filtered_df[
                        filtered_df["donation_id"] == donation_id
                    ].iloc[0]

                    letter = generate_thank_you_letter(
                        str(row["donor_ref"]),
                        str(row["campaign"]),
                        float(row["amount"]),
                        str(row["first_time"])
                    )

                    generated_letters[donation_id] = letter

                    progress.progress(
                        (index + 1) / len(bulk_ids)
                    )

                st.session_state["bulk_letters"] = (
                    generated_letters
                )

                st.success(
                    f"Generated {len(generated_letters)} letters!"
                )

            except Exception as e:
                st.error(f"Bulk generation stopped: {e}")

    if "bulk_letters" in st.session_state:

        letters = st.session_state["bulk_letters"]

        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(
            zip_buffer,
            mode="w",
            compression=zipfile.ZIP_DEFLATED
        ) as zip_file:

            for donation_id, letter in letters.items():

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

    # ================================================
    # AI MONTHLY FUNDRAISING SUMMARY
    # ================================================

    st.markdown("---")
    st.header("🤖 AI Monthly Fundraising Summary")

    st.write(
        "Generate a written fundraising overview "
        "for NGO management and board members."
    )

    if st.button(
        "Generate Board Summary",
        type="primary"
    ):

        try:

            client = get_groq_client()

            # Send only aggregated Pandas results
            summary_data = {
                "total_donations": int(total_donations),
                "total_amount": round(float(total_amount), 2),
                "average_gift": round(
                    float(average_donation), 2
                ),
                "repeat_donor_rate": round(
                    float(repeat_rate), 2
                ),
                "campaign_totals": {
                    str(k): round(float(v), 2)
                    for k, v in campaign_totals.items()
                },
                "monthly_totals": {
                    str(k): round(float(v), 2)
                    for k, v in monthly_totals.items()
                }
            }

            prompt = f"""
You are an NGO fundraising analyst.

Write a professional monthly fundraising overview
for the NGO management board using ONLY these
verified Pandas analytics:

{summary_data}

Instructions:
1. Discuss the fundraising trends.
2. Discuss campaign performance.
3. Discuss monthly patterns.
4. Mention donor retention observations.
5. Do not invent facts or impact figures.
6. Do not claim that funds achieved specific
   social outcomes.
7. Clearly distinguish observations from suggestions.
8. Do not calculate new statistics.
9. Keep the report concise and professional.
"""

            with st.spinner(
                "Generating fundraising board summary..."
            ):

                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a careful NGO "
                                "fundraising data analyst."
                            )
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.2,
                    max_completion_tokens=700
                )

                board_summary = (
                    response.choices[0].message.content
                )

                if not board_summary:
                    raise ValueError(
                        "AI returned an empty summary."
                    )

                st.session_state["board_summary"] = (
                    board_summary
                )

            st.success("Board summary generated!")

        except Exception as e:
            st.error(f"Summary generation failed: {e}")

    if "board_summary" in st.session_state:

        st.subheader("📄 Board Report")

        st.markdown(
            st.session_state["board_summary"]
        )

        st.download_button(
            "⬇️ Download Board Summary",
            data=st.session_state["board_summary"],
            file_name="monthly_fundraising_summary.txt",
            mime="text/plain"
        )

    # ================================================
    # DATA DOWNLOAD
    # ================================================

    st.markdown("---")
    st.header("📥 Export Analytics")

    csv_data = filtered_df.drop(
        columns=["month"], errors="ignore"
    ).to_csv(index=False)

    st.download_button(
        "Download Filtered Donation CSV",
        data=csv_data,
        file_name="filtered_donations.csv",
        mime="text/csv"
    )

    # ================================================
    # FOOTER
    # ================================================

    st.markdown("---")

    st.info(
        """
        **Responsible AI Notice**

        This application uses masked donor references
        and verified donation records.

        Donation amounts and campaign names in letters
        are inserted directly by Python from the CSV.

        AI-generated text must not invent statistics,
        promise outcomes or exaggerate NGO achievements.

        Please use synthetic or authorised, non-confidential
        donation data only.
        """
    )

    st.caption(
        "NGO Donation Insight & Thank-You Writer | "
        "Powered by Streamlit, Pandas and Groq AI"
    )

else:

    st.info(
        "Upload donations.csv or enable the sample dataset "
        "to start using the application."
    )
