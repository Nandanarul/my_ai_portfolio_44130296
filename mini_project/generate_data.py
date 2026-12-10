
import os
import random
import pandas as pd
from datetime import datetime, timedelta

# Make results reproducible
random.seed(42)

# Create data folder
os.makedirs("data", exist_ok=True)

campaigns = [
    "Education",
    "Healthcare",
    "Food Relief",
    "Disaster Relief",
    "Environment",
    "Women Empowerment"
]

donor_types = ["Individual", "Corporate"]

donors = [f"D-{i:03d}" for i in range(1, 61)]

records = []
donor_donation_count = {donor: 0 for donor in donors}

start_date = datetime(2025, 1, 1)

for i in range(1, 121):

    donor = random.choice(donors)
    donor_donation_count[donor] += 1

    first_time = (
        "Yes" if donor_donation_count[donor] == 1 else "No"
    )

    donor_type = random.choice(donor_types)

    amount = random.choice([
        250, 500, 750, 1000, 1500,
        2000, 2500, 5000, 7500, 10000
    ])

    # Add a large corporate donation for edge-case testing
    if i == 120:
        donor = "D-060"
        donor_type = "Corporate"
        amount = 1000000
        first_time = "Yes"

    campaign = random.choice(campaigns)

    # Include one missing campaign for testing
    if i == 119:
        campaign = ""

    donated_on = start_date + timedelta(
        days=random.randint(0, 699)
    )

    records.append({
        "donation_id": f"DON-{i:04d}",
        "donor_ref": donor,
        "campaign": campaign,
        "amount": amount,
        "donated_on": donated_on.strftime("%Y-%m-%d"),
        "donor_type": donor_type,
        "first_time": first_time
    })

# Create DataFrame
df = pd.DataFrame(records)

# Save CSV
output_file = "data/donations.csv"

df.to_csv(output_file, index=False)

print("=" * 45)
print("NGO DONATION DATASET CREATED SUCCESSFULLY!")
print("=" * 45)

print(f"File location: {output_file}")
print(f"Total records: {len(df)}")
print(f"Total donations: Rs. {df['amount'].sum():,.2f}")
print("\nDataset preview:")
print(df.head(10).to_string(index=False))

print("\nCampaign distribution:")
print(df["campaign"].value_counts(dropna=False))

print("\nDataset generation completed!")
