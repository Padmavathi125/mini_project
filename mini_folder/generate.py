
import pandas as pd
import numpy as np
import random
from pathlib import Path
from datetime import datetime, timedelta

# For reproducible dataset generation
random.seed(42)
np.random.seed(42)

# Number of insurance claims
num_records = 100

# Insurance policy types
policy_types = ["Motor", "Health", "Home"]

# Sample documents submitted by claimants
documents_list = {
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

# Sample incident descriptions
descriptions = [
    "Vehicle damaged in a road accident.",
    "Patient admitted to hospital due to severe fever.",
    "House damaged due to heavy rainfall.",
    "Car collided with another vehicle.",
    "Medical treatment required after an accident.",
    "Property suffered damage due to a fire incident.",
    "Vehicle damaged while parked outside.",
    "Patient underwent emergency surgery.",
    "Water leakage caused damage to the house.",
    "Claimant reported unexpected medical expenses."
]

claims = []

start_date = datetime(2025, 1, 1)

for i in range(num_records):

    policy = random.choice(policy_types)

    # Generate incident date
    incident_date = start_date + timedelta(
        days=random.randint(0, 350)
    )

    # Generate filed date
    filed_date = incident_date + timedelta(
        days=random.randint(1, 30)
    )

    # Select submitted documents
    available_documents = documents_list[policy]

    submitted_documents = random.sample(
        available_documents,
        k=random.randint(1, len(available_documents))
    )

    claims.append({
        "claim_id": f"CLM{1001 + i}",
        "policy_type": policy,
        "claim_amount": round(
            float(np.random.uniform(5000, 500000)), 2
        ),
        "incident_date": incident_date.strftime("%Y-%m-%d"),
        "filed_date": filed_date.strftime("%Y-%m-%d"),
        "documents": "; ".join(submitted_documents),
        "description": random.choice(descriptions)
    })

# Add an edge case: claim filed before incident date
claims[0]["filed_date"] = (
    datetime.strptime(
        claims[0]["incident_date"], "%Y-%m-%d"
    ) - timedelta(days=5)
).strftime("%Y-%m-%d")

# Convert to DataFrame
df = pd.DataFrame(claims)

# Create data folder if it doesn't exist
data_folder = Path(__file__).resolve().parent / "data"
data_folder.mkdir(parents=True, exist_ok=True)

# Save CSV file
output_path = data_folder / "claims.csv"
df.to_csv(output_path, index=False)

print("Insurance claims dataset generated successfully!")
print(f"Total records: {len(df)}")
print(f"Saved location: {output_path}")
print("\nDataset Preview:")
print(df.head())
