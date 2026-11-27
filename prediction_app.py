#!/usr/bin/env python3
"""Customer subscription prediction application.

Loads the selected Logistic Regression model and fitted StandardScaler saved by
Customer_Subscription_Capstone.ipynb, accepts one customer record and displays
the predicted subscription outcome with its probability.

Examples:
    python3 prediction_app.py
    python3 prediction_app.py --age 28 --income 1200000 --internet-usage 45 \
        --previous-contacts 3 --contact-duration 8 --engagement-score 7
    python3 prediction_app.py --interactive
"""

from pathlib import Path
import argparse

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "selected_model.joblib"
SCALER_PATH = BASE_DIR / "scaler.joblib"

FEATURES = [
    "Age",
    "Monthly_Income",
    "Internet_Usage",
    "Previous_Contacts",
    "Contact_Duration",
    "Engagement_Score",
]

# Values from the capstone specification's deployment demonstration.
DEMO_CUSTOMER = {
    "age": 28,
    "monthly_income": 1_200_000,
    "internet_usage": 45,
    "previous_contacts": 3,
    "contact_duration": 8,
    "engagement_score": 7,
}


def parse_income(value):
    """Accept monthly income with or without thousands separators."""
    return int(str(value).replace(",", "").strip())


def load_artifacts():
    """Load the selected model and fitted preprocessing scaler."""
    missing = [str(path) for path in (MODEL_PATH, SCALER_PATH) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing saved artifact(s): "
            + ", ".join(missing)
            + ". Run Customer_Subscription_Capstone.ipynb or capstone_project.py first."
        )
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def predict_subscription(
    age,
    monthly_income,
    internet_usage,
    previous_contacts,
    contact_duration,
    engagement_score,
    model=None,
    scaler=None,
):
    """Return class and probability for one new customer record."""
    if model is None or scaler is None:
        model, scaler = load_artifacts()

    if not 1 <= engagement_score <= 10:
        raise ValueError("Engagement_Score must be between 1 and 10.")

    customer = pd.DataFrame(
        [
            {
                "Age": int(age),
                "Monthly_Income": int(monthly_income),
                "Internet_Usage": float(internet_usage),
                "Previous_Contacts": int(previous_contacts),
                "Contact_Duration": float(contact_duration),
                "Engagement_Score": float(engagement_score),
            }
        ],
        columns=FEATURES,
    )

    customer_scaled = scaler.transform(customer)
    prediction = int(model.predict(customer_scaled)[0])
    probability_subscribed = float(model.predict_proba(customer_scaled)[0, 1])

    return {
        "prediction": prediction,
        "label": "Subscribed" if prediction == 1 else "Not subscribed",
        "probability_subscribed": probability_subscribed,
        "probability_not_subscribed": 1.0 - probability_subscribed,
    }


def interactive_customer():
    """Prompt for one customer record using the original feature names."""
    print("Enter customer information:")
    return {
        "age": int(input("Age: ")),
        "monthly_income": parse_income(input("Monthly_Income (UGX): ")),
        "internet_usage": float(input("Internet_Usage (GB): ")),
        "previous_contacts": int(input("Previous_Contacts: ")),
        "contact_duration": float(input("Contact_Duration (minutes): ")),
        "engagement_score": float(input("Engagement_Score (1-10): ")),
    }


def display_result(customer, result):
    """Print the customer record and prediction in readable tables."""
    print("\nCustomer information")
    width = max(len(name) for name in customer)
    for name, value in customer.items():
        print(f"{name:>{width}}: {value}")

    output_table = pd.DataFrame(
        [
            {"Output": "Predicted class", "Value": f"{result['prediction']} - {result['label']}"},
            {
                "Output": "Probability of subscription",
                "Value": f"{result['probability_subscribed']:.4f} ({result['probability_subscribed'] * 100:.2f}%)",
            },
            {
                "Output": "Probability of non-subscription",
                "Value": f"{result['probability_not_subscribed']:.4f} ({result['probability_not_subscribed'] * 100:.2f}%)",
            },
        ]
    )
    print("\nPrediction result")
    print(output_table.to_string(index=False))


def build_parser():
    parser = argparse.ArgumentParser(
        description="Predict customer subscription using the saved capstone model."
    )
    parser.add_argument("--age", type=int, default=DEMO_CUSTOMER["age"], help="Customer age in years")
    parser.add_argument(
        "--income",
        "--monthly-income",
        dest="monthly_income",
        type=parse_income,
        default=DEMO_CUSTOMER["monthly_income"],
        help="Monthly income in UGX (commas allowed)",
    )
    parser.add_argument(
        "--internet-usage",
        type=float,
        default=DEMO_CUSTOMER["internet_usage"],
        help="Monthly internet usage in GB",
    )
    parser.add_argument(
        "--previous-contacts",
        type=int,
        default=DEMO_CUSTOMER["previous_contacts"],
        help="Number of previous marketing contacts",
    )
    parser.add_argument(
        "--contact-duration",
        type=float,
        default=DEMO_CUSTOMER["contact_duration"],
        help="Duration of most recent interaction in minutes",
    )
    parser.add_argument(
        "--engagement-score",
        type=float,
        default=DEMO_CUSTOMER["engagement_score"],
        help="Customer engagement score from 1 to 10",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt for customer values instead of using command-line arguments",
    )
    return parser


def main():
    args = build_parser().parse_args()
    customer = interactive_customer() if args.interactive else {
        "age": args.age,
        "monthly_income": args.monthly_income,
        "internet_usage": args.internet_usage,
        "previous_contacts": args.previous_contacts,
        "contact_duration": args.contact_duration,
        "engagement_score": args.engagement_score,
    }

    model, scaler = load_artifacts()
    result = predict_subscription(**customer, model=model, scaler=scaler)
    display_result(customer, result)


if __name__ == "__main__":
    main()
