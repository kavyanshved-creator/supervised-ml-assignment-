"""Load saved fest_model.json and predict attendance for 3 sample students."""

import json


def load_model(filepath="fest_model.json"):
    """Load the saved threshold model parameters from JSON."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_student(model_info, hostel_distance_km, reg_days_before):
    """Predict 1 (will attend) or 0 (will not attend) for a single student."""
    features = {
        "hostel_distance_km": hostel_distance_km,
        "reg_days_before": reg_days_before,
    }
    val = features[model_info["feature"]]
    if model_info["direction"] == "le":
        return 1 if val <= model_info["threshold"] else 0
    return 1 if val >= model_info["threshold"] else 0


def main():
    model_info = load_model("fest_model.json")
    students = [
        (2, 3),
        (7, 10),
        (12, 25),
    ]

    print(
        f"Loaded model: feature={model_info['feature']}, "
        f"direction={model_info['direction']}, threshold={model_info['threshold']:.2f}"
    )
    for dist_km, days_before in students:
        pred = predict_student(model_info, dist_km, days_before)
        label = "Attended (1)" if pred == 1 else "Not Attended (0)"
        print(f"Student ({dist_km} km, {days_before} days) -> {label}")


if __name__ == "__main__":
    main()
