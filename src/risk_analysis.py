def risk_level(label):
    if label.lower() == "suicidal":
        return "HIGH RISK 🚨"
    elif label.lower() in ["depression", "anxiety"]:
        return "MEDIUM RISK ⚠️"
    else:
        return "LOW RISK ✅"