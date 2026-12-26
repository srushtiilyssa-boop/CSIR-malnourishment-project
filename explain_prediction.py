import numpy as np
import shap


def explain_prediction(model, X, feature_names):
    """
    Generate feature contributions for predictions.
    """

    try:
        explainer = shap.TreeExplainer(model)

        shap_values = explainer.shap_values(X)

        # Handle binary/multiclass output
        if isinstance(shap_values, list):
            predicted_class = model.predict(X)[0]
            shap_values_for_class = shap_values[int(predicted_class)]
        else:
            shap_values_for_class = shap_values

        contributions = np.asarray(
            shap_values_for_class[0]
        )

        explanation = []

        for feature, contribution, value in zip(
            feature_names,
            contributions,
            X.iloc[0].values
        ):

            explanation.append({
                "Feature": feature,
                "Value": value,
                "Contribution": float(contribution),
                "Impact": (
                    "Higher risk contribution"
                    if contribution > 0
                    else "Lower risk contribution"
                )
            })

        explanation = sorted(
            explanation,
            key=lambda x: abs(x["Contribution"]),
            reverse=True
        )

        return explanation

    except Exception as e:

        return {
            "error": str(e)
        }