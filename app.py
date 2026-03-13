from flask import Flask, render_template, request
from model import slr_model, mlr_model, poly_model, poly, log_model, knn_model

app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    algorithm_id = request.form['algorithm']
    # Mapping for display names
    algo_names = {
        "SLR": "Simple Linear Regression",
        "MLR": "Multiple Linear Regression",
        "POLY": "Polynomial Regression",
        "LOGISTIC": "Logistic Regression",
        "KNN": "K-Nearest Neighbors"
    }
    
    # Mapping for clear prediction targets
    algo_targets = {
        "SLR": "Predicted Academic Score",
        "MLR": "Estimated Property Value",
        "POLY": "Manufacturing Quality Rating",
        "LOGISTIC": "Purchase Decision Likelihood",
        "KNN": "Diabetes Susceptibility"
    }

    algorithm_name = algo_names.get(algorithm_id, "Unknown Algorithm")
    target_label = algo_targets.get(algorithm_id, "Prediction Result")
    inputs = {}

    try:
        if algorithm_id == "SLR":
            val = request.form.get('hours', 0)
            hours = float(val) if val else 0.0
            if hours < 0 or hours > 24:
                return render_template("result.html", error="Hours studied must be between 0 and 24.")
            inputs["Hours Studied"] = hours
            result = slr_model.predict([[hours]])

        elif algorithm_id == "MLR":
            sqft = float(request.form.get('sqft', 0))
            bedrooms = float(request.form.get('bedrooms', 0))
            if sqft <= 0 or bedrooms < 0:
                return render_template("result.html", error="Invalid house metrics. Please enter positive values.")
            inputs["Square Footage"] = sqft
            inputs["Bedrooms"] = bedrooms
            result = mlr_model.predict([[sqft, bedrooms]])

        elif algorithm_id == "POLY":
            temp = float(request.form.get('temperature', 0))
            if temp < 0: # Assuming Kelvin or just a specific manufacturing range
                return render_template("result.html", error="Temperature cannot be negative in this process context.")
            inputs["Temperature (°C)"] = temp
            result = poly_model.predict(poly.transform([[temp]]))

        elif algorithm_id == "LOGISTIC":
            age = float(request.form.get('age', 0))
            salary = float(request.form.get('salary', 0))
            if age <= 0 or salary < 0:
                return render_template("result.html", error="Age and Salary must be realistic positive numbers.")
            inputs["Age"] = age
            inputs["Estimated Salary"] = salary
            result = log_model.predict([[age, salary]])

        elif algorithm_id == "KNN":
            field_names = [
                'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
            ]
            features = []
            for name in field_names:
                val = float(request.form.get(name, 0))
                if val < 0:
                    return render_template("result.html", error=f"Physical metric '{name}' cannot be negative.")
                features.append(val)
                inputs[name] = val
            result = knn_model.predict([features])

        else:
            return render_template("result.html", error="Invalid algorithm selected")

        # Process prediction value
        try:
            # handle numpy arrays
            if hasattr(result, "tolist"):
                result = result.tolist()[0]
            
            # format numeric results
            try:
                num = float(result)
                # Apply logical constraints to regression outputs (no negative prices/scores)
                if algorithm_id in ["SLR", "MLR", "POLY"]:
                    num = max(0, num)
                
                # for classification, maybe just return the integer class
                if algorithm_id in ["LOGISTIC", "KNN"]:
                    result_display = "YES" if int(num) == 1 else "NO"
                else:
                    result_display = f"{num:,.2f}"
            except (ValueError, TypeError):
                result_display = str(result)
        except Exception as e:
            result_display = str(result)

        return render_template("result.html", 
                             prediction=result_display, 
                             algorithm=algorithm_name, 
                             target_label=target_label,
                             inputs=inputs)

    except Exception as e:
        return render_template("result.html", error=f"Error in prediction: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)