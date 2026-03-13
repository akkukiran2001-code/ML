from model import (
    slr_model,
    mlr_model,
    poly_model,
    poly,
    log_model,
    knn_model,
)

# make a quick smoke check for each imported model
print("SLR output", slr_model.predict([[5]]))
print("MLR output", mlr_model.predict([[1000, 3]]))
print("POLY output", poly_model.predict(poly.transform([[20]])))
print("LOGISTIC output", log_model.predict([[25, 50000]]))
# there are 8 predictor columns in the diabetesknn dataset (Outcome dropped)
print("KNN output", knn_model.predict([[1,2,3,4,5,6,7,8]]))
print("Models trained successfully!")