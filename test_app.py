from app import model


def test_model_prediction():
    prediction = model.predict([[5.1, 3.5, 1.4, 0.2]])

    assert prediction[0] == 0


def test_model_output():
    prediction = model.predict([[6.0, 3.0, 4.5, 1.5]])

    assert prediction[0] in [0, 1, 2]