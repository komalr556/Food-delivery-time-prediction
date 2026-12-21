# Food Delivery Time Prediction

This project predicts the estimated time required to deliver a food order based on different factors such as delivery distance, weather, traffic conditions, vehicle type, preparation time, and courier experience.

The project uses a Random Forest Regression model for prediction and Streamlit to build an interactive web application.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit

## Features

- Predicts food delivery time in minutes.
- Takes delivery-related details as input.
- Uses a trained Random Forest Regression model.
- Displays the estimated delivery time along with order details.
- Provides a simple interface for making predictions.

## Application Screenshots

### Home Page
![Application Home Page](screenshots/home.png)

### Prediction Result
![Prediction Result](screenshots/prediction.png)

## Dataset

The dataset used in this project contains information related to food delivery, including delivery distance, weather conditions, traffic level, time of day, vehicle type, food preparation time, and courier experience.

The dataset is stored in the `data` folder.

## Input Features

The model uses the following features to predict delivery time:

| Feature | Description |
|---|---|
| Distance | Delivery distance in kilometres |
| Weather | Weather conditions |
| Traffic Level | Traffic conditions |
| Time of Day | Time of order |
| Vehicle Type | Delivery vehicle |
| Preparation Time | Food preparation time in minutes |
| Courier Experience | Courier's experience in years |

## Project Structure

```text
Food-delivery-time-prediction/
│
├── main.py
├── model.ipynb
├── best_rf_model.pkl
├── label_encoders.pkl
├── requirements.txt
└── README.md
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/your-username/Food-delivery-time-prediction.git
```

**2. Move to the project directory**

```bash
cd Food-delivery-time-prediction
```

**3. Install the required libraries**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run main.py
```

The application will open in your browser.

## Machine Learning Model

Random Forest Regression is used to predict delivery time.

The model development process includes:

- Data preprocessing
- Exploratory Data Analysis
- Feature encoding
- Model training
- Hyperparameter tuning
- Model evaluation

The trained model and label encoders are saved as pickle files and loaded by the Streamlit application.

## Requirements

```text
streamlit
pandas
numpy
scikit-learn==1.6.1
```

## Future Improvements

- Improve prediction accuracy.
- Add more relevant delivery features.
- Deploy the application online.
