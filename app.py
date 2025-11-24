import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("dataset/labels.csv")   
label_map = {
    0: "Speed is 5",
    1: "Max Speed is 15",
    2: "Max Speed is 30",
    3: "Max Speed is 40",
    4: "Max Speed is 50",
    5: "Max Speed is 60",
    6: "Max Speed is 70",
    7: "Max Speed is 80",
    8: "Don't go Straight and Left",
    9: "Don't go Straight and Right",
    10: "Don't go Straight",
    11: "Don't turn Left",
    12: "Don't turn Left and Right",
    13: "Don't turn Right",
    14: "No Overtaking",
    15: "Don't take U-turn",
    16: "Car is not allowed",
    17: "No Horn",
    18: "Max speed is 40",
    19: "Max speed is 50",
    20: "Go Straight and Left only",
    21: "Go only straight",
    22: "Turn Left",
    23: "Turn only Left and Right",
    24: "Turn only Right",
    25: "keep left",
    26: "Keep right ",
    27: "Circle",
    28: "Car is allowed",
    29: "Horn allowed",
    30: "Cycle is allowed",
    31: "Take U-turn",
    32: "2 way Lane",
    33: "Traffic Lights",
    34: "Warning",
    35: "Zebra Crossing",
    36: "Cycle allowed",
    37: "School",
    38: "Warning sign for right turn",
    39: "Warning sign for left turn",
    40: "Slope",
    41: "Slope climb",
    42: "Reduce speed",
    43: "There is way at straight, behind and Right",
    44: "There is way at straight, behind and Left",
    45: "Hotel",
    46: "Double curve road",
    47: "Train",
    48: "Man at work",
    49: "Speed bump",
    50: "Road block",
    51: "Street Vendur",
    52: "STOP",
    53: "Must Follow Instruction",
    54: "No Stopping",
    55: "No Entry",
    56: "Give way",
    57: "No Entry"
}

X = data[['width', 'height', 'x1', 'y1', 'x2', 'y2']]
y = data['category']

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=4500, random_state=42, shuffle=True)

model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(X_train, y_train)

print("✅ Model trained successfully..!!")


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred) * 100

print("\n--- Traffic Sign Prediction ---")


img_path = input("Enter image path: ")
w = float(input("Enter width: "))
h = float(input("Enter height: "))
x1 = float(input("Enter x1: "))
y1 = float(input("Enter y1: "))
x2 = float(input("Enter x2: "))
y2 = float(input("Enter y2: "))

new_data = pd.DataFrame([[w, h, x1, y1, x2, y2]],
                        columns=['width', 'height', 'x1', 'y1', 'x2', 'y2'])

pred_category = model.predict(new_data)[0]
prob = model.predict_proba(new_data).max() * 100
pred_label = label_map.get(pred_category, "Unknown Sign")

print("\n🖼️ Image Path:", img_path)
print(f"📊 Predicted Category: {pred_category}")
print(f"🟢 Meaning: {pred_label}")
print(f"🎯 Prediction Confidence: {prob:.2f}%")
print(f"📈 Model Accuracy: {accuracy:.2f}%")