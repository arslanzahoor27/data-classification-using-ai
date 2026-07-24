from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, f1_score

def run_ml_pipeline():
    print("Loading Iris Dataset...")
    iris = load_iris()
    X = iris.data
    y = iris.target

    print("Splitting data into Training and Testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Training KNN Model...")
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train_scaled, y_train)
    
    print("Making Predictions...")
    predictions = model.predict(X_test_scaled)
    
    print("Evaluating Model...")
    cm = confusion_matrix(y_test, predictions)
    f1 = f1_score(y_test, predictions, average='weighted')
    
    print("\n--- RESULTS ---")
    print(f"Confusion Matrix:\n{cm}")
    print(f"F1 Score: {f1:.4f}")

if __name__ == "__main__":
    run_ml_pipeline()