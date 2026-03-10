import numpy as np
import matplotlib.pyplot as plt

# ============================================
# 1. GENERATE SYNTHETIC DATA
# ============================================
def generate_data(n_samples=100):
    """
    Generate synthetic house data
    Features: size (sq ft), bedrooms
    Target: price
    True relationship: price = 100*size + 50000*bedrooms + noise
    """
    np.random.seed(42)
    
    # Generate features
    size = np.random.uniform(500, 3000, n_samples)  # 500-3000 sq ft
    bedrooms = np.random.randint(1, 6, n_samples)    # 1-5 bedrooms
    
    # Generate target with some noise
    price = 100 * size + 50000 * bedrooms + np.random.normal(0, 25000, n_samples)
    
    # Combine into feature matrix
    X = np.column_stack([size, bedrooms])
    y = price
    
    return X, y

# ============================================
# 2. NORMALIZE DATA (IMPORTANT FOR GRADIENT DESCENT)
# ============================================
def normalize(X):
    """
    Normalize features using standardization: (X - mean) / std
    This helps gradient descent converge faster
    """
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    X_norm = (X - mean) / std
    return X_norm, mean, std

# ============================================
# 3. LINEAR REGRESSION CLASS
# ============================================
class LinearRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []
    
    def fit(self, X, y):
        """
        Train the model using gradient descent
        
        Formula: y_pred = X @ weights + bias
        Loss (MSE): (1/m) * sum((y_pred - y)^2)
        Gradients:
            dw = (2/m) * X.T @ (y_pred - y)
            db = (2/m) * sum(y_pred - y)
        Update:
            weights = weights - learning_rate * dw
            bias = bias - learning_rate * db
        """
        n_samples, n_features = X.shape
        
        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Gradient descent
        for i in range(self.n_iterations):
            # Forward pass: make predictions
            y_pred = self.predict(X)
            
            # Calculate loss (Mean Squared Error)
            loss = np.mean((y_pred - y) ** 2)
            self.loss_history.append(loss)
            
            # Backward pass: calculate gradients
            error = y_pred - y
            dw = (2 / n_samples) * (X.T @ error)
            db = (2 / n_samples) * np.sum(error)
            
            # Update parameters
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
            
            # Print progress every 100 iterations
            if (i + 1) % 100 == 0:
                print(f"Iteration {i+1}/{self.n_iterations}, Loss: {loss:.2f}")
        
        print("\n✅ Training Complete!")
        return self
    
    def predict(self, X):
        """
        Make predictions using learned parameters
        Formula: y = X @ weights + bias
        """
        return X @ self.weights + self.bias
    
    def score(self, X, y):
        """
        Calculate R² score (coefficient of determination)
        R² = 1 - (SS_res / SS_tot)
        """
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        return r2

# ============================================
# 4. MAIN EXECUTION
# ============================================
if __name__ == "__main__":
    print("=" * 50)
    print("NumPy Linear Regression - House Price Predictor")
    print("=" * 50)
    
    # Generate data
    print("\n📊 Generating synthetic data...")
    X, y = generate_data(n_samples=100)
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    print(f"Features: [Size (sq ft), Bedrooms]")
    print(f"\nFirst 5 samples:")
    for i in range(5):
        print(f"  House {i+1}: Size={X[i,0]:.0f} sq ft, Bedrooms={X[i,1]:.0f}, Price=${y[i]:,.0f}")
    
    # Normalize features
    print("\n🔧 Normalizing features...")
    X_norm, mean, std = normalize(X)
    
    # Train model
    print("\n🚀 Training model...")
    print("-" * 50)
    model = LinearRegression(learning_rate=0.01, n_iterations=1000)
    model.fit(X_norm, y)
    
    # Evaluate model
    print("\n📈 Model Evaluation:")
    print("-" * 50)
    r2 = model.score(X_norm, y)
    print(f"R² Score: {r2:.4f}")
    print(f"Final Loss (MSE): {model.loss_history[-1]:.2f}")
    print(f"\nLearned Parameters:")
    print(f"  Weight[0] (Size): {model.weights[0]:.2f}")
    print(f"  Weight[1] (Bedrooms): {model.weights[1]:.2f}")
    print(f"  Bias: {model.bias:.2f}")
    
    # Make predictions on test samples
    print("\n🎯 Sample Predictions:")
    print("-" * 50)
    test_samples = X[:5]
    test_samples_norm = (test_samples - mean) / std
    predictions = model.predict(test_samples_norm)
    
    for i in range(5):
        actual = y[i]
        pred = predictions[i]
        error = abs(pred - actual)
        print(f"House {i+1}:")
        print(f"  Features: Size={test_samples[i,0]:.0f} sq ft, Bedrooms={test_samples[i,1]:.0f}")
        print(f"  Actual Price: ${actual:,.0f}")
        print(f"  Predicted Price: ${pred:,.0f}")
        print(f"  Error: ${error:,.0f}\n")
    
    # Plot results
    print("📊 Generating visualizations...")
    
    # Plot 1: Loss over iterations
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(model.loss_history, color='blue', linewidth=2)
    plt.xlabel('Iteration')
    plt.ylabel('Loss (MSE)')
    plt.title('Training Loss Over Time')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Predictions vs Actual
    plt.subplot(1, 3, 2)
    y_pred_all = model.predict(X_norm)
    plt.scatter(y, y_pred_all, alpha=0.6, color='green')
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', linewidth=2, label='Perfect Prediction')
    plt.xlabel('Actual Price ($)')
    plt.ylabel('Predicted Price ($)')
    plt.title('Predictions vs Actual Prices')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Residuals
    plt.subplot(1, 3, 3)
    residuals = y - y_pred_all
    plt.scatter(y_pred_all, residuals, alpha=0.6, color='purple')
    plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
    plt.xlabel('Predicted Price ($)')
    plt.ylabel('Residuals ($)')
    plt.title('Residual Plot')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('linear_regression_results.png', dpi=300, bbox_inches='tight')
    print("✅ Saved visualization as 'linear_regression_results.png'")
    plt.show()
    
    print("\n" + "=" * 50)
    print("🎉 Done! You've built Linear Regression from scratch!")
    print("=" * 50)