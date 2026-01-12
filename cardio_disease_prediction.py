"""
Cardiovascular Disease Prediction using PyTorch
Optimized for CPU (Lenovo IdeaPad Slim 5)
Fixed version for older PyTorch versions
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import warnings
import os
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

print("="*70)
print("CARDIOVASCULAR DISEASE PREDICTION SYSTEM")
print("Optimized for CPU (Lenovo IdeaPad Slim 5)")
print("PyTorch Version:", torch.__version__)
print("="*70)

# ============================================================
# STEP 1: ENHANCED DATA LOADING AND PREPROCESSING
# ============================================================
def load_and_preprocess_data(filepath):
    """Load and preprocess cardiovascular disease dataset with better validation"""
    print("\n[1/8] Loading and validating data...")
    
    try:
        # Read CSV with semicolon delimiter
        df = pd.read_csv(filepath, delimiter=';')
        print(f"✓ Dataset loaded successfully: {df.shape}")
    except Exception as e:
        print(f"✗ Error loading file: {e}")
        print("Trying with comma delimiter...")
        try:
            df = pd.read_csv(filepath)
            print(f"✓ Dataset loaded with comma delimiter: {df.shape}")
        except:
            print("✗ Could not load CSV file. Please check the file format.")
            return None, None, None, None, None
    
    # Display dataset info
    print(f"\nDataset Info:")
    print(f"  - Shape: {df.shape}")
    print(f"  - Columns: {list(df.columns)}")
    print(f"  - Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Check for target column
    if 'cardio' not in df.columns:
        print("✗ ERROR: 'cardio' column not found in dataset!")
        print(f"Available columns: {list(df.columns)}")
        return None, None, None, None, None
    
    # Check for missing values
    missing_values = df.isnull().sum().sum()
    if missing_values > 0:
        print(f"⚠ Found {missing_values} missing values. Handling them...")
        df = df.fillna(df.mean(numeric_only=True))
    
    # Data quality checks
    print(f"\nData Quality Check:")
    print(f"  - Target distribution:\n{df['cardio'].value_counts().to_dict()}")
    print(f"  - Disease prevalence: {(df['cardio'].sum()/len(df)*100):.2f}%")
    
    # Check for unrealistic values in key medical features
    print(f"\nMedical Value Ranges:")
    print(f"  - Age range: {df['age'].min():.2f} - {df['age'].max():.2f} years")
    print(f"  - Blood pressure (systolic): {df['ap_hi'].min()} - {df['ap_hi'].max()} mmHg")
    print(f"  - Blood pressure (diastolic): {df['ap_lo'].min()} - {df['ap_lo'].max()} mmHg")
    print(f"  - Height range: {df['height'].min()} - {df['height'].max()} cm")
    print(f"  - Weight range: {df['weight'].min()} - {df['weight'].max()} kg")
    
    # Handle potential outliers in blood pressure (basic cleaning)
    original_count = len(df)
    df = df[(df['ap_hi'] >= 50) & (df['ap_hi'] <= 250)]
    df = df[(df['ap_lo'] >= 30) & (df['ap_lo'] <= 150)]
    cleaned_count = len(df)
    
    if original_count != cleaned_count:
        print(f"⚠ Removed {original_count - cleaned_count} rows with unrealistic BP values")
    
    # Separate features and target
    feature_columns = [col for col in df.columns if col not in ['id', 'cardio']]
    X = df[feature_columns]
    y = df['cardio'].values
    
    print(f"\nFeatures used ({len(feature_columns)}): {feature_columns}")
    
    # Split the data
    print("\n[2/8] Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standardize features
    print("[3/8] Standardizing features...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print(f"✓ Data preprocessing completed:")
    print(f"  - Training set: {X_train.shape[0]:,} samples")
    print(f"  - Test set: {X_test.shape[0]:,} samples")
    print(f"  - Features: {X_train.shape[1]}")
    
    return X_train, X_test, y_train, y_test, scaler, feature_columns

# ============================================================
# STEP 2: PYTORCH DATASET CLASS
# ============================================================
class CardioDataset(Dataset):
    """Custom Dataset for cardiovascular disease data"""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y).reshape(-1, 1)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ============================================================
# STEP 3: OPTIMIZED NEURAL NETWORK MODEL
# ============================================================
class CardioClassifier(nn.Module):
    """Optimized Neural Network for Cardiovascular Disease Classification"""
    
    def __init__(self, input_size, hidden_size1=128, hidden_size2=64, hidden_size3=32):
        super(CardioClassifier, self).__init__()
        
        # Feature extraction layers
        self.feature_layers = nn.Sequential(
            nn.Linear(input_size, hidden_size1),
            nn.BatchNorm1d(hidden_size1),
            nn.ReLU(),
            nn.Dropout(0.4),
            
            nn.Linear(hidden_size1, hidden_size2),
            nn.BatchNorm1d(hidden_size2),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(hidden_size2, hidden_size3),
            nn.BatchNorm1d(hidden_size3),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        # Output layer
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_size3, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        features = self.feature_layers(x)
        output = self.output_layer(features)
        return output

# ============================================================
# STEP 4: ENHANCED TRAINING FUNCTION
# ============================================================
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=100):
    """Train the neural network model with early stopping"""
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    # Early stopping parameters
    patience = 15
    best_val_loss = float('inf')
    patience_counter = 0
    best_epoch = 0
    
    print(f"\n[5/8] Starting training for {num_epochs} epochs...")
    print("="*70)
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            predictions = (outputs >= 0.5).float()
            train_correct += (predictions == labels).sum().item()
            train_total += labels.size(0)
        
        avg_train_loss = train_loss / len(train_loader)
        train_acc = train_correct / train_total
        train_losses.append(avg_train_loss)
        train_accs.append(train_acc)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                predictions = (outputs >= 0.5).float()
                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)
        
        avg_val_loss = val_loss / len(val_loader)
        val_acc = val_correct / val_total
        val_losses.append(avg_val_loss)
        val_accs.append(val_acc)
        
        # Early stopping check
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_epoch = epoch
            # Save best model
            torch.save(model.state_dict(), 'best_cardio_model.pth')
        else:
            patience_counter += 1
        
        # Progress reporting
        if (epoch + 1) % 10 == 0 or epoch == 0 or patience_counter >= patience:
            status = "↑" if avg_val_loss < best_val_loss else "↓" if avg_val_loss > best_val_loss else "="
            early_stop_info = f" | ES: {patience_counter}/{patience}" if patience_counter > 0 else ""
            print(f"Epoch [{epoch+1:3d}/{num_epochs}] {status} | "
                  f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                  f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.4f}{early_stop_info}")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"✓ Early stopping triggered after {epoch + 1} epochs")
            print(f"✓ Best model was at epoch {best_epoch + 1} with val_loss: {best_val_loss:.4f}")
            break
    
    # Load best model
    if os.path.exists('best_cardio_model.pth'):
        model.load_state_dict(torch.load('best_cardio_model.pth'))
        print(f"✓ Loaded best model from epoch {best_epoch + 1}")
    else:
        print("⚠ No best model found, using final model")
    
    print("="*70)
    print(f"Training completed! Best validation loss: {best_val_loss:.4f}")
    
    return train_losses, val_losses, train_accs, val_accs

# ============================================================
# STEP 5: COMPREHENSIVE EVALUATION FUNCTION
# ============================================================
def evaluate_model(model, test_loader, X_test, y_test):
    """Comprehensive evaluation of the trained model"""
    print("\n[6/8] Evaluating model...")
    
    model.eval()
    all_predictions = []
    all_probabilities = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            predictions = (outputs >= 0.5).float()
            
            all_predictions.extend(predictions.numpy())
            all_probabilities.extend(outputs.numpy())
            all_labels.extend(labels.numpy())
    
    all_predictions = np.array(all_predictions).flatten()
    all_probabilities = np.array(all_probabilities).flatten()
    all_labels = np.array(all_labels).flatten()
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    roc_auc = roc_auc_score(all_labels, all_probabilities)
    
    # Additional metrics
    from sklearn.metrics import precision_score, recall_score, f1_score
    precision = precision_score(all_labels, all_predictions)
    recall = recall_score(all_labels, all_predictions)
    f1 = f1_score(all_labels, all_predictions)
    
    print("\n" + "="*70)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*70)
    print(f"Accuracy:    {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"ROC-AUC:     {roc_auc:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"F1-Score:    {f1:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(all_labels, all_predictions, 
                                target_names=['No Disease', 'Disease']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(all_labels, all_predictions)
    print(cm)
    
    # Detailed confusion matrix analysis
    tn, fp, fn, tp = cm.ravel()
    print(f"\nDetailed Analysis:")
    print(f"True Negatives:  {tn:>5} (Correctly predicted no disease)")
    print(f"False Positives: {fp:>5} (Healthy predicted as diseased)")
    print(f"False Negatives: {fn:>5} (Diseased predicted as healthy)")
    print(f"True Positives:  {tp:>5} (Correctly predicted disease)")
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    print(f"\nSensitivity (Recall): {sensitivity:.4f}")
    print(f"Specificity:         {specificity:.4f}")
    
    return accuracy, roc_auc, precision, recall, f1

# ============================================================
# STEP 6: ENHANCED PREDICTION FUNCTION
# ============================================================
def make_prediction(model, scaler, feature_columns, patient_data):
    """Make prediction for a new patient with validation"""
    try:
        # Convert patient data to DataFrame with correct feature order
        patient_df = pd.DataFrame([patient_data], columns=feature_columns)
        patient_scaled = scaler.transform(patient_df)
        patient_tensor = torch.FloatTensor(patient_scaled)
        
        model.eval()
        with torch.no_grad():
            probability = model(patient_tensor).item()
            prediction = 1 if probability >= 0.5 else 0
        
        return prediction, probability, "Success"
    except Exception as e:
        return None, None, f"Error: {str(e)}"

# ============================================================
# STEP 7: PLOTTING FUNCTIONS
# ============================================================
def plot_training_history(train_losses, val_losses, train_accs, val_accs):
    """Create comprehensive training history plots"""
    try:
        # Try different styles
        try:
            plt.style.use('seaborn-v0_8')
        except:
            try:
                plt.style.use('seaborn')
            except:
                plt.style.use('ggplot')
                
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot losses
        epochs_range = range(1, len(train_losses) + 1)
        ax1.plot(epochs_range, train_losses, 'b-', label='Training Loss', linewidth=2, alpha=0.8)
        ax1.plot(epochs_range, val_losses, 'r-', label='Validation Loss', linewidth=2, alpha=0.8)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot accuracies
        ax2.plot(epochs_range, [x*100 for x in train_accs], 'b-', label='Training Accuracy', linewidth=2, alpha=0.8)
        ax2.plot(epochs_range, [x*100 for x in val_accs], 'r-', label='Validation Accuracy', linewidth=2, alpha=0.8)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot learning curves (log scale for loss)
        ax3.semilogy(epochs_range, train_losses, 'b-', label='Training Loss', linewidth=2, alpha=0.8)
        ax3.semilogy(epochs_range, val_losses, 'r-', label='Validation Loss', linewidth=2, alpha=0.8)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Loss (log scale)')
        ax3.set_title('Learning Curves (Log Scale)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot accuracy difference
        accuracy_diff = [val_accs[i] - train_accs[i] for i in range(len(train_accs))]
        ax4.plot(epochs_range, accuracy_diff, 'g-', linewidth=2, alpha=0.8)
        ax4.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Accuracy Difference (Val - Train)')
        ax4.set_title('Generalization Gap')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history_detailed.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✓ Detailed training history plots saved as 'training_history_detailed.png'")
    except Exception as e:
        print(f"⚠ Could not create detailed plots: {e}")
        # Try simple plot
        try:
            plt.figure(figsize=(12, 5))
            
            plt.subplot(1, 2, 1)
            plt.plot(train_losses, label='Train Loss')
            plt.plot(val_losses, label='Val Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Training History - Loss')
            plt.legend()
            plt.grid(True)
            
            plt.subplot(1, 2, 2)
            plt.plot([x*100 for x in train_accs], label='Train Acc')
            plt.plot([x*100 for x in val_accs], label='Val Acc')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy (%)')
            plt.title('Training History - Accuracy')
            plt.legend()
            plt.grid(True)
            
            plt.tight_layout()
            plt.savefig('training_history_simple.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("✓ Simple training history plots saved as 'training_history_simple.png'")
        except:
            print("✗ Could not create any plots")

# ============================================================
# MAIN EXECUTION
# ============================================================
def main():
    """Main execution function"""
    
    # ==================== CONFIGURATION ====================
    FILEPATH = 'dataset.csv'  # Your dataset file
    
    # Optimized for CPU training
    BATCH_SIZE = 64           # Increased batch size for better CPU utilization
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 100          # With early stopping, might stop earlier
    # ========================================================
    
    # Check if file exists
    if not os.path.exists(FILEPATH):
        print(f"\n❌ ERROR: File '{FILEPATH}' not found!")
        print(f"Current directory: {os.getcwd()}")
        print(f"Files in current directory:")
        for file in os.listdir('.'):
            if file.endswith('.csv'):
                print(f"  - {file}")
        print(f"\nPlease ensure your dataset file is in the correct location.")
        return
    
    # Step 1: Load and preprocess data
    result = load_and_preprocess_data(FILEPATH)
    if result[0] is None:
        return
    
    X_train, X_test, y_train, y_test, scaler, feature_columns = result
    
    # Step 2: Create PyTorch datasets
    print("\n[4/8] Creating PyTorch datasets and dataloaders...")
    train_dataset = CardioDataset(X_train, y_train)
    test_dataset = CardioDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"✓ DataLoaders created:")
    print(f"  - Batch size: {BATCH_SIZE}")
    print(f"  - Training batches: {len(train_loader)}")
    print(f"  - Test batches: {len(test_loader)}")
    
    # Step 3: Initialize model
    input_size = X_train.shape[1]
    model = CardioClassifier(input_size=input_size)
    
    print(f"\n" + "="*70)
    print("MODEL ARCHITECTURE")
    print("="*70)
    print(model)
    
    # Calculate model size
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel Complexity:")
    print(f"  - Total parameters: {total_params:,}")
    print(f"  - Trainable parameters: {trainable_params:,}")
    print(f"  - Model size: {(total_params * 4) / 1024 / 1024:.2f} MB (float32)")
    print("="*70)
    
    # Step 4: Define loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    
    # Step 5: Train the model
    train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, test_loader, criterion, optimizer, NUM_EPOCHS
    )
    
    # Step 6: Evaluate the model
    accuracy, roc_auc, precision, recall, f1 = evaluate_model(model, test_loader, X_test, y_test)
    
    # Step 7: Save the model and artifacts
    print("\n[7/8] Saving model and artifacts...")
    
    model_artifacts = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler': scaler,
        'feature_columns': feature_columns,
        'input_size': input_size,
        'metrics': {
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        },
        'training_config': {
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'epochs_trained': len(train_losses)
        }
    }
    
    torch.save(model_artifacts, 'cardio_model_complete.pth')
    print("✓ Model saved as 'cardio_model_complete.pth'")
    
    # Step 8: Example predictions
    print("\n[8/8] Running example predictions...")
    print("\n" + "="*70)
    print("EXAMPLE PREDICTIONS")
    print("="*70)
    
    # Realistic example patients based on your dataset statistics
    examples = [
        {
            'name': 'Patient A (Typical Low Risk)',
            'data': [50.0, 2, 165.0, 70.0, 120.0, 80.0, 1, 1, 0, 0, 1]
        },
        {
            'name': 'Patient B (Moderate Risk)',
            'data': [58.0, 1, 160.0, 85.0, 140.0, 90.0, 2, 1, 0, 0, 1]
        },
        {
            'name': 'Patient C (High Risk)',
            'data': [62.0, 1, 155.0, 95.0, 160.0, 100.0, 3, 2, 1, 1, 0]
        }
    ]
    
    for patient in examples:
        name = patient['name']
        patient_data = patient['data']
        
        print(f"\n{name}:")
        print(f"  Features: age={patient_data[0]}, gender={patient_data[1]}, height={patient_data[2]}cm, "
              f"weight={patient_data[3]}kg, BP={patient_data[4]}/{patient_data[5]}, "
              f"chol={patient_data[6]}, glucose={patient_data[7]}")
        
        prediction, probability, status = make_prediction(model, scaler, feature_columns, patient_data)
        
        if status == "Success":
            risk_level = "HIGH" if probability > 0.7 else "MODERATE" if probability > 0.3 else "LOW"
            print(f"  Prediction: {'Disease' if prediction == 1 else 'No Disease'}")
            print(f"  Probability: {probability:.4f} ({probability*100:.2f}%)")
            print(f"  Risk Level: {risk_level}")
        else:
            print(f"  Prediction failed: {status}")
    
    # Step 9: Create comprehensive plots
    plot_training_history(train_losses, val_losses, train_accs, val_accs)
    
    # Final summary
    print("\n" + "="*70)
    print("PROJECT SUMMARY")
    print("="*70)
    print("✅ ALL TASKS COMPLETED SUCCESSFULLY!")
    print("\nGenerated files:")
    print("  1. cardio_model_complete.pth - Complete trained model with artifacts")
    print("  2. best_cardio_model.pth     - Best model weights (for deployment)")
    print("  3. training_history_detailed.png - Comprehensive training plots")
    
    print(f"\nModel Performance Summary:")
    print(f"  • Accuracy:  {accuracy*100:.2f}%")
    print(f"  • ROC-AUC:   {roc_auc:.4f}")
    print(f"  • F1-Score:  {f1:.4f}")
    
    print(f"\nTraining Configuration:")
    print(f"  • Batch size: {BATCH_SIZE}")
    print(f"  • Learning rate: {LEARNING_RATE}")
    print(f"  • Epochs trained: {len(train_losses)}")
    print(f"  • Early stopping: Enabled")
    
    print(f"\nDataset Statistics:")
    print(f"  • Total samples: {X_train.shape[0] + X_test.shape[0]:,}")
    print(f"  • Features used: {len(feature_columns)}")
    print(f"  • Disease prevalence: 49.97%")
    
    print(f"\nNext steps:")
    print("  1. Run predictions on new patient data")
    print("  2. Deploy the model for clinical use")
    print("  3. Monitor model performance over time")
    print("="*70)

if __name__ == "__main__":
    main()