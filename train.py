import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from utils.model.jepa import CricketJEPA
from utils.data.dataloader import CricketDataProcessor,CricketSequenceDataset







# 4. Training Function
def train_jepa_model(model, train_loader, val_loader, epochs=50, lr=0.001):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # 
    criterion_regression = nn.MSELoss()
    #criterion_classification = nn.BCEWithLogitsLoss()
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        
        for sequences, targets in train_loader:
            sequences = sequences.to(device)
            targets = targets.to(device)
            
            # Forward pass
            predictions = model(sequences)
            
            # Split predictions into runs and wicket
            runs_pred = predictions[:, 0]
            rpo_pred = predictions[:, 1]
            
            # Split targets
            runs_target = targets[:, 0]
            rpo_target = targets[:, 1]
            
            # Calculate losses
            loss_runs = criterion_regression(runs_pred, runs_target)
            loss_rpo = criterion_regression(rpo_pred, rpo_target)
            
            # Combined loss
            loss = loss_runs + loss_rpo
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for sequences, targets in val_loader:
                sequences = sequences.to(device)
                targets = targets.to(device)
                
                predictions = model(sequences)
                
                # Split predictions
                runs_pred = predictions[:, 0]
                rpo_pred = predictions[:, 1]
                
                # Split targets
                runs_target = targets[:, 0]
                rpo_target = targets[:, 1]
                
                # Calculate losses
                loss_runs = criterion_regression(runs_pred, runs_target)
                loss_rpo = criterion_regression(rpo_pred, rpo_target)
                
                # Combined loss
                loss = loss_runs + loss_rpo
                
                val_loss += loss.item()
                
        val_loss /= len(val_loader)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'checkpoints/best_model.pt')
        
        print(f'Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        torch.save(model.state_dict(), f'checkpoints/model_train_{epoch}.pt')
    
    return model





# 5. Main execution function
def main():
    # Initialize data processor
    data_processor = CricketDataProcessor('data/scores.csv')
    data = data_processor.load_data()
    
    # Create sequences
    sequences, targets = data_processor.create_sequences(sequence_length=5, prediction_horizon=1)
    processed_sequences, processed_targets = data_processor.preprocess_data(sequences, targets)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        processed_sequences, processed_targets, test_size=0.2, random_state=42
    )
    
    # Create datasets and dataloaders
    train_dataset = CricketSequenceDataset(X_train, y_train)
    test_dataset = CricketSequenceDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Initialize model
    input_dim = X_train.shape[2]  # Feature dimension
    hidden_dim = 128
    latent_dim = 64
    # Use runs scored and wicket as target
    target_dim = 2  

    model = CricketJEPA(input_dim, hidden_dim, latent_dim, target_dim)
    # Train model
    trained_model = train_jepa_model(
        model, train_loader, test_loader, epochs=5, lr=0.001
    )

    
if __name__ == "__main__":
    main()
