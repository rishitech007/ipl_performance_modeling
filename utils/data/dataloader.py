import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

# Dataprocessor
class CricketDataProcessor:
    def __init__(self, file_path):
        self.file_path = file_path
        self.data = None
        self.numerical_features = [
            'runs plus extras', 'Balls faced',
            'Per batsman ball faced', 'Cumulative batsman strike rate', 
            'Team score', 'Batsman order', 'Run rate', 
            'RRR', 'Over'
        ]
        self.categorical_features = ['Ball','Wicket',
            'Team', 'Batsman', 'Bowler', 'Boundary', 
            'Dismissal', 'bowling length', 'Scoring region'
        ]
        self.target_features = ['runs scored', 'RPO']
        self.cat_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

    def load_data(self):
        """Load the cricket data from file and fit data transformers."""
        self.data = pd.read_csv(self.file_path)
        num_df = self.data[self.numerical_features].fillna(0)
        cat_df = self.data[self.categorical_features].fillna('unknown')
        self.cat_encoder.fit(cat_df.values)
        return self.data

    def create_sequences(self, sequence_length=5, prediction_horizon=1):
        sequences = []
        targets = []
        grouped = self.data.sort_values(['Match ID_x', 'Innings', 'Over', 'Ball']).groupby(['Match ID_x', 'Innings'])
        for _, group in grouped:
            g = group.reset_index(drop=True)
            for i in range(len(g) - sequence_length - prediction_horizon + 1):
                seq = g.iloc[i:i+sequence_length]
                tgt = g.iloc[i+sequence_length:i+sequence_length+prediction_horizon]
                sequences.append(seq)
                targets.append(tgt)
        return sequences, targets

    def preprocess_data(self, sequences, targets):
        """Transform each sequence with pre-fitted scalers/encoders -> fixed width."""
        processed_sequences = []
        processed_targets = []

        for seq, tgt in zip(sequences, targets):
            # numerical
            seq_num_scaled = seq[self.numerical_features].fillna(0).values

            # categorical
            seq_cat = seq[self.categorical_features].fillna('unknown').values
            seq_cat_encoded = self.cat_encoder.transform(seq_cat)

            tgt_arr = tgt[self.target_features].fillna(0).values
            tgt_arr[np.where(tgt_arr=='W')] = 1
            if tgt_arr.ndim == 2 and tgt_arr.shape[0] == 1:
                tgt_arr = tgt_arr[0]
            processed_seq = np.concatenate([seq_num_scaled, seq_cat_encoded], axis=1)
            processed_sequences.append(processed_seq)
            processed_targets.append(tgt_arr)

        X = np.stack(processed_sequences, axis=0)
        y = np.stack(processed_targets, axis=0)
        return X, y

# Dataset and Dataloader
class CricketSequenceDataset(Dataset):
    def __init__(self, sequences, targets):
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        # Typecast the targets to float to avoid unknown error
        self.targets = torch.tensor(targets.astype(float), dtype=torch.float32)
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]
