import torch
import torch.nn as nn
from transformers import BertModel
from torchvision import models as vision_models
from sklearn.metrics import precision_score, accuracy_score
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
import os

from meld_dataset import MELDDataset

# The class gives us the BERT model for text 
'''
    recieves the input_ids [32,128] and attention_mask [32, 128]
    passes through the BERT model -> returns the pooled output [32, 768]
    passes thorugh the Linear projection layer -> returns output [32, 128]

'''
class TextEncoder(nn.Module):
    
    def __init__(self):
        super().__init__()
        
        # Load the pre-trained BERT model
        self.bert = BertModel.from_pretrained('bert-base-uncased')

        # Freeze BERT parameters to prevent training
        for param in self.bert.parameters():
            param.requires_grad = False

        # Project BERT's 768-dim CLS embedding down to 128 dims (for fusion later)
        self.projection = nn.Linear(768, 128)

    # Forward expects token ids + attention mask
    def forward(self, input_ids, attention_mask):
        
        # Run BERT. outputs has: last_hidden_state, pooler_output, etc. 
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        # Use the pooled [CLS] embedding (shape: [32, 768])
        pooler_output = outputs.pooler_output

        # Project to 128-d feature vector (shape: [32, 128])
        return self.projection(pooler_output)

# The class gets the pre-trained 3D ResNet model for video encoding
'''
    recieves the video features [32, 30, 3, 224, 224] 
    # [B, F, C, H, W] will be changed to [B, C, F, H, W] cause r3d expects that way
    # Plz change the order of input in your r3d model, get with the standard, old torchvision!
    passes through the 3D ResNet model -> returns the output [32, num_fts] (num_fts = features in last layer)
    passes through the Linear projection layer -> returns output [32, 128]
'''
class VideoEncoder(nn.Module):
    
    def __init__(self):
        super().__init__()
        
        # Load the pre-trained 3D ResNet model
        self.backbone = vision_models.video.r3d_18(pretrained=True)

        # Freeze the backbone parameters to prevent training
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Replace the final fully connected layer with a new one
        num_fts = self.backbone.fc.in_features
        
        # Projection layer to reduce output to 128 dimensions
        self.backbone.fc = nn.Sequential(
            nn.Linear(num_fts, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

    # Forward pass through the 3D ResNet model
    def forward(self, x):
        # [batch_size, frames, channels, height, width]->[batch_size, channels, frames, height, width]
        x = x.transpose(1, 2)
        return self.backbone(x)

# The class gets the audio encoder for audio feature extraction
'''
    recieves the audio features [32, 1, 64, 100] # [B, C, N, F] -> Squeeze the channel [32, 64, 100] # [B, C, F]
    passes through the convolutional layers -> returns the output [32, 128, 1]
    passes through the process of squeeze() -> returns output [32, 128]
    passes through the Linear projection layer -> returns output [32, 128]
'''
class AudioEncoder(nn.Module):
    
    def __init__(self):
        super().__init__()
        
        # Convolutional layers for audio feature extraction
        self.conv_layers = nn.Sequential(
            # Lower level features
            nn.Conv1d(64, 64, kernel_size=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            # Higher level features
            nn.Conv1d(64, 128, kernel_size=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        # Freeze convolutional layers to prevent training
        for param in self.conv_layers.parameters():
            param.requires_grad = False

        # Projection layer to reduce output to 128 dimensions
        # I need this here because the weights are frozen! Need something that is trainable!
        self.projection = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

    def forward(self, x):
        # Input shape: [batch_size, 1, 64, 100]
        # Squeeze the channel dimension to get [batch_size, 64, 100]
        x = x.squeeze(1)

        # Pass through convolutional layers
        features = self.conv_layers(x)
        # Features output: [batch_size, 128, 1]

        # Squeeze the last dimension and pass thorugh projection layer to get [batch_size, 128]
        return self.projection(features.squeeze(-1))


# The class combines the text, video, and audio encoders to create a multimodal sentiment and emotion analysis model
'''
    TextEncoder:
        Input: text_IDs[32, 128] + attention_mask[32, 128] -> Output: [32, 128]
    VideoEncoder:
        Input: video_frames[32, 30, 3, 224, 224] -> Output: [32, 128]
    AudioEncoder:
        Input: audio_features[32, 1, 64, 100] -> Output: [32, 128]
        
    Concatenate all the features: [32, 128 * 3] -> [32, 384]
    Pass through the fusion layer -> Outputs [32, 256] 
    
    Emotion classifier:
        Input: [32, 256] -> Output: [32, 7] 
    Sentiment classifier:
        Input: [32, 256] -> Output: [32, 3] 
    
'''
class MultimodalSentimentModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoders
        self.text_encoder = TextEncoder()
        self.video_encoder = VideoEncoder()
        self.audio_encoder = AudioEncoder()

        # Fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(128 * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # Classification heads
        self.emotion_classifier = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 7)  # Sadness, anger
        )
        self.sentiment_classifier = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 3)  # Negative, positive, neutral
        )


    def forward(self, text_inputs, video_frames, audio_features):
        
        # Run the input vectors from meld_dataset.py in each modality and obtain features
        text_features = self.text_encoder(
            text_inputs['input_ids'],
            text_inputs['attention_mask'],
        ) # [batch_size, 128]
        
        video_features = self.video_encoder(video_frames) # [batch_size, 128]
        audio_features = self.audio_encoder(audio_features) # [batch_size, 128]

        # Concatenate all those features
        combined_features = torch.cat([
            text_features,
            video_features,
            audio_features
        ], dim=1)  # [batch_size, 128 * 3]

        # Pass through the fusion layer
        fused_features = self.fusion_layer(combined_features)

        # Classify emotions and sentiments
        emotion_output = self.emotion_classifier(fused_features)
        sentiment_output = self.sentiment_classifier(fused_features)

        # Return emotion and sentiment outputs from the classification heads
        return {
            'emotions': emotion_output,
            'sentiments': sentiment_output
        }

# Now more than 50% of data is neutral, need to calculate class weights
def compute_class_weights(dataset):
    
    # Initialize counts for emotions and sentiments
    emotion_counts = torch.zeros(7)
    sentiment_counts = torch.zeros(3)
    
    # skipped samples counter
    skipped = 0
    # Total samples counter from csv
    total = len(dataset)
    
    print("\nCounting class distributions...")
    
    # Iterate through the dataset to count occurrences of each class
    for i in range(total):
        
        # Get the sample from the dataset
        # Returns a dictionary
        sample = dataset[i]

        # If the sample is None, skip it and continue
        if sample is None:
            skipped += 1
            continue
        
        # Extract emotion and sentiment labels
        emotion_label = sample['emotion_label']
        sentiment_label = sample['sentiment_label']

        # Update counts for emotions and sentiments
        emotion_counts[emotion_label] += 1
        sentiment_counts[sentiment_label] += 1

    valid = total - skipped
    print(f"Skipped samples: {skipped}/{total}")

    print("\nClass distribution")
    print("Emotions:")
    
    # Emotion labels map
    emotion_map = {0: 'anger', 1: 'disgust', 2: 'fear',
                   3: 'joy', 4: 'neutral', 5: 'sadness', 6: 'surprise'}
    
    # Print the counts for each emotion
    for i, count in enumerate(emotion_counts):
        print(f"{emotion_map[i]}: {count/valid:.2f}")

    print("\nSentiments:")
    
    # Sentiment labels map
    sentiment_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
    
    # Print the counts for each sentiment
    for i, count in enumerate(sentiment_counts):
        print(f"{sentiment_map[i]}: {count/valid:.2f}")

    # Calculate class weights
    emotion_weights = 1.0 / emotion_counts
    sentiment_weights = 1.0 / sentiment_counts

    # Normalize weights
    emotion_weights = emotion_weights / emotion_weights.sum()
    sentiment_weights = sentiment_weights / sentiment_weights.sum()

    # return the weights to balance classess
    return emotion_weights, sentiment_weights

# The trainer class for training, evaluating and logging
'''
    compute_class_weights(dataset) -> returns class weights of emotions and sentiments
    for each training epoch:
        DataLoader receives the data from MELDDataset -> outputs Batches of data
        Batches are passed to the forward model (Instance of MultimodalSentimentModel)
        Losses are calculated using CrossEntropyLoss with label smoothing
        Optimizer updates the model parameters + resets its gradients
        Log metrics to TensorBoard
        
    for each validation epoch:
        DataLoader receives the data from MELDDataset -> outputs Batches of data
        Batches are passed to the forward model (Instance of MultimodalSentimentModel)
        Losses are calculated using CrossEntropyLoss with label smoothing
        Log metrics to TensorBoard
        Reduce learning rate on plateau

'''
class MultimodalTrainer:
    
    def __init__(self, model, train_loader, val_loader):
        
        # Initialize the model, data loaders
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Log dataset sized
        train_size = len(train_loader.dataset)
        val_size = len(val_loader.dataset)
        
        print("\nDataset sizes:")
        print(f"Training samples: {train_size:,}")
        print(f"Validation samples: {val_size:,}")
        print(f"Batches per epoch: {len(train_loader):,}")


        # Initialize TensorBoard writer
        timestamp = datetime.now().strftime('%b%d_%H-%M-%S')  # Dec17_14-22-35\
        # Set the base directory for TensorBoard logs and also for sagemaker
        base_dir = '/opt/ml/output/tensorboard' if 'SM_MODEL_DIR' in os.environ else 'runs'
        log_dir = f"{base_dir}/run_{timestamp}"
        self.writer = SummaryWriter(log_dir=log_dir)
        self.global_step = 0

        # Initialize the optimizer
        self.optimizer = torch.optim.Adam([
            {'params': model.text_encoder.parameters(), 'lr': 8e-6},
            {'params': model.video_encoder.parameters(), 'lr': 8e-5},
            {'params': model.audio_encoder.parameters(), 'lr': 8e-5},
            {'params': model.fusion_layer.parameters(), 'lr': 5e-4},
            {'params': model.emotion_classifier.parameters(), 'lr': 5e-4},
            {'params': model.sentiment_classifier.parameters(), 'lr': 5e-4}
        ], weight_decay=1e-5)

        # Learning rate scheduler to reduce learning rate on plateau
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.1,
            patience=2
        )

        # Initialize loss trackers
        self.current_train_losses = None

        # Calculate class weights
        print("\nCalculating class weights...")
        emotion_weights, sentiment_weights = compute_class_weights(
            train_loader.dataset)

        # Move weights to the same device as the model
        device = next(model.parameters()).device

        # Convert weights to tensors and move to the device
        self.emotion_weights = emotion_weights.to(device)
        self.sentiment_weights = sentiment_weights.to(device)

        # Log the device of the weights
        print(f"Emotion weights on device: {self.emotion_weights.device}")
        print(f"Sentiments weights on device: {self.sentiment_weights.device}")

        # Initialize loss functions with label smoothing and class weights
        self.emotion_criterion = nn.CrossEntropyLoss(
            label_smoothing=0.05,
            weight=self.emotion_weights
        )
        self.sentiment_criterion = nn.CrossEntropyLoss(
            label_smoothing=0.05,
            weight=self.sentiment_weights
        )

    # Log metrics to TensorBoard
    '''
        recieves losses and metrics(optional) for the current iteration
        if in train phase:
            caches the current losses if its from training
        else if in val/test phase:
            logs the cached training losses and current validation losses
            logs the metrics if provided 
            
        every x-step in TensorBoard has both lines (train vs val), which makes curves easy to compare.
            
    '''
    def log_metrics(self, losses, metrics=None, phase="train"):
        
        # Cache the losses for the current training phase
        # This caching enables me to show both train and val losses on the same global_step
        if phase == "train":
            self.current_train_losses = losses
            
        # Log the losses for validation phase
        else:
            self.writer.add_scalar(
                'loss/total/train', self.current_train_losses['total'], self.global_step)
            self.writer.add_scalar(
                'loss/total/val', losses['total'], self.global_step)

            self.writer.add_scalar(
                'loss/emotion/train', self.current_train_losses['emotion'], self.global_step)
            self.writer.add_scalar(
                'loss/emotion/val', losses['emotion'], self.global_step)

            self.writer.add_scalar(
                'loss/sentiment/train', self.current_train_losses['sentiment'], self.global_step)
            self.writer.add_scalar(
                'loss/sentiment/val', losses['sentiment'], self.global_step)

        if metrics:
            self.writer.add_scalar(
                f'{phase}/emotion_precision', metrics['emotion_precision'], self.global_step)
            self.writer.add_scalar(
                f'{phase}/emotion_accuracy', metrics['emotion_accuracy'], self.global_step)
            self.writer.add_scalar(
                f'{phase}/sentiment_precision', metrics['sentiment_precision'], self.global_step)
            self.writer.add_scalar(
                f'{phase}/sentiment_accuracy', metrics['sentiment_accuracy'], self.global_step)

    # This guy triggers the training for 1 epoch
    # It is the working part that runs the above architectures
    def train_epoch(self):
        
        # Set the model to training mode
        self.model.train()
        
        # Initialize running losses
        running_loss = {'total': 0, 'emotion': 0, 'sentiment': 0}

        # Iterate over the training data loader [32 samples per batch]
        for batch in self.train_loader:
            
            # Get the device of the model parameters
            device = next(self.model.parameters()).device
            
            # Move the batch data to the same device while creating variables for each type
            text_inputs = {
                'input_ids': batch['text_inputs']['input_ids'].to(device),
                'attention_mask': batch['text_inputs']['attention_mask'].to(device)
            }
            video_frames = batch['video_frames'].to(device)
            audio_features = batch['audio_features'].to(device)
            emotion_labels = batch['emotion_label'].to(device)
            sentiment_labels = batch['sentiment_label'].to(device)

            # Zero gradient
            self.optimizer.zero_grad()

            # Forward pass
            outputs = self.model(text_inputs, video_frames, audio_features)

            # Calculate losses using raw logits
            emotion_loss = self.emotion_criterion(
                outputs["emotions"], emotion_labels)
            sentiment_loss = self.sentiment_criterion(
                outputs["sentiments"], sentiment_labels)
            total_loss = emotion_loss + sentiment_loss

            # Backward pass. Calculate gradients
            total_loss.backward()

            # Gradient clipping
            # This is to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=1.0)

            # Optimizer step Update
            self.optimizer.step()

            # Track losses
            running_loss['total'] += total_loss.item()
            running_loss['emotion'] += emotion_loss.item()
            running_loss['sentiment'] += sentiment_loss.item()

            # Log metrics to TensorBoard
            self.log_metrics({
                'total': total_loss.item(),
                'emotion': emotion_loss.item(),
                'sentiment': sentiment_loss.item()
            })

            # Increment the global step
            self.global_step += 1

        # Calculate average losses for the epoch
        return {k: v/len(self.train_loader) for k, v in running_loss.items()}

    
    # this guy evaluates the model on the validation or test set
    '''
        this is the working part of the above test/val architecture
    '''
    def evaluate(self, data_loader, phase="val"):
        
        # Set the model to evaluation mode
        self.model.eval()
        
        # Initialize losses and predictions variables
        losses = {'total': 0, 'emotion': 0, 'sentiment': 0}
        all_emotion_preds = []
        all_emotion_labels = []
        all_sentiment_preds = []
        all_sentiment_labels = []

        # Disable gradient calculation for inference
        with torch.inference_mode():
            
            # Iterate over the data loader [32 samples per batch]
            for batch in data_loader:
                
                # Get the device of the model parameters
                device = next(self.model.parameters()).device
                
                # Move the batch data to the same device while creating variables for each type
                text_inputs = {
                    'input_ids': batch['text_inputs']['input_ids'].to(device),
                    'attention_mask': batch['text_inputs']['attention_mask'].to(device)
                }
                video_frames = batch['video_frames'].to(device)
                audio_features = batch['audio_features'].to(device)
                emotion_labels = batch['emotion_label'].to(device)
                sentiment_labels = batch['sentiment_label'].to(device)

                # Forward pass through the model
                outputs = self.model(text_inputs, video_frames, audio_features)

                # Calculate losses using raw logits
                emotion_loss = self.emotion_criterion(
                    outputs["emotions"], emotion_labels)
                sentiment_loss = self.sentiment_criterion(
                    outputs["sentiments"], sentiment_labels)
                total_loss = emotion_loss + sentiment_loss

                # Store predictions and labels
                all_emotion_preds.extend(
                    outputs["emotions"].argmax(dim=1).cpu().numpy())
                all_emotion_labels.extend(emotion_labels.cpu().numpy())
                all_sentiment_preds.extend(
                    outputs["sentiments"].argmax(dim=1).cpu().numpy())
                all_sentiment_labels.extend(sentiment_labels.cpu().numpy())

                # Track losses
                losses['total'] += total_loss.item()
                losses['emotion'] += emotion_loss.item()
                losses['sentiment'] += sentiment_loss.item()

        # Calculate average losses for the epoch
        avg_loss = {k: v/len(data_loader) for k, v in losses.items()}

        # Compute the precision and accuracy
        emotion_precision = precision_score(
            all_emotion_labels, all_emotion_preds, average='weighted')
        emotion_accuracy = accuracy_score(
            all_emotion_labels, all_emotion_preds)
        sentiment_precision = precision_score(
            all_sentiment_labels, all_sentiment_preds, average='weighted')
        sentiment_accuracy = accuracy_score(
            all_sentiment_labels, all_sentiment_preds)

        # Log the metrics to TensorBoard
        self.log_metrics(avg_loss, {
            'emotion_precision': emotion_precision,
            'emotion_accuracy': emotion_accuracy,
            'sentiment_precision': sentiment_precision,
            'sentiment_accuracy': sentiment_accuracy
        }, phase=phase)

        # Step the scheduler if in validation phase
        if phase == "val":
            self.scheduler.step(avg_loss['total'])
        
        # Return the average loss and metrics
        return avg_loss, {
            'emotion_precision': emotion_precision,
            'emotion_accuracy': emotion_accuracy,
            'sentiment_precision': sentiment_precision,
            'sentiment_accuracy': sentiment_accuracy
        }


# This is for testing purpose, will not run unless ran explicitly
if __name__ == "__main__":
    dataset = MELDDataset(
        '../dataset/train/train_sent_emo.csv', '../dataset/train/train_splits')

    sample = dataset[0]

    model = MultimodalSentimentModel()
    model.eval()

    text_inputs = {
        'input_ids': sample['text_inputs']['input_ids'].unsqueeze(0),
        'attention_mask': sample['text_inputs']['attention_mask'].unsqueeze(0)
    }
    video_frames = sample['video_frames'].unsqueeze(0)
    audio_features = sample['audio_features'].unsqueeze(0)

    with torch.inference_mode():
        outputs = model(text_inputs, video_frames, audio_features)

        emotion_probs = torch.softmax(outputs['emotions'], dim=1)[0]
        sentiment_probs = torch.softmax(outputs['sentiments'], dim=1)[0]

    emotion_map = {
        0: 'anger', 1: 'disgust', 2: 'fear', 3: 'joy', 4: 'neutral', 5: 'sadness', 6: 'surprise'
    }

    sentiment_map = {
        0: 'negative', 1: 'neutral', 2: 'positive'
    }

    for i, prob in enumerate(emotion_probs):
        print(f"{emotion_map[i]}: {prob:.2f}")

    for i, prob in enumerate(sentiment_probs):
        print(f"{sentiment_map[i]}: {prob:.2f}")

    print("Predictions for utterance")
