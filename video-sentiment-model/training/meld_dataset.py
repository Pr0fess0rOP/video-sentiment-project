from torch.utils.data import Dataset, DataLoader
import pandas as pd
import torch.utils.data.dataloader
from transformers import AutoTokenizer
import os
import cv2
import numpy as np
import torch
import subprocess
import torchaudio
# Lessen the load on the machine
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Normal torch stuff, create a dataset class for the MELD dataset
'''Now note that we have three different formats of data to deal with.
    1. Text data: This will be tokenized using a BERT tokenizer.
    2. Video data: This will be processed using OpenCV to extract frames.
    3. Audio data: This will be processed using torchaudio to extract mel spectrograms.

    The dataset will return a dictionary containing the text inputs, video frames, audio features, emotion label, and sentiment label
    All the data will be processed using their respective methods and returned in a tensor numbers format.

'''
class MELDDataset(Dataset):
    
    
    def __init__(self, csv_path, video_dir):
        
        # Read the CSV file
        self.data = pd.read_csv(csv_path)

        # Define the video directory
        self.video_dir = video_dir

        # Initialize the tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')

        # Define emotion and sentiment mappings
        self.emotion_map = {
            'anger': 0, 'disgust': 1, 'fear': 2, 'joy': 3, 'neutral': 4, 'sadness': 5, 'surprise': 6
        }
        self.sentiment_map = {
            'negative': 0, 'neutral': 1, 'positive': 2
        }

    # This guy will load the video frames from the video file
    # It will read the video file using OpenCV and extract 30 frames from it
    def _load_video_frames(self, video_path):
        
        # Open the video file using OpenCV
        cap = cv2.VideoCapture(video_path)
        frames = []

        try:
            # Check if the video file is opened successfully
            if not cap.isOpened():
                raise ValueError(f"Video not found: {video_path}")

            # Try and read first frame to validate video
            ret, frame = cap.read()
            if not ret or frame is None:
                raise ValueError(f"Video not found: {video_path}")

            # Reset index to not skip first frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            # Read frames until we have 30 or the video ends
            while len(frames) < 30 and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.resize(frame, (224, 224)) # Resize to 224x224
                frame = frame / 255.0 # Normalize to [0, 1]
                frames.append(frame)

        except Exception as e:
            raise ValueError(f"Video error: {str(e)}")
        finally:
            cap.release()

        # If no frames were extracted, raise an error
        if (len(frames) == 0):
            raise ValueError("No frames could be extracted")

        # Pad or truncate frames
        if len(frames) < 30:
            frames += [np.zeros_like(frames[0])] * (30 - len(frames))
        else:
            frames = frames[:30]

        # Before permute: [frames, height, width, channels]
        # After permute: [frames, channels, height, width]
        return torch.FloatTensor(np.array(frames)).permute(0, 3, 1, 2)

    # This guy will extract the audio features from the video file
    # It will use ffmpeg to extract the audio and then torchaudio to process it
    def _extract_audio_features(self, video_path):
        
        # Define the audio path from video path
        audio_path = video_path.replace('.mp4', '.wav')

        # Use ffmpeg to extract audio from video
        try:
            subprocess.run([
                'ffmpeg',
                '-i', video_path,
                '-vn',
                '-acodec', 'pcm_s16le',
                '-ar', '16000',
                '-ac', '1',
                audio_path
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # use torchaudio to load the audio file
            waveform, sample_rate = torchaudio.load(audio_path)

            # Check if the sample rate is 16000, if not resample it
            if sample_rate != 16000:
                resampler = torchaudio.transforms.Resample(sample_rate, 16000)
                waveform = resampler(waveform)

            # create an object of MelSpectrogram to convert the waveform to mel spectrogram
            mel_spectrogram = torchaudio.transforms.MelSpectrogram(
                sample_rate=16000,
                n_mels=64,
                n_fft=1024,
                hop_length=512
            )

            # Convert waveform to mel spectrogram
            # (channel, n_mels, time)
            mel_spec = mel_spectrogram(waveform)

            # Normalize
            mel_spec = (mel_spec - mel_spec.mean()) / mel_spec.std()

            # ensure that mel_spec has 300 miliseconds of audio
            if mel_spec.size(2) < 300:
                padding = 300 - mel_spec.size(2)
                mel_spec = torch.nn.functional.pad(mel_spec, (0, padding))
            else:
                mel_spec = mel_spec[:, :, :300]

            return mel_spec

        # Handle errors during audio extraction
        except subprocess.CalledProcessError as e:
            raise ValueError(f"Audio extraction error: {str(e)}")
        except Exception as e:
            raise ValueError(f"Audio error: {str(e)}")
        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)
                
    # This guy will return the length of the dataset
    # Used inside the DataLoader to know how many samples are there in the dataset
    def __len__(self):
        return len(self.data)

    # This guy will return the data for a given index
    '''
    Eg. you want to see a 17th data point of training samples
    print(train_dataset[18]) will print:
    {'text_inputs': {'input_ids': tensor([...]), 'attention_mask': tensor([...])},
     'video_frames': tensor([...]),
     'audio_features': tensor([...]),
     'emotion_label': tensor(),
     'sentiment_label': tensor()}
    where emotion_label and sentiment_label are integers representing the emotion and sentiment respectively.
    
    '''
    def __getitem__(self, idx):
        
        # If idx is a tensor, convert it to an integer
        if isinstance(idx, torch.Tensor):
            idx = idx.item()
        
        # Get the row from the dataframe(CSV)
        row = self.data.iloc[idx]

        try:
            # Construct the video filename from the Dialogue_ID and Utterance_ID 
            video_filename = f"""dia{row['Dialogue_ID']}_utt{
                row['Utterance_ID']}.mp4"""

            # Construct the full path to the video file
            path = os.path.join(self.video_dir, video_filename)
            video_path_exists = os.path.exists(path)

            # If the video file does not exist, raise an error
            if video_path_exists == False:
                raise FileNotFoundError(f"No video found for filename: {path}")

            # Get the text from CSV and tokenize it
            text_inputs = self.tokenizer(row['Utterance'],
                                         padding='max_length',
                                         truncation=True,
                                         max_length=128,
                                         return_tensors='pt')

            # Get the video features using function above
            video_frames = self._load_video_frames(path)
            
            # Get the audio features using function above
            audio_features = self._extract_audio_features(path)

            # Convert emotion and sentiment labels to integers
            emotion_label = self.emotion_map[row['Emotion'].lower()]
            sentiment_label = self.sentiment_map[row['Sentiment'].lower()]

            # Return a dictionary with all the processed data
            return {
                'text_inputs': {
                    # Squeeze to remove the batch dimension [1,128] -> [128]
                    'input_ids': text_inputs['input_ids'].squeeze(),
                    'attention_mask': text_inputs['attention_mask'].squeeze()
                },
                'video_frames': video_frames,
                'audio_features': audio_features,
                
                # Convert emotion and sentiment integer labels to tensors
                'emotion_label': torch.tensor(emotion_label),
                'sentiment_label': torch.tensor(sentiment_label)
            }
            
        # Handle errors during data processing
        except Exception as e:
            print(f"Error processing {path}: {str(e)}")
            return None

# Remove samples that are None
# Used inside the DataLoader dedicated method
def collate_fn(batch):
    batch = list(filter(None, batch))
    return torch.utils.data.dataloader.default_collate(batch)

# This function will call the dataset and then get it into a dataLoader as well for all three train, test and val
def prepare_dataloaders(train_csv, train_video_dir,
                        dev_csv, dev_video_dir,
                        test_csv, test_video_dir, batch_size=32):
    train_dataset = MELDDataset(train_csv, train_video_dir)
    dev_dataset = MELDDataset(dev_csv, dev_video_dir)
    test_dataset = MELDDataset(test_csv, test_video_dir)

    train_loader = DataLoader(train_dataset,
                              batch_size=batch_size,
                              shuffle=True,
                              collate_fn=collate_fn)

    dev_loader = DataLoader(dev_dataset,
                            batch_size=batch_size,
                            collate_fn=collate_fn)

    test_loader = DataLoader(test_dataset,
                             batch_size=batch_size,
                             collate_fn=collate_fn)

    return train_loader, dev_loader, test_loader


# This is for testing purpose, will not run unless ran explicitly
if __name__ == "__main__":
    
    # Prepare the dataloaders for train, dev and test sets
    train_loader, dev_loader, test_loader = prepare_dataloaders(
        '../dataset/train/train_sent_emo.csv', '../dataset/train/train_splits',
        '../dataset/dev/dev_sent_emo.csv', '../dataset/dev/dev_splits_complete',
        '../dataset/test/test_sent_emo.csv', '../dataset/test/output_repeated_splits_test'
    )

    # Print shapes of the data in the first batch of the train loader
    '''
        batch_size = 32
            text_inputs = 2, text_ids = 128(max_length), text_attention_mask = 128(max_length)
            # Used squeeze to remove the batch dimension inside text_ids and text_attention_mask cause batch size is already passed with text_inputs
            video_frames = 30, video_channels = 3, video_height = 224, video_width = 224
            audio_channel = 1 (means mono), audio_n_mels = 64 (means frequency bins), audio_time_frames = 300
            emotion_label = 1, sentiment_label = 1
        
        this is what our Deep learning models will expect as input for any type of data
        
    '''
    for batch in train_loader:
        print('Text Input IDs shape:', batch['text_inputs']['input_ids'].shape)
        print('Text Attentoin Mask shape:', batch['text_inputs']['attention_mask'].shape)
        print('Video Features shape:', batch['video_frames'].shape)
        print('Audio Features shape:', batch['audio_features'].shape)
        print('Emotion shape:', batch['emotion_label'].shape)
        print('Sentiment shape:', batch['sentiment_label'].shape)
        break
