import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from transformers import GPT2Tokenizer, ViTImageProcessor

class VLMDataset(Dataset):
    def __init__(self, root_dir, captions_file, tokenizer, feature_extractor, max_length=32):
        self.root_dir = root_dir
        self.df = pd.read_csv(captions_file)
        self.tokenizer = tokenizer
        self.feature_extractor = feature_extractor
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        # Load Image
        img_id = self.df.iloc[index]["filename"]
        img_path = os.path.join(self.root_dir, img_id)
        image = Image.open(img_path).convert("RGB")
        
        # Load Caption
        caption = self.df.iloc[index]["caption"]
        
        # Process Image (ViT feature extractor handles resize/norm)
        # return_tensors="pt" gives (1, 3, 224, 224) usually
        pixel_values = self.feature_extractor(images=image, return_tensors="pt").pixel_values.squeeze(0)

        # Process Caption
        # We need labels for training. 
        # For GPT-2, usually simple language modeling labels.
        # But we are doing conditional generation.
        # VisionEncoderDecoderModel expects labels = input_ids (shifted right internally).
        
        tokenized = self.tokenizer(
            caption,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        input_ids = tokenized.input_ids.squeeze(0)
        attention_mask = tokenized.attention_mask.squeeze(0)
        
        # Replace pad tokens in labels with -100 so they are ignored by loss
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            "pixel_values": pixel_values,
            "labels": labels
        }    

def get_loader(root_folder, annotation_file, tokenizer, feature_extractor, batch_size=16, num_workers=0, shuffle=True, pin_memory=False):
    dataset = VLMDataset(root_folder, annotation_file, tokenizer, feature_extractor)
    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        pin_memory=pin_memory
    )
    return loader
