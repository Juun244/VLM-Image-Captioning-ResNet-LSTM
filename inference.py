import torch
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import os
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from dataset import Vocabulary
from model import CNNtoRNN

class ValDataset(Dataset):
    def __init__(self, root_dir, df, transform=None):
        self.root_dir = root_dir
        self.df = df
        self.transform = transform
        self.imgs = self.df["filename"]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        img_id = self.imgs[index]
        img_path = os.path.join(self.root_dir, img_id)
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, img_id

def generate_captions():
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load Checkpoint
    models_dir = "d:/VLM/models"
    checkpoints = [f for f in os.listdir(models_dir) if f.endswith(".pth")]
    if not checkpoints:
        print("No checkpoints found!")
        return
    
    latest_checkpoint = max(checkpoints, key=lambda x: int(x.split('_')[-1].split('.')[0]))
    checkpoint_path = os.path.join(models_dir, latest_checkpoint)
    print(f"Loading checkpoint: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load Vocabulary
    print("Loading vocabulary from checkpoint...")
    vocab = Vocabulary(freq_threshold=5)
    vocab.stoi = checkpoint['vocab']
    vocab.itos = {v: k for k, v in vocab.stoi.items()}
    vocab_size = len(vocab)
    print(f"Vocabulary size: {vocab_size}")

    # Hyperparams
    embed_size = 256
    hidden_size = 256
    num_layers = 1
    
    # Load Model
    model = CNNtoRNN(embed_size, hidden_size, vocab_size, num_layers).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), 
                             (0.229, 0.224, 0.225))
    ])
    
    # Validation Data
    val_csv_path = "d:/VLM/data/VAL/val.csv"
    val_img_dir = "d:/VLM/data/VAL/images"
    val_df = pd.read_csv(val_csv_path)
    
    val_dataset = ValDataset(val_img_dir, val_df, transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4) # Batch 64 for speed
    
    results = []
    
    print("Generating captions...")
    with torch.no_grad():
        for imgs, filenames in tqdm(val_loader):
            imgs = imgs.to(device)
            
            # Encoder
            features = model.encoder(imgs)
            
            # Decoder sample (batch)
            sampled_ids = model.decoder.sample(features) # (batch, max_len)
            sampled_ids = sampled_ids.cpu().numpy()
            
            for i, row in enumerate(sampled_ids):
                sentence = []
                for idx in row:
                    word = vocab.itos[idx]
                    if word == "<EOS>":
                        break
                    if word != "<SOS>": # Skip SOS if present (usually not in sample if not added)
                        sentence.append(word)
                
                caption = ' '.join(sentence)
                results.append({"filename": filenames[i], "caption": caption})

    # Save results
    results_df = pd.DataFrame(results)
    output_path = "d:/VLM/generated.csv"
    results_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved generated captions to {output_path}")

if __name__ == "__main__":
    generate_captions()
