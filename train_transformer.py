import torch
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, GPT2Tokenizer
from torch.optim import AdamW
from torch.amp import GradScaler, autocast
from tqdm import tqdm
from dataset_transformer import get_loader

def train():
    # Devices
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    torch.cuda.empty_cache()

    # Initialize Tokenizer & Feature Extractor
    # We use gpt2 for decoder, vit for encoder
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token # GPT2 has no pad token by default
    
    feature_extractor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")

    # Initialize Model
    # Cross-attention is handled automatically by VisionEncoderDecoderModel
    # Initialize Model
    save_path = "d:/VLM/models_transformer"
    start_epoch = 0
    
    # Check for checkpoints first
    latest_checkpoint_path = None
    if os.path.exists(save_path):
        checkpoints = [f for f in os.listdir(save_path) if f.startswith("checkpoint_epoch_")]
        if checkpoints:
            latest_checkpoint = max(checkpoints, key=lambda x: int(x.split('_')[-1]))
            latest_checkpoint_path = os.path.join(save_path, latest_checkpoint)
            start_epoch = int(latest_checkpoint.split('_')[-1])

    if latest_checkpoint_path:
        print(f"Resuming from checkpoint: {latest_checkpoint_path}")
        print(f"Resuming from Epoch {start_epoch}")
        model = VisionEncoderDecoderModel.from_pretrained(latest_checkpoint_path)
        model.to(device)
    else:
        print("Initializing VisionEncoderDecoderModel from scratch...")
        model = VisionEncoderDecoderModel.from_encoder_decoder_pretrained(
            "google/vit-base-patch16-224-in21k", 
            "gpt2"
        )
        model.to(device)

    # Model Config (Ensure these are set even if loaded)
    model.config.decoder_start_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    # Beam search parameters
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.max_length = 32
    model.config.early_stopping = True
    model.config.no_repeat_ngram_size = 3
    model.config.length_penalty = 2.0
    model.config.num_beams = 4
    
    # Enable Gradient Checkpointing to save memory
    model.gradient_checkpointing_enable()

    import gc
    gc.collect()
    torch.cuda.empty_cache()

    print("Moving encoder/decoder to device explicitly...")
    model.to(device)
    
    print(f"Encoder device: {model.encoder.device}")
    print(f"Decoder device: {model.decoder.device}")

    # model.to(device) handled by device_map="cuda" above
    
    # DataLoader
    print("Loading data...")
    train_loader = get_loader(
        root_folder="d:/VLM/data/TRAIN/images",
        annotation_file="d:/VLM/data/TRAIN/train.csv",
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        batch_size=1, 
        num_workers=0, # Changed to 0 to prevent WinError 1455 (Page file)
        pin_memory=False # Disabled to save RAM
    )

    # Optimization
    optimizer = AdamW(model.parameters(), lr=5e-5)
    scaler = GradScaler() # Mixed Precision Scaler
    
    num_epochs = 3
    
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # Train Loop
    model.train()
    for epoch in range(start_epoch, num_epochs):
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        epoch_loss = 0.0
        
        for batch in loop:
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            
            
            optimizer.zero_grad()
            
            # Forward with Mixed Precision
            with autocast('cuda'):
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss
            
            # Backward with Scaler
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            epoch_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        print(f"Epoch {epoch+1} Loss: {epoch_loss / len(train_loader)}")
        
        # Save checkpoint
        model.save_pretrained(os.path.join(save_path, f"checkpoint_epoch_{epoch+1}"))
        tokenizer.save_pretrained(os.path.join(save_path, f"checkpoint_epoch_{epoch+1}"))
        feature_extractor.save_pretrained(os.path.join(save_path, f"checkpoint_epoch_{epoch+1}"))
        print(f"Saved checkpoint to {save_path}/checkpoint_epoch_{epoch+1}")

if __name__ == "__main__":
    train()
