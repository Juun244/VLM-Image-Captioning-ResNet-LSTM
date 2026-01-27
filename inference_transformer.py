import torch
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, GPT2Tokenizer
from PIL import Image
import pandas as pd
import os
from tqdm import tqdm
from torch.utils.data import DataLoader
from dataset_transformer import VLMDataset

def generate_captions():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load Checkpoint
    models_dir = "d:/VLM/models_transformer"
    checkpoints = [f for f in os.listdir(models_dir) if f.startswith("checkpoint_epoch_")]
    if not checkpoints:
        print("No checkpoints found!")
        return
    
    latest_checkpoint = max(checkpoints, key=lambda x: int(x.split('_')[-1]))
    load_path = os.path.join(models_dir, latest_checkpoint)
    print(f"Loading checkpoint: {load_path}")
    
    # Load Model (from pretrained dir)
    model = VisionEncoderDecoderModel.from_pretrained(load_path).to(device)
    tokenizer = GPT2Tokenizer.from_pretrained(load_path)
    feature_extractor = ViTImageProcessor.from_pretrained(load_path)
    
    # Validation Data
    val_csv_path = "d:/VLM/data/VAL/val.csv"
    val_img_dir = "d:/VLM/data/VAL/images"
    
    # Use Dataset for ease of loading (though we ignore labels)
    val_dataset = VLMDataset(val_img_dir, val_csv_path, tokenizer, feature_extractor)
    val_loader = DataLoader(val_dataset, batch_size=32, num_workers=0, shuffle=False)
    
    results = []
    
    print("Generating captions...")
    model.eval()
    
    # We need to map back to filenames. 
    # VLMDataset uses iloc, so order is preserved.
    # We can just iterate loader and get filenames from df?
    # VLMDataset only returns pixel_values and labels.
    # Let's modify dataset or just read df separately.
    # Simpler: Read df and process in batches manually or trust dataset order.
    # Dataset order is preserved if shuffle=False.
    
    filenames = val_dataset.df["filename"].tolist()
    file_idx = 0
    
    with torch.no_grad():
        for batch in tqdm(val_loader):
            pixel_values = batch["pixel_values"].to(device)
            
            # Generate
            # max_length, num_beams etc are saved in config
            generated_ids = model.generate(pixel_values)
            generated_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            
            batch_size = pixel_values.shape[0]
            current_filenames = filenames[file_idx : file_idx + batch_size]
            file_idx += batch_size
            
            for fname, text in zip(current_filenames, generated_texts):
                results.append({"filename": fname, "caption": text})

    # Save results
    results_df = pd.DataFrame(results)
    output_path = "d:/VLM/generated_transformer.csv"
    results_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved generated captions to {output_path}")

if __name__ == "__main__":
    generate_captions()
