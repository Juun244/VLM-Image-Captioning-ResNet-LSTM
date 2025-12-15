import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import os 
from dataset import get_loader
from model import CNNtoRNN

def train():
    # Hyperparameters
    embed_size = 256
    hidden_size = 256
    vocab_size = None # determined later
    num_layers = 1
    learning_rate = 3e-4
    num_epochs = 5
    batch_size = 32 # Reduce if OOM
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), 
                             (0.229, 0.224, 0.225))
    ])

    # Load Data
    print("Loading data...")
    train_loader, dataset = get_loader(
        root_folder="d:/VLM/data/TRAIN/images",
        annotation_file="d:/VLM/data/TRAIN/train.csv",
        transform=transform,
        num_workers=4, # Increase for speed
        batch_size=batch_size
    )
    
    vocab_size = len(dataset.vocab)
    print(f"Vocabulary size: {vocab_size}")

    # Model
    model = CNNtoRNN(embed_size, hidden_size, vocab_size, num_layers).to(device)
    
    # Loss & Optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=dataset.vocab.stoi["<PAD>"])
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Train
    model.train()
    
    # Create models directory
    if not os.path.exists("d:/VLM/models"):
        os.makedirs("d:/VLM/models")

    for epoch in range(num_epochs):
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        
        loop = tqdm(train_loader, total=len(train_loader), leave=True) 
        
        for idx, (imgs, captions) in enumerate(loop):
            imgs = imgs.to(device)
            captions = captions.to(device)
            
            outputs = model(imgs, captions)
            
            # (batch, seq_len, vocab_size) -> (batch*seq_len, vocab_size)
            # Targets: (batch, seq_len) -> (batch*seq_len)
            
            # Output is (batch, seq_len, vocab_size). 
            # Captions in dataset include <SOS>...<EOS>. Model predicts next word.
            # EncoderCNN+DecoderRNN forward logic:
            # Inputs to LSTM: Image, <SOS>, w1, w2...
            # Outputs from LSTM: p1, p2, p3... 
            # Target should be: w1, w2, ... <EOS>
            # So target is captions[:, 1:]
            
            # Correction: 
            # My DecoderRNN forward: 
            #   embeddings = embed(captions[:, :-1]) # inputs <SOS> ... last_word
            #   inputs = cat(image, embeddings)
            # The manual concatenation means:
            #   Step 0: Image -> Output0 (predicts <SOS>?? No, Image usually predicts first word)
            #   Step 1: <SOS> -> Output1 (predicts first word w1)
            #   
            # Standard generic implementation:
            #   Input: Image -> Hidden0. 
            #   Input: <SOS> -> Hidden1 -> Output1 (predict w1)
            #   
            # In my current code:
            #   inputs = cat([image_embed, word_embeds])
            #   Length of inputs = 1 + (seq_len - 1) = seq_len.
            #   So output length = seq_len.
            #   Output0 corresponds to input Image. Target should be <SOS>? Or first word?
            #   Usually Image predicts <SOS> or FirstWord.
            #   If dataset captions are [<SOS>, w1, w2, <EOS>]:
            #   We want to predict [w1, w2, <EOS>].
            #   So we align:
            #     Input: Image.        Target: <SOS> (or w1?)
            #     Input: <SOS>.        Target: w1
            #   
            #   Wait, if we use Image to init state, then Input <SOS> predicts w1.
            #   Here we treat Image as a token.
            #   Input[0] = Image.   Output[0] should predict <SOS> or w1?
            #   Usually, <SOS> is just a start token. 
            #   Let's check "Show and Tell".
            #   They use Image as $x_{-1}$. $x_0 = SOS$.
            #   $p_1 = P(S_1|Img)$. $S_1$ is first word.
            #   So Input Image -> Predicts First Word (w1).
            #   Input <SOS> -> Predicts w1? No.
            #   Input sequence: [Image, <SOS>, w1, w2, ...]
            #   Target sequence: [<SOS>, w1, w2, w3, ...] ?
            #   
            #   Actually simplest:
            #   Dataset: [<SOS>, w1, w2, <EOS>]
            #   Input to model: [Image, <SOS>, w1, w2] (length N)
            #   Target: [<SOS>, w1, w2, <EOS>] (length N)
            
            targets = captions # include <SOS> to <EOS>
            
            # In my code:
            #   captions[:, :-1] removes <EOS>.
            #   Embedding input: <SOS>, w1, w2... w_{n-1}
            #   Concat Image: [Image, <SOS>, w1, ... ]
            #   Length = seq_len (original length of caption including EOS? No, len(caption)-1 + 1 = len(caption))
            #   So output shape matches target shape (captions).
            
            loss = criterion(outputs.reshape(-1, outputs.shape[2]), targets.reshape(-1))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            loop.set_description(f"Epoch [{epoch+1}/{num_epochs}]")
            loop.set_postfix(loss=loss.item())

        # Save checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'vocab': dataset.vocab.stoi # Save vocab mapping just in case
        }, f"d:/VLM/models/checkpoint_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    train()
