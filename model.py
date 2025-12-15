import torch
import torch.nn as nn
import torchvision.models as models

class EncoderCNN(nn.Module):
    def __init__(self, embed_size, train_CNN=False):
        # train_CNN: False to freeze ResNet (transfer learning as requested "free trained 모델을 사용해라")
        super(EncoderCNN, self).__init__()
        resnet = models.resnet50(pretrained=True)
        
        # Freezing ResNet parameters
        for param in resnet.parameters():
            param.requires_grad = False  # Freeze all first

        # If we want to fine-tune later layers, we can set train_CNN=True
        if train_CNN:
            for param in resnet.layer4.parameters():
                param.requires_grad = True

        modules = list(resnet.children())[:-1] # Remove the last fully connected layer
        self.resnet = nn.Sequential(*modules)
        self.embed = nn.Linear(resnet.fc.in_features, embed_size)
        self.bn = nn.BatchNorm1d(embed_size, momentum=0.01)

    def forward(self, images):
        # images: (batch, 3, 224, 224)
        features = self.resnet(images) # (batch, 2048, 1, 1)
        features = features.view(features.size(0), -1) # (batch, 2048)
        features = self.embed(features) # (batch, embed_size)
        features = self.bn(features)
        return features

class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers):
        super(DecoderRNN, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        
        # LSTM input size is embed_size because we will feed embeddings
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(0.5)

    def forward(self, features, captions):
        # features: (batch, embed_size)
        # captions: (batch, seq_len)
        
        # Remove <EOS> from input captions for training (we predict next word)
        # Actually usually we pass full captions and ignore last output, or pass captions[:, :-1]
        embeddings = self.dropout(self.embed(captions[:, :-1])) # (batch, seq_len-1, embed_size)
        
        # Concatenate features and embeddings
        # features unsqueezed: (batch, 1, embed_size)
        # This realizes "combining image and text info" by prepending image as the first token
        features = features.unsqueeze(1)
        
        inputs = torch.cat((features, embeddings), 1) # (batch, seq_len, embed_size)
        
        hiddens, _ = self.lstm(inputs) # (batch, seq_len, hidden_size)
        outputs = self.linear(hiddens) # (batch, seq_len, vocab_size)
        
        return outputs

    def sample(self, features, max_len=20):
        # features: (batch, embed_size)
        sampled_ids = []
        inputs = features.unsqueeze(1) # (batch, 1, embed_size)
        
        states = None 
        
        for i in range(max_len):
            hiddens, states = self.lstm(inputs, states) 
            outputs = self.linear(hiddens.squeeze(1)) # (batch, vocab_size)
            
            predicted = outputs.argmax(1) # (batch)
            sampled_ids.append(predicted) # list of tensors
            
            inputs = self.embed(predicted).unsqueeze(1) 
            
        sampled_ids = torch.stack(sampled_ids, 1) # (batch, max_len)
        return sampled_ids

class CNNtoRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers):
        super(CNNtoRNN, self).__init__()
        self.encoder = EncoderCNN(embed_size)
        self.decoder = DecoderRNN(embed_size, hidden_size, vocab_size, num_layers)

    def forward(self, images, captions):
        features = self.encoder(images)
        outputs = self.decoder(features, captions)
        return outputs

    def caption_image(self, image, vocabulary, max_len=20):
        # Keeps original single image method but using new sample logic wrapper if needed
        # But we will use batch inference in inference.py directly calling encoder+decoder.sample
        # So we can leave this or update it. 
        # Updating it to use sample:
        result_caption = []
        
        with torch.no_grad():
            x = self.encoder(image.unsqueeze(0)) # (1, embed)
            sampled_ids = self.decoder.sample(x, max_len) # (1, max_len)
            sampled_ids = sampled_ids[0].cpu().numpy()
            
            for idx in sampled_ids:
                word = vocabulary.itos[idx]
                result_caption.append(word)
                if word == "<EOS>":
                    break
        
        return result_caption
