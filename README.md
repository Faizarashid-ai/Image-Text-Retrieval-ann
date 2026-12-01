# Image-Text Retrieval on Flickr8k

<a href="https://faizarashid-ai.github.io/Image-Text-Retrieval-ann/"><img src="assets/page_preview.png" alt="Preview of the interactive project page. Click to open it." width="100%"></a>

**[Open the interactive project page](https://faizarashid-ai.github.io/Image-Text-Retrieval-ann/)** with the 3D results chart and a step-by-step view of how it works.


A dual-encoder model that learns a shared embedding space for images and captions, so that a text query can retrieve matching images and an image can retrieve matching captions.

## Model

| Component | Details |
|---|---|
| Image encoder | ResNet-18 (ImageNet-pretrained), final layer replaced by a 512 to 256 projection |
| Text encoder | BERT-base-uncased, [CLS] pooled output projected from 768 to 256 |
| Embeddings | L2-normalized, compared with cosine similarity |
| Loss | Symmetric InfoNCE (CLIP-style contrastive loss) |
| Training | AdamW, learning rate 1e-4, batch size 32, 10 epochs |

**Data:** Flickr8k, 8,000 images with 5 captions each, split into 6,000 train, 1,000 validation and 1,000 test images. Images are resized to 224 x 224 and captions are tokenized to a maximum of 30 tokens.

## Results

Test set of 1,000 images, one caption per image:

| Direction | R@1 | R@5 | R@10 |
|---|---|---|---|
| Image to Text | 19.1% | 47.4% | 62.6% |
| Text to Image | 17.0% | 46.2% | 60.2% |
| **Mean** | **18.1%** | **46.8%** | **61.4%** |

The InfoNCE loss falls steadily from 2.42 in epoch 1 to 0.28 in epoch 10:

![Training loss curve](assets/loss_curve.png)

R@1 is limited by the small batch size, which gives only 31 negatives per example for contrastive learning. R@10 above 60% shows that the model learns meaningful cross-modal features.

## Next Step: Noise-Robust Retrieval

This baseline is the starting point for DiffA-LION, a proposed extension that builds heterogeneous image-text graphs (regions, phrases, attributes and relations) during training, scores each edge by region-phrase similarity, neighbor consistency and detector confidence, and softly prunes unreliable edges with a curriculum schedule. The graph is used only during training, so retrieval at test time stays as fast as this baseline.

## How to Run

Open `image_text_retrieval.ipynb` in Google Colab with a GPU runtime and run all cells. The notebook downloads Flickr8k automatically.

```bash
pip install torch torchvision transformers tqdm matplotlib pillow
```
