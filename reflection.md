# BST 261 Kaggle Competition — Personal Reflection

## Data Augmentation

Honestly, data augmentation ended up being the thing that mattered the most in this whole project. Way more than which model I picked. When I started out, I just had basic stuff — horizontal flip, a small rotation, some color jitter — and the model hit 99%+ on my validation set. I thought that was great until I submitted to Kaggle and got 85%. That was a wake-up call. The model was just memorizing the training images.

So I went pretty aggressive with augmentation after that. I added RandomResizedCrop (scale 0.8–1.0), bumped rotation up to 15 degrees, threw in affine jitter for translation and scale, ColorJitter for brightness/contrast, GaussianBlur, and RandomErasing. I also ended up using Mixup (alpha = 0.2), which blends pairs of images together during training — the idea is it forces the model to learn smoother boundaries instead of just memorizing individual images. After all these changes, the Kaggle score went from 85% to about 96%, which was a huge jump.

One thing I was careful about was not overdoing it in ways that would make the X-rays unrealistic. I didn't use vertical flipping because chest X-rays always have a consistent up/down orientation, and I kept rotation under 15 degrees so the images would still look like something a radiologist might actually see.

## Model Architecture

I ended up going with DenseNet-121 pretrained on ImageNet. I froze the early layers (initial convolution, first dense block and transition) and only fine-tuned the later blocks, with a dropout layer before the final classifier.

Transfer learning was basically a must-have here. With only around 4700 training images, there's no way to train a deep network from scratch and have it learn good low-level features. The ImageNet pretrained weights already know how to detect edges, textures, shapes — and those transfer pretty well to chest X-rays. What really surprised me was how much freezing the early layers helped. When I let the whole network train, it would get near-perfect accuracy on the training set but then do terribly on Kaggle. Freezing the early layers basically acts as a really strong regularizer — it keeps the pretrained features intact and only lets the model adapt the higher-level stuff.

On top of the frozen backbone, I used dropout (0.3), label smoothing (0.1), and AdamW with weight decay (0.01). All of these helped prevent overfitting.

**Other architectures I tried:**

- **ResNet-50** was actually my first model. With the same regularization setup, it scored about 93.8% on Kaggle vs DenseNet-121's 95.6%. I think DenseNet does better here because the dense connections let it get more out of a small dataset. It's also the architecture used in the CheXNet paper, which was specifically about chest X-ray classification, so there's precedent for it working well on this kind of data.
- **ConvNeXt-Tiny** got 94.9%. A more modern architecture but it didn't quite match DenseNet — I think it's more optimized for ImageNet-level variety than for a narrow medical imaging distribution.
- **EfficientNet-B0** also got about 94.9%. Good but not better than DenseNet.
- I also tried a **3-model ensemble** (ResNet-50 + DenseNet-121 + ConvNeXt-Tiny), which scored 95.4%. Surprisingly, this was slightly worse than a single DenseNet-121 trained for the full time budget. The issue was that each model in the ensemble only got a third of the training time, so they were individually weaker.
- The biggest takeaway across all experiments was that **freezing early layers vs full fine-tuning** mattered way more than which architecture I used. Full fine-tuning gave me 85% on Kaggle. Freezing early layers gave me 95%+. That was the single biggest factor.

## Expected Hidden Test Set Accuracy

My best public score is 0.959. I'd guess the hidden test set will be somewhere around 0.94–0.96. The regularization should help the model generalize fairly consistently, but there could be some variance depending on how the private split was composed.
