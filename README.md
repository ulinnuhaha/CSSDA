# Conditional Semi-Supervised Data Augmentation for Low-Resource Spam Message Detection
<div align="center">
  <a href="https://arxiv.org/pdf/2407.04990?">
    <img src="https://img.shields.io/badge/Paper-*NCAA-red" alt="Paper Link">
  </a>
</div>
This repository contains source code of Conditional Semi-Supervised Data Augmentation for Low-Resource Spam Message Detection Paper.
Our approach formulates a conditional semi-supervised data augmentation (CSSDA) framework for spam detection under limited labeled data. 
CSSDA integrates a feature extraction with an enhanced conditional generative network that leverages unlabeled data to produce highquality latent representations as synthetic training samples.


🔥 **Conditional Semi-Supervised Data Augmentation for Low-Resource Spam Message Detection**   
📄 **Read our [paper](https://arxiv.org/pdf/2407.04990?)**  

## Run CSSDA

Please run the CSSDA using the following command:

```bash
python main.py --model_name indobenchmark/indobert-base-p1 \
                 --train_data dataset/indonesia/training_data.csv \
                 --test_data dataset/indonesia/testing_data.csv \
                 --output_dir Saves/indobert \
                 --num_classes 3 --num_train_epochs 5 \
                 --max_seq_length 132 --ratio 0.25 \
                 --language indonesia --seed 42
```

## Citation
If you use our resources, please cite:
```bash
@inproceedings{material_comparison:27,
    title     = "Learning to Compare Material Properties Improves Multiple Downstream NLP Tasks in Materials Science",
    author    = "Nuha, Ulin and Asahi, Ryoji and Sasaki, Yutaka",
    booktitle = "",
    month     = "",
    year      = "2027",
    address   = "",
    publisher = "Association for Computational Linguistics",
}
