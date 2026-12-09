"""Colab cell entry point for the selected PC59 attention visualizations."""
import sys

sys.path.insert(0, '/content/NACLIP')

from tools.visualize_attention import main

main([
    '--dataset', 'pc59',
    '--data-root', '/content/drive/MyDrive/datasets/VOCdevkit/VOC2010',
    '--output-dir', '/content/drive/MyDrive/NACLIP-results/entropy-bias/attention-visualization',
    '--images', '2008_001745:person,2008_008695:building,2008_008636:dog',
])
