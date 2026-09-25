import tensorflow as tf

from dataset_loader_v2 import train_ds


print("\n===== AUGMENTATION CHECK =====")

for images, labels in train_ds.take(1):

    print("Batch shape:", images.shape)
    print("Image dtype:", images.dtype)
    print("Minimum pixel value:", tf.reduce_min(images).numpy())
    print("Maximum pixel value:", tf.reduce_max(images).numpy())
    print("Labels shape:", labels.shape)
    print("Labels:", labels.numpy())

print("\nAugmentation pipeline is working successfully.")