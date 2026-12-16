"""Grad-CAM for the positive (PNEUMONIA) sigmoid output."""
import cv2
import numpy as np
import tensorflow as tf

from pneumonia.preprocessing import IMG_SIZE, load_rgb, preprocess_image


def grad_cam(model, img_array, layer_name=None):
    if layer_name:
        layer = model.get_layer(layer_name)
    else:
        layer = next((item for item in reversed(model.layers)
                      if isinstance(item, tf.keras.layers.Conv2D)), None)
    if not isinstance(layer, tf.keras.layers.Conv2D):
        raise ValueError("Grad-CAM requires a Conv2D layer")
    probe = tf.keras.Model(model.input, [layer.output, model.output])
    with tf.GradientTape() as tape:
        activations, predictions = probe(img_array, training=False)
        score = predictions[:, 0]
    gradients = tape.gradient(score, activations)
    if gradients is None:
        raise ValueError("Layer is disconnected from the prediction")
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heatmap = tf.nn.relu(tf.reduce_sum(weights * activations, axis=-1)[0])
    return tf.math.divide_no_nan(heatmap, tf.reduce_max(heatmap)).numpy()


def overlay_gradcam(img_path, heatmap, alpha=0.4):
    image = cv2.cvtColor(load_rgb(img_path), cv2.COLOR_RGB2BGR)
    if not np.any(heatmap):
        return image
    resized = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    colors = cv2.applyColorMap(np.uint8(255 * resized), cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 1 - alpha, colors, alpha, 0)


def show_gradcam(img_path, model):
    import matplotlib.pyplot as plt

    heatmap = grad_cam(model, preprocess_image(img_path))
    plt.imshow(cv2.cvtColor(overlay_gradcam(img_path, heatmap), cv2.COLOR_BGR2RGB))
    plt.title("Grad-CAM for the PNEUMONIA score")
    plt.axis("off")
    plt.show()
