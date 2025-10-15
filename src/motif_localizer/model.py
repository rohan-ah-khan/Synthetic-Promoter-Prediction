from typing import Tuple
import tensorflow as tf
from tensorflow.keras import layers, models, losses, optimizers, metrics


def build_model(seq_len: int) -> tf.keras.Model:
    inp = layers.Input(shape=(seq_len, 4), name="onehot")
    x = layers.Conv1D(64, 11, padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(64, 7, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)

    # Position head (per-base sigmoid; predicts motif *start* probability)
    pos_logits = layers.Conv1D(1, 5, padding="same")(x)
    pos_out = layers.Activation("sigmoid", name="pos_out")(pos_logits)
    pos_out = layers.Reshape((-1,), name="pos_flat")(pos_out)

    # Presence head (global classifier)
    g = layers.GlobalMaxPooling1D()(x)
    g = layers.Dense(64, activation="relu")(g)
    pres_out = layers.Dense(1, activation="sigmoid", name="presence_out")(g)

    return models.Model(inputs=inp, outputs={"presence_out": pres_out, "pos_flat": pos_out})


def compile_model(model: tf.keras.Model,
                  lr: float = 1e-3,
                  w_presence: float = 1.0,
                  w_position: float = 1.0) -> tf.keras.Model:
    losses_dict = {
        "presence_out": losses.BinaryCrossentropy(from_logits=False),
        "pos_flat": losses.BinaryCrossentropy(from_logits=False),
    }
    loss_weights = {"presence_out": w_presence, "pos_flat": w_position}
    model.compile(optimizer=optimizers.Adam(lr), loss=losses_dict, loss_weights=loss_weights,
                  metrics={"presence_out": [metrics.AUC(name="auc"), metrics.BinaryAccuracy(name="acc")],
                           "pos_flat": [metrics.BinaryAccuracy(name="acc")]})
    return model

