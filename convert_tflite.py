"""Ek baar chalao: Keras model (.h5) ko chhote, tez TFLite model mein badalta hai.
Deploy par TensorFlow ki jagah sirf halka 'ai-edge-litert' chalega."""
import numpy as np
import tensorflow as tf

import config

SRC = config.MODEL_PATH
DST = SRC.rsplit(".", 1)[0] + ".tflite"

model = tf.keras.models.load_model(SRC, compile=False)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
open(DST, "wb").write(converter.convert())
print("Bana:", DST)

# Jaanch: dono model ek jaisa jawab dete hain?
interp = tf.lite.Interpreter(model_path=DST)
interp.allocate_tensors()
inp, out = interp.get_input_details()[0], interp.get_output_details()[0]

x = np.random.rand(4, 224, 224, 3).astype(np.float32)
keras_out = np.asarray(model(x, training=False))
lite_out = []
for i in range(len(x)):
    interp.set_tensor(inp["index"], x[i:i + 1])
    interp.invoke()
    lite_out.append(interp.get_tensor(out["index"])[0])
lite_out = np.array(lite_out)

diff = float(np.abs(keras_out - lite_out).max())
same = (keras_out.argmax(1) == lite_out.argmax(1)).all()
print(f"Sabse bada fark: {diff:.6f} | prediction same: {same}")
print("OK" if diff < 1e-3 and same else "GADBAD: model match nahi hua")