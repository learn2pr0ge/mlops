import onnx
import onnxruntime as ort
import joblib
import numpy as np
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import sys
from pathlib import Path

path = Path(__file__).resolve().parent
path = str(path)
path = path[:-10]

model = joblib.load(f'{path}models/model_nn.pkl')

initial_type = [('float_input', FloatTensorType([None, 23]))]
onx = convert_sklearn(model, initial_types=initial_type)

with open(f"{path}models/model_nn.onnx", "wb") as f:
    f.write(onx.SerializeToString())
    f.close()

sess = ort.InferenceSession(f'{path}models/model_nn.onnx')
input_name = sess.get_inputs()[0].name
output_name = sess.get_outputs()[0].name




