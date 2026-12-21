"""Convert the pinned MiniLM ONNX parameters to a Hugging Face BertModel state dict."""
from pathlib import Path
import re
import numpy as np
import onnx
from onnx import numpy_helper
from text_encoder import model_files, CACHE

def convert():
    path,_=model_files()
    model=onnx.load(path)
    weights={i.name:numpy_helper.to_array(i) for i in model.graph.initializer}
    state={k:v for k,v in weights.items() if k.startswith(("encoder.","embeddings.")) and k!="embeddings.position_ids"}
    for n in model.graph.node:
        if n.op_type=="MatMul" and n.input[1] in weights and n.name.startswith("/encoder/layer."):
            key=n.name.removeprefix("/").removesuffix("/MatMul").replace("/",".")+".weight"
            state[key]=weights[n.input[1]].T
    np.savez(CACHE/"minilm.npz",**state)
    print(len(state),"named tensors")

if __name__=="__main__":
    convert()
