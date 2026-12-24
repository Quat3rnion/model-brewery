"""Write one small weight file per format with the format's own writer.

The committed bytes beside this script are its output. The tests need only the
files. Regenerate in a throw-away environment:

    pip install torch onnx numpy h5py tensorflow-cpu keras safetensors gguf
    python generate.py
"""

import collections
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import gguf
import h5py
import keras
import numpy as np
import onnx
import safetensors.numpy
import tensorflow as tf
import torch

OUT = Path(__file__).resolve().parent
WEIGHT = np.array([[1.5, -2.25], [3.0, 4.5]], dtype=np.float32)


def pytorch():
    model = torch.nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.copy_(torch.from_numpy(WEIGHT))
        model.bias.copy_(torch.tensor([0.5, -0.5]))
    # state_dict() is an OrderedDict with a _metadata attribute (BUILD).
    torch.save(model.state_dict(), OUT / "state_dict.pt")
    special = collections.OrderedDict(
        e5m2=torch.tensor([float("inf"), float("-inf"), 1.5]).to(torch.float8_e5m2))
    special._metadata = collections.OrderedDict(version=1, large=2**40)  # LONG1
    torch.save(special, OUT / "special.pt")


def onnx_file():
    helper, proto = onnx.helper, onnx.TensorProto
    tensors = [
        helper.make_tensor("float", proto.FLOAT, [2, 2], WEIGHT.ravel().tolist()),
        helper.make_tensor("int32", proto.INT32, [3], [-1, -5, 7]),
        helper.make_tensor("int64", proto.INT64, [3], [-1, 2**40, 7]),
        helper.make_tensor("uint64", proto.UINT64, [2], [1, 2**63]),
        helper.make_tensor("int8", proto.INT8, [3], [-128, -1, 127]),
        helper.make_tensor("uint8", proto.UINT8, [2], [0, 255]),
        helper.make_tensor("int16", proto.INT16, [2], [-32768, 32767]),
        helper.make_tensor("uint16", proto.UINT16, [2], [0, 65535]),
        helper.make_tensor("float16", proto.FLOAT16, [2], [1.5, -2.0]),
        helper.make_tensor("int4", proto.INT4, [3], [-8, 1, 7]),
    ]
    model = helper.make_model(helper.make_graph([], "g", [], [], initializer=tensors))
    onnx.save(model, OUT / "initializers.onnx")
    # A proto3 writer may pack repeated scalars that onnx.proto (proto2) does
    # not mark packed. Build such a TensorProto with the real serializer.
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    file = descriptor_pb2.FileDescriptorProto(name="packed.proto", syntax="proto3",
                                              package="packed")
    for name, fields in (("Tensor", [("dims", 1, "INT64", True), ("data_type", 2, "INT32", False),
                                     ("name", 8, "STRING", False), ("raw_data", 9, "BYTES", False)]),
                         ("Graph", [("initializer", 5, ".packed.Tensor", True)]),
                         ("Model", [("ir_version", 1, "INT64", False),
                                    ("graph", 7, ".packed.Graph", False)])):
        message = file.message_type.add(name=name)
        for field, number, kind, repeated in fields:
            item = message.field.add(name=field, number=number,
                                     label=3 if repeated else 1)
            if kind.startswith("."):
                item.type, item.type_name = item.TYPE_MESSAGE, kind
            else:
                item.type = getattr(item, "TYPE_" + kind)
    pool = descriptor_pool.DescriptorPool()
    pool.Add(file)
    model = message_factory.GetMessageClass(pool.FindMessageTypeByName("packed.Model"))()
    model.ir_version = 10
    model.graph.initializer.add(dims=[2, 2], data_type=1, name="packed_dims",
                                raw_data=WEIGHT.tobytes())
    (OUT / "packed_dims.onnx").write_bytes(model.SerializeToString())


def others():
    np.savez(OUT / "arrays.npz", weight=WEIGHT)
    safetensors.numpy.save_file({"weight": WEIGHT}, OUT / "weight.safetensors")
    writer = gguf.GGUFWriter(OUT / "weight.gguf", "fixture")
    writer.add_tensor("weight", WEIGHT)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with h5py.File(OUT / "weight.h5", "w") as handle:
        handle.create_dataset("layer/weight", data=WEIGHT)
    model = keras.Sequential([keras.layers.Input((2,)), keras.layers.Dense(2, name="dense")])
    model.layers[0].set_weights([WEIGHT, np.array([0.5, -0.5], dtype=np.float32)])
    model.save(OUT / "model.keras")
    tf.raw_ops.SaveV2(prefix=str(OUT / "bundle"), tensor_names=["weight"],
                      shape_and_slices=[""], tensors=[tf.constant(WEIGHT)])


pytorch()
onnx_file()
others()
