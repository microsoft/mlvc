# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import sys

import pytest


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML prediction requires macOS")
def test_merge_const_gathers():
    import coremltools as ct
    import numpy as np
    from coremltools.converters.mil.mil import Builder as mb, types

    from conversion._exporter import _coreml_utils  # noqa: F401

    rng = np.random.default_rng(0)
    tables = [rng.random((8, channels, 1, 1), dtype=np.float32) for channels in (3, 5, 4)]

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1,), dtype=types.int32), mb.TensorSpec(shape=(1,), dtype=types.int32)],
        opset_version=ct.target.macOS14,
    )
    def prog(index, other_index):
        wrapped = mb.select(cond=mb.greater_equal(x=index, y=0), a=index, b=mb.add(x=index, y=8))  # ty: ignore[missing-attribute]
        return (
            mb.gather(x=tables[0], indices=index, axis=0, name="a"),  # ty: ignore[missing-attribute]
            mb.gather(x=tables[1], indices=wrapped, axis=0, name="b"),  # ty: ignore[missing-attribute]
            mb.gather(x=tables[2], indices=other_index, axis=0, name="c"),  # ty: ignore[missing-attribute]
        )

    pipeline = ct.PassPipeline.EMPTY
    pipeline.append_pass("mlvc::merge_const_gathers")
    model = ct.convert(
        prog,
        pass_pipeline=pipeline,
        minimum_deployment_target=ct.target.macOS14,
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    op_types = [op.op_type for op in model._mil_program.functions["main"].operations]
    assert op_types.count("gather") == 2 and op_types.count("split") == 1

    out = model.predict({"index": np.array([5], dtype=np.int32), "other_index": np.array([2], dtype=np.int32)})
    for name, table, row in (("a", tables[0], 5), ("b", tables[1], 5), ("c", tables[2], 2)):
        np.testing.assert_allclose(out[name], table[row : row + 1], rtol=1e-3)


def _qdq_conv_model(weight, weight_scale, bias, x_scale: float):
    """A QDQ Conv with per-output-channel int8 weights and int8 input and output quantizers, as the W8A8 export."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    initializers = [
        numpy_helper.from_array(weight, "w"),
        numpy_helper.from_array(weight_scale, "w_scale"),
        numpy_helper.from_array(np.zeros(len(weight), np.int8), "w_zp"),
        numpy_helper.from_array(bias, "b"),
        numpy_helper.from_array(np.array(x_scale, np.float32), "x_scale"),
        numpy_helper.from_array(np.array(-3, np.int8), "x_zp"),
        numpy_helper.from_array(np.array(0.05, np.float32), "y_scale"),
        numpy_helper.from_array(np.array(5, np.int8), "y_zp"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "x_scale", "x_zp"], ["xq"]),
        helper.make_node("DequantizeLinear", ["xq", "x_scale", "x_zp"], ["xd"]),
        helper.make_node("QuantizeLinear", ["w", "w_scale", "w_zp"], ["wq"], axis=0),
        helper.make_node("DequantizeLinear", ["wq", "w_scale", "w_zp"], ["wd"], axis=0),
        helper.make_node("Conv", ["xd", "wd", "b"], ["c"], pads=[1, 1, 1, 1]),
        helper.make_node("QuantizeLinear", ["c", "y_scale", "y_zp"], ["yq"]),
        helper.make_node("DequantizeLinear", ["yq", "y_scale", "y_zp"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "qdq_conv",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, weight.shape[1], 6, 6])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, len(weight), 6, 6])],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8)


def test_qnn_qdq_conv_passes():
    """Fake-quant convs get int8 weight and int32 bias constants and uint8 activations, with unchanged outputs."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper

    from conversion._exporter._onnx_utils import OnnxOptimizer

    rng = np.random.default_rng(0)
    weight = rng.normal(size=(8, 4, 3, 3)).astype(np.float32)
    weight_scale = (np.abs(weight).reshape(8, -1).max(axis=1) / 127).astype(np.float32)
    model = _qdq_conv_model(weight, weight_scale, rng.normal(size=8).astype(np.float32), 0.02)
    optimized = OnnxOptimizer(onnx.load_from_string(model.SerializeToString())).optimize(
        passes=["qdq_fold_conv_weights", "qdq_uint8_activations"]
    )

    constants = {i.name: numpy_helper.to_array(i) for i in optimized.graph.initializer}
    producers = {output: node for node in optimized.graph.node for output in node.output}
    conv = next(node for node in optimized.graph.node if node.op_type == "Conv")
    weight_dq, bias_dq = producers[conv.input[1]], producers[conv.input[2]]
    assert weight_dq.op_type == bias_dq.op_type == "DequantizeLinear"
    assert constants[weight_dq.input[0]].dtype == np.int8 and constants[bias_dq.input[0]].dtype == np.int32
    np.testing.assert_allclose(constants[bias_dq.input[1]], 0.02 * weight_scale, rtol=1e-6)
    activation_zero_points = [
        constants[node.input[2]]
        for node in optimized.graph.node
        if node.op_type in ("QuantizeLinear", "DequantizeLinear") and node is not weight_dq and node is not bias_dq
    ]
    assert len(activation_zero_points) == 4 and all(zp.dtype == np.uint8 for zp in activation_zero_points)

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    x = rng.uniform(-2, 2, size=(1, 4, 6, 6)).astype(np.float32)
    expected, actual = (
        ort.InferenceSession(m.SerializeToString(), options, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        for m in (model, optimized)
    )
    # only the int32 bias rounding (< 1e-3 of an output step) can flip an output code
    np.testing.assert_allclose(actual, expected, atol=0.05 + 1e-6)
    assert np.mean(actual == expected) > 0.99


def test_qdq_fold_conv_weights_rejects_int32_bias_overflow():
    """A bias beyond the int32 codes at scale input_scale * weight_scale raises instead of wrapping around."""
    import numpy as np

    from conversion._exporter._onnx_utils import OnnxOptimizer

    weight = np.full((2, 2, 3, 3), 1e-6 * 127, np.float32)
    weight_scale = np.full(2, 1e-6, np.float32)
    model = _qdq_conv_model(weight, weight_scale, np.array([0.005, -0.005], np.float32), 1e-6)  # 5e9 bias codes
    with pytest.raises(ValueError, match="does not fit int32"):
        OnnxOptimizer(model).optimize(passes=["qdq_fold_conv_weights"])


@pytest.mark.parametrize("scale", [0.0075, 0.007925])  # 127 * scale below / above the upper bound 1
def test_qdq_relu_clip_to_quantize_range(scale):
    """ReLU1 of a dequantized tensor becomes Relu and requantization: Clip followed by requantization to the input grid,
    also after ONNX Runtime's basic graph optimizations (DoubleQDQPairsRemover)."""
    import numpy as np
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    from conversion._exporter._onnx_utils import OnnxOptimizer

    initializers = [
        numpy_helper.from_array(np.array(scale, np.float32), "s"),
        numpy_helper.from_array(np.array(0, np.int8), "zp"),
        numpy_helper.from_array(np.array(0.0, np.float32), "low"),
        numpy_helper.from_array(np.array(1.0, np.float32), "high"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["x", "s", "zp"], ["q"]),
        helper.make_node("DequantizeLinear", ["q", "s", "zp"], ["d"]),
        helper.make_node("Clip", ["d", "low", "high"], ["gate"]),
        helper.make_node("Mul", ["gate", "x"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "relu1",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 300])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 300])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)], ir_version=9)
    optimized = OnnxOptimizer(model).optimize(passes=["qdq_relu_clip_to_quantize_range"])
    assert "Clip" not in [node.op_type for node in optimized.graph.node]

    x = np.linspace(-1.5, 1.5, 300, dtype=np.float32)[None]
    codes = np.clip(np.rint(x / scale), -128, 127)
    expected = np.rint(np.clip(codes * scale, 0.0, 1.0) / scale) * scale * x
    for level in (ort.GraphOptimizationLevel.ORT_DISABLE_ALL, ort.GraphOptimizationLevel.ORT_ENABLE_BASIC):
        options = ort.SessionOptions()
        options.graph_optimization_level = level
        session = ort.InferenceSession(optimized.SerializeToString(), options, providers=["CPUExecutionProvider"])
        np.testing.assert_allclose(session.run(None, {"x": x})[0], expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("float_type", ["FLOAT16", "FLOAT"])  # FP16 model, or one that stays FP32 inside
def test_qc_workaround_nv12_qdq_input(float_type):
    """The centered uint8 NV12 input becomes DequantizeLinear and a Cast to the model's float type."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    from conversion._exporter._onnx_utils import OnnxOptimizer

    elem_type = getattr(TensorProto, float_type)
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    initializers = [
        numpy_helper.from_array(np.array(128, dtype), "zp"),
        numpy_helper.from_array(np.array(1 / 255, dtype), "scale"),
    ]
    nodes = [
        helper.make_node("Cast", ["x"], ["xf"], to=elem_type),
        helper.make_node("Sub", ["xf", "zp"], ["centered"]),
        helper.make_node("Mul", ["centered", "scale"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "nv12_input",
        [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 256])],
        [helper.make_tensor_value_info("y", elem_type, [1, 256])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)], ir_version=9)
    optimized = OnnxOptimizer(model).optimize(passes=["qc_workaround_nv12_qdq"])
    assert [node.op_type for node in optimized.graph.node] == ["DequantizeLinear", "Cast"]
    onnx.checker.check_model(optimized, full_check=True)

    x = np.arange(256, dtype=np.uint8)[None]
    session = ort.InferenceSession(optimized.SerializeToString(), providers=["CPUExecutionProvider"])
    y = session.run(None, {"x": x})[0]
    assert y.dtype == dtype
    np.testing.assert_allclose(y, ((x.astype(np.float32) - 128) / 255).astype(dtype), rtol=0, atol=1e-3)


def test_convert_to_fp16_preserving_qdq():
    """Non-quantized convs become FP16 while QDQ spans (including fan-out residual skips) stay unbroken FP32."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    from conversion._exporter._onnx_utils import OnnxOptimizer, convert_to_fp16_preserving_qdq

    rng = np.random.default_rng(0)
    # Dyadic x and w_pre make FP16 pre_conv exact, avoiding rounding ties before q0.
    w_pre = (rng.integers(-4, 5, size=(4, 4, 1, 1)) / 8).astype(np.float32)
    w_q = rng.normal(scale=0.2, size=(4, 4, 3, 3)).astype(np.float32)
    w_scale = (np.abs(w_q).reshape(4, -1).max(axis=1) / 127).astype(np.float32)
    b_q = rng.normal(scale=0.05, size=4).astype(np.float32)
    w_post = rng.normal(scale=0.2, size=(4, 4, 1, 1)).astype(np.float32)

    initializers = [
        numpy_helper.from_array(w_pre, "w_pre"),
        numpy_helper.from_array(w_q, "w_q"),
        numpy_helper.from_array(w_scale, "w_scale"),
        numpy_helper.from_array(np.zeros(4, np.int8), "w_zp"),
        numpy_helper.from_array(b_q, "b_q"),
        numpy_helper.from_array(w_post, "w_post"),
        numpy_helper.from_array(np.array(0.02, np.float32), "s_in"),
        numpy_helper.from_array(np.array(0, np.int8), "zp_in"),
        numpy_helper.from_array(np.array(0.02, np.float32), "s_out"),
        numpy_helper.from_array(np.array(0, np.int8), "zp_out"),
    ]
    # pre_conv (FP16) -> Q -> DQ (fan-out to q_conv + residual Add!) -> Q -> DQ -> post_conv (FP16)
    nodes = [
        helper.make_node("Conv", ["x", "w_pre"], ["h0"], name="pre_conv"),
        helper.make_node("QuantizeLinear", ["h0", "s_in", "zp_in"], ["q0"], name="q0"),
        helper.make_node("DequantizeLinear", ["q0", "s_in", "zp_in"], ["dq0"], name="dq0"),
        helper.make_node("QuantizeLinear", ["w_q", "w_scale", "w_zp"], ["wq"], axis=0, name="qw"),
        helper.make_node("DequantizeLinear", ["wq", "w_scale", "w_zp"], ["wd"], axis=0, name="dqw"),
        helper.make_node("Conv", ["dq0", "wd", "b_q"], ["c"], pads=[1, 1, 1, 1], name="q_conv"),
        helper.make_node("Add", ["dq0", "c"], ["r"], name="res_add"),
        helper.make_node("QuantizeLinear", ["r", "s_out", "zp_out"], ["q1"], name="q1"),
        helper.make_node("DequantizeLinear", ["q1", "s_out", "zp_out"], ["dq1"], name="dq1"),
        helper.make_node("Conv", ["dq1", "w_post"], ["y"], name="post_conv"),
    ]
    graph = helper.make_graph(
        nodes,
        "mixed_qdq",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 6, 6])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 6, 6])],
        initializers,
    )
    raw = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)], ir_version=9)

    # Also test after shape_inference (which adds initializers to value_info).
    inferred = onnx.shape_inference.infer_shapes(onnx.load_from_string(raw.SerializeToString()))
    mixed = convert_to_fp16_preserving_qdq(inferred)
    mixed = OnnxOptimizer(mixed).optimize(passes=["qdq_fold_conv_weights"])
    onnx.checker.check_model(mixed, full_check=True)

    inits = {i.name: i.data_type for i in mixed.graph.initializer}
    prods = {o: n for n in mixed.graph.node for o in n.output}
    convs = {n.name: n for n in mixed.graph.node if n.op_type == "Conv"}
    assert inits[convs["pre_conv"].input[1]] == TensorProto.FLOAT16
    assert inits[convs["post_conv"].input[1]] == TensorProto.FLOAT16
    assert prods[convs["q_conv"].input[0]].op_type == "DequantizeLinear"
    assert prods[convs["q_conv"].input[1]].op_type == "DequantizeLinear"
    assert inits[prods[convs["q_conv"].input[1]].input[0]] == TensorProto.INT8
    assert mixed.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT16
    assert mixed.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT16
    # Only the two span boundary casts (FP16->FP32 before q0, FP32->FP16 after dq1).
    assert sum(n.op_type == "Cast" for n in mixed.graph.node) == 2

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    x = (rng.integers(-16, 17, size=(1, 4, 6, 6)) / 16).astype(np.float32)
    ref = ort.InferenceSession(raw.SerializeToString(), opts, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    got = ort.InferenceSession(mixed.SerializeToString(), opts, providers=["CPUExecutionProvider"]).run(
        None, {"x": x.astype(np.float16)}
    )[0]
    np.testing.assert_allclose(got.astype(np.float32), ref, atol=2e-3, rtol=1e-2)
