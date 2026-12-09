# ----------------------------------------------------------------------
# Project: TinyEngine
# Title:   CodegenUtilTFlite.py
#
# Reference papers:
#  - MCUNet: Tiny Deep Learning on IoT Device, NeurIPS 2020
#  - MCUNetV2: Memory-Efficient Patch-based Inference for Tiny Deep Learning, NeurIPS 2021
#  - MCUNetV3: On-Device Training Under 256KB Memory, NeurIPS 2022
# Contact authors:
#  - Wei-Ming Chen, wmchen@mit.edu
#  - Wei-Chen Wang, wweichen@mit.edu
#  - Ji Lin, jilin@mit.edu
#  - Ligeng Zhu, ligeng@mit.edu
#  - Song Han, songhan@mit.edu
#
# Target ISA:  ARMv7E-M
# ----------------------------------------------------------------------

# taken from the supplementary code and debugged

import json
import math
import pickle

import numpy as np


class MockTensor:
    """A dummy tensor object to satisfy the scheduler's memory allocation lookups."""

    def __init__(self, graph_idx, tensor_length):
        self.graph_idx = str(graph_idx)
        self.allocator_idx = None
        self._len = int(tensor_length)
        self.buffer_name = "buffer0"
        self.buffer_address = None

    def len(self):
        return self._len


class LayerNode:
    """Wrapper to provide the attributes expected by GeneralMemoryScheduler."""

    def __init__(self, params):
        self.params = params

        out_len = (
            params.get("output_h", 1)
            * params.get("output_w", 1)
            * params.get("output_c", 1)
        )

        out_idx = params.get("output_idx", 0)
        self.output_tensors = [MockTensor(out_idx, out_len)]

        in1_len = (
            params.get("input_h", 1)
            * params.get("input_w", 1)
            * params.get("input_c", 1)
        )
        in1_idx = params.get("input_idx", 0)
        self.input_tensors = [MockTensor(in1_idx, in1_len)]

        if "input2_idx" in params:
            in2_len = (
                params.get("input2_h", 1)
                * params.get("input2_w", 1)
                * params.get("input2_c", 1)
            )
            in2_idx = params.get("input2_idx", 0)
            self.input_tensors.append(MockTensor(in2_idx, in2_len))

        # --- Profiling Metrics Calculations ---
        op = params.get("op", "")
        out_c = params.get("output_c", 1)
        in_c = params.get("input_c", 1)
        k_h = params.get("kernel_h", 1)
        k_w = params.get("kernel_w", 1)

        self._activation_size = out_len

        if op == "DEPTHWISE_CONV_2D":
            self._weights_size = out_c * k_h * k_w
            self._macs = self._activation_size * k_h * k_w
            self._sbuf_size = 0
        elif op == "CONV_2D":
            self._weights_size = out_c * in_c * k_h * k_w
            self._macs = self._activation_size * in_c * k_h * k_w
            self._sbuf_size = 2 * in_c * k_h * k_w if k_h > 1 else 0
        else:
            self._weights_size = 0
            self._macs = 0
            self._sbuf_size = 0

        self._bias_size = out_c * 4
        self._scale_size = out_c * 4
        self._kbuf_size = 0

    def get_macs(self):
        return self._macs

    def get_activation_size(self):
        return self._activation_size

    def get_scale_size(self):
        return self._scale_size

    def get_sbuf_size(self):
        return self._sbuf_size

    def get_kbuf_size(self):
        return self._kbuf_size

    def get_weights_size(self):
        return self._weights_size

    def get_bias_size(self):
        return self._bias_size

    def get_layer_info(self):
        return {"op": self.params.get("op", "UNKNOWN")}


class JsonParser(object):
    def __init__(self, data):
        self.layer = []
        assert isinstance(data, (dict, str))
        if isinstance(data, dict):  # already loaded
            self.data = data
        else:
            assert data.endswith(".json") or data.endswith(".pkl")
            if data.endswith(".pkl"):  # pickle file
                with open(data, "rb") as f:
                    self.data = pickle.load(f)
            else:  # json file
                with open(data) as f:
                    self.data = json.load(f)

    def loadPickleModel(self):
        self.__loadFirstConv()
        self.__loadBlocks()
        self.__loadFeatureMix()
        self.__loadClassifier()

    def allocateMemory(self):
        pass

    def __loadFirstConv(self):
        layer_info = self.data["first_conv"]
        self.layer.append(LayerNode(self.__convert_covolutions(layer_info)))

    previousblock_lastlayer = 0

    def __loadBlocks(self):
        for i in range(len(self.data["blocks"])):
            if self.data["blocks"][i]["pointwise1"] != None:
                layer_info = self.data["blocks"][i]["pointwise1"]
                self.layer.append(LayerNode(self.__convert_covolutions(layer_info)))
            if self.data["blocks"][i]["depthwise"] != None:
                layer_info = self.data["blocks"][i]["depthwise"]
                self.layer.append(LayerNode(self.__convert_covolutions(layer_info)))
            if self.data["blocks"][i]["pointwise2"] != None:
                layer_info = self.data["blocks"][i]["pointwise2"]
                self.layer.append(LayerNode(self.__convert_covolutions(layer_info)))
            if self.data["blocks"][i]["residual"] != None:
                layer_info = self.data["blocks"][i]["residual"]
                self.layer.append(LayerNode(self.__convert_ADD(layer_info)))
                pass

            self.previousblock_lastlayer = len(self.layer) - 1
        pass

    def __convert_covolutions(self, layer_info):
        input_idx = len(self.layer) - 1
        output_idx = len(self.layer)
        # In case no params
        input_type = None
        weight_value_reorder = None
        bias = None
        input_zero_point = None
        output_zero_point = None
        input_scale = None
        output_scale = None
        weight_scale = None
        multiplier = None
        shift = None
        # If params
        if "params" in layer_info:
            params = layer_info["params"]

            bias = params["bias"]
            bias = bias.astype(int)
            weight_value = params["weight"]
            if layer_info["depthwise"]:
                weight_value_reorder = np.einsum("iohw->ohwi", weight_value)
            else:
                weight_value_reorder = np.einsum("iohw->ihwo", weight_value)

            input_zero_point = int(params["x_zero"])
            output_zero_point = int(params["y_zero"])
            input_scale = params["x_scale"]
            weight_scale = params["w_scales"]
            output_scale = params["y_scale"]

            effective_scale = (
                np.double(input_scale)
                * np.double(weight_scale)
                / np.double(output_scale)
            )

            # quantized inference, used for requantize
            multiplier, shift = self.__getMultiplierShift(effective_scale)

        if layer_info["depthwise"]:
            op = "DEPTHWISE_CONV_2D"
        else:
            op = "CONV_2D"

        params = {
            # operator
            "op": op,
            # conv
            "kernel_h": layer_info["kernel_size"],
            "kernel_w": layer_info["kernel_size"],
            "padding": math.floor(layer_info["kernel_size"] / 2),
            "stride_h": layer_info["stride"],
            "stride_w": layer_info["stride"],
            # tensor
            "input_idx": input_idx,
            "output_idx": output_idx,
            "input_dim": 3,
            "output_dim": 3,
            "input_h": layer_info["in_shape"],
            "input_w": layer_info["in_shape"],
            "input_c": layer_info["in_channel"],
            "output_h": layer_info["out_shape"],
            "output_w": layer_info["out_shape"],
            "output_c": layer_info["out_channel"],
            "input_dtype": "int8" if input_type is None else input_type,
            # trainable parameters
            "weight_value": weight_value_reorder,
            "bias": bias,
            "input_zero_point": input_zero_point,
            "output_zero_point": output_zero_point,
            "input_scale": input_scale,
            "output_scale": output_scale,
            "weight_scale": weight_scale,
            # quantized infernece
            "multiplier": multiplier,
            "shift": shift,
        }

        return params

    def __convert_ADD(self, layer_info):
        input_idx = len(self.layer) - 1
        input2_idx = self.previousblock_lastlayer
        output_idx = len(self.layer)
        # Incase no params
        input_type = None
        weight_value = None
        input_zero_point = None
        input2_zero_point = None
        output_zero_point = None
        input_scale = None
        input2_scale = None
        output_scale = None

        left_shift = None
        input_multiplier = None
        input_shift = None
        input2_multiplier = None
        input2_shift = None
        output_multiplier = None
        output_shift = None

        op = "ADD"

        if "params" in layer_info:
            params = layer_info["params"]

            prev_layer_params = self.layer[-1].params
            input_scale = prev_layer_params["output_scale"]
            input_zero_point = int(prev_layer_params["output_zero_point"])
            output_zero_point = int(params["y_zero"])
            output_scale = params["y_scale"]
            input2_zero_point = int(params["x_zero"])
            input2_scale = params["x_scale"]

            # get multipliers and shifts
            (
                left_shift,
                input_multiplier,
                input_shift,
                input2_multiplier,
                input2_shift,
                output_multiplier,
                output_shift,
            ) = self.__getADDMultiplierShift(input_scale, input2_scale, output_scale)

        params = {
            # operator
            "op": op,
            # tensor
            "input_idx": input_idx,
            "input2_idx": input2_idx,
            "output_idx": output_idx,
            "input_h": layer_info["in_shape"],
            "input_w": layer_info["in_shape"],
            "input_c": layer_info["in_channel"],
            "input2_h": layer_info["in_shape"],
            "input2_w": layer_info["in_shape"],
            "input2_c": layer_info["in_channel"],
            "input_dim": 3,
            "input2_dim": 3,
            "output_dim": 3,
            "output_h": layer_info["in_shape"],
            "output_w": layer_info["in_shape"],
            "output_c": layer_info["in_channel"],
            "input_dtype": "int8" if input_type is None else input_type,
            # trainable parameters
            "input_zero_point": input_zero_point,
            "input2_zero_point": input2_zero_point,
            "output_zero_point": output_zero_point,
            "input_scale": input_scale,
            "input2_scale": input2_scale,
            "output_scale": output_scale,
            # quantized infernece
            "left_shift": left_shift,
            "input_multiplier": input_multiplier,
            "input2_multiplier": input2_multiplier,
            "input_shift": input_shift,
            "input2_shift": input2_shift,
            "output_multiplier": output_multiplier,
            "output_shift": output_shift,
        }
        return params

    def __convert_Classifier(self, layer_info):
        """ADD a pool layer first"""
        input_idx = len(self.layer) - 1
        output_idx = len(self.layer)
        # Incase no params
        input_type = None
        input_zero_point = None
        output_zero_point = None
        input_scale = None
        output_scale = None

        op = "AVERAGE_POOL_2D"

        previousLayer = self.layer[-1].params

        pool_params = {
            # operator
            "op": op,
            # pool parameters
            "filter_h": previousLayer["output_h"],
            "filter_w": previousLayer["output_w"],
            "stride_h": previousLayer["output_h"],
            "stride_w": previousLayer["output_w"],
            "pad_h": 0,
            "pad_w": 0,
            # tensor
            "input_idx": input_idx,
            "output_idx": output_idx,
            "input_h": previousLayer["output_h"],
            "input_w": previousLayer["output_w"],
            "input_c": previousLayer["output_c"],
            "input_dim": 3,
            "output_dim": 3,
            "output_h": 1,
            "output_w": 1,
            "output_c": layer_info["in_channel"],
            "input_dtype": "int8" if input_type is None else input_type,
            # trainable parameters
            "input_zero_point": input_zero_point,
            "output_zero_point": output_zero_point,
            "input_scale": input_scale,
            "output_scale": output_scale,
            # quantized infernece
        }

        # Parse the PW conv
        input_idx = len(self.layer)
        output_idx = len(self.layer) + 1
        # Incase no params
        input_type = None
        weight_value = None
        bias = None
        input_zero_point = None
        output_zero_point = None
        input_scale = None
        output_scale = None
        weight_scale = None
        multiplier = None
        shift = None
        if "params" in layer_info:
            params = layer_info["params"]

            bias = params["bias"]
            bias = bias.astype(int)
            weight_value = params["weight"]
            input_zero_point = int(params["x_zero"])
            output_zero_point = int(params["y_zero"])
            input_scale = params["x_scale"]
            weight_scale = params["w_scales"]
            output_scale = params["y_scale"]

            effective_scale = (
                np.double(input_scale)
                * np.double(weight_scale)
                / np.double(output_scale)
            )
            # since we use point-wise conv for classifier
            eff_arr = [effective_scale for i in range(layer_info["out_channel"])]

            # quantized inference, used for requantize
            multiplier, shift = self.__getMultiplierShift(eff_arr)

        op = "CONV_2D"

        conv_params = {
            # operator
            "op": op,
            # conv
            "kernel_h": 1,
            "kernel_w": 1,
            "padding": 0,
            "stride_h": 1,
            "stride_w": 1,
            # tensor
            "input_idx": input_idx,
            "output_idx": output_idx,
            "input_dim": 3,
            "output_dim": 3,
            "input_h": 1,
            "input_w": 1,
            "input_c": layer_info["in_channel"],
            "output_h": 1,
            "output_w": 1,
            "output_c": layer_info["out_channel"],
            "input_dtype": "int8" if input_type is None else input_type,
            # trainable parameters
            "weight_value": weight_value,
            "bias": bias,
            "input_zero_point": input_zero_point,
            "output_zero_point": output_zero_point,
            "input_scale": input_scale,
            "output_scale": output_scale,
            "weight_scale": weight_scale,
            # quantized infernece
            "multiplier": multiplier,
            "shift": shift,
        }

        return pool_params, conv_params

    def __loadFeatureMix(self):
        if self.data["feature_mix"] != None:
            layer_info = self.data["feature_mix"]
            self.layer.append(LayerNode(self.__convert_covolutions(layer_info)))

    def __loadClassifier(self):
        if self.data["classifier"] != None:
            layer_info = self.data["classifier"]
            pool_params, conv_params = self.__convert_Classifier(layer_info)
            self.layer.append(LayerNode(pool_params))
            self.layer.append(LayerNode(conv_params))

    def __getMultiplierShift(self, effective_scale):
        significand = np.zeros(len(effective_scale), dtype="int32")
        shift = np.zeros(len(effective_scale), dtype="int32")

        for i, s in enumerate(effective_scale):
            if s == 0:
                significand[i] = 0
                shift[i] = 0
            else:
                sig, shi = math.frexp(s)
                sig = int(round(sig * 2**31))

                if sig == 2**31:
                    sig /= 2
                    shi += 1
                if shi < -31:
                    shi = 0
                    sig = 0

                significand[i] = sig
                shift[i] = shi

        return significand, shift

    def __getADDMultiplierShift(self, input_scale, input2_scale, output_scale):
        left_shift = 20

        twice_max_input_scale = 2 * np.double(max(input_scale, input2_scale))
        real_input1_multiplier = np.double(input_scale / twice_max_input_scale)
        real_input2_multiplier = np.double(input2_scale / twice_max_input_scale)
        real_output_multiplier = np.double(
            twice_max_input_scale / ((1 << left_shift) * output_scale)
        )

        input_multiplier, input_shift = self.__getSigShift(real_input1_multiplier)
        input2_multiplier, input2_shift = self.__getSigShift(real_input2_multiplier)
        output_multiplier, output_shift = self.__getSigShift(real_output_multiplier)

        return (
            left_shift,
            input_multiplier,
            input_shift,
            input2_multiplier,
            input2_shift,
            output_multiplier,
            output_shift,
        )

    def __getSigShift(self, s):
        sig, shi = math.frexp(s)
        sig = int(round(sig * 2**31))
        if sig == 2**31:
            sig /= 2
            shi += 1
        if shi < -31:
            shi = 0
            sig = 0

        return sig, shi
