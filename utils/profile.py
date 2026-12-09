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

# Part of the code is taken from MCUNet: https://github.com/mit-han-lab/mcunet/blob/master/mcunet/utils/pytorch_utils.py
import copy
import logging
import os
from tempfile import TemporaryDirectory

import torch
import torch.nn as nn
from torchprofile import profile_macs

from code_generator.CodeGenerator import CodeGenerator
from code_generator.GeneralMemoryScheduler import GeneralMemoryScheduler
from code_generator.InputResizer import PatchResizer
from code_generator.JsonParser import JsonParser
from code_generator.PatchBasedUtil import getPatchParams
from code_generator.TfliteConvertor import TfliteConvertor
from tinynas.mcunet.utils.net_config_adjusted import (
    get_network_config_with_activation_shape,
)
from utils.common import get_net_device, rm_bn, rm_bn_from_net

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def profile_config(model, config, resolution):
    model.set_active_subnet(
        wid=config["wid"], ks=config["ks"], e=config["e"], d=config["d"]
    )
    subnet = model.get_active_subnet(preserve_weight=False)
    # Changed: in_channels instead of 3
    data_shape = (1,
                  subnet.first_conv.in_channels, resolution, resolution)
    sram, flash = profile_tinyengine_new(subnet, resolution)
    flops = count_net_flops(subnet, data_shape)

    return sram, flash, flops

# Changed: same here
def profile_tinyengine_new(model, res=224):
    data_shape = (1, model.first_conv.in_channels, res, res)
    from code_generator.GeneralMemoryScheduler import GeneralMemoryScheduler

    cfg = get_network_config_with_activation_shape(
        model, device="cpu", data_shape=data_shape
    )

    pickle_parser = JsonParser(cfg)
    pickle_parser.loadPickleModel()
    layer = pickle_parser.layer

    use_inplace = True
    memory_scheduler = GeneralMemoryScheduler(
        layer,
        tflite_op=False,
        dummy_address=False,
        outputTables=[],
        inplace=use_inplace,
        mem_visual_path=None,
        VisaulizeTrainable=False,
    )

    memory_scheduler.allocateMemory()

    sram, flash = memory_scheduler.profileResult()

    return sram, flash


def profile_tinyengine_without_code(tflite_path):
    use_inplace = True

    tf_convertor = TfliteConvertor(tflite_path)
    tf_convertor.parseOperatorInfo()
    layer = tf_convertor.layer

    memory_scheduler = GeneralMemoryScheduler(
        layer,
        False,
        False,
        outputTables=[],
        inplace=use_inplace,
        mem_visual_path=None,
        VisaulizeTrainable=False,
    )

    memory_scheduler.allocateMemory()

    sram, flash = memory_scheduler.profileResult()

    return sram, flash


def profile_tinyengine_with_code(
    tflite_path,
    life_cycle_path=None,
):
    use_inplace = True

    with TemporaryDirectory() as WORKING_DIR:
        if life_cycle_path is None:
            schedule_image_path = os.path.join(WORKING_DIR, "schedule.png")
        else:
            schedule_image_path = life_cycle_path

        tf_convertor = TfliteConvertor(tflite_path)
        tf_convertor.parseOperatorInfo()
        layer = tf_convertor.layer
        outTable = []
        VisaulizeTrainable = False  # disable for code gen
        memory_scheduler = GeneralMemoryScheduler(
            layer,
            False,
            False,
            outputTables=outTable,
            inplace=use_inplace,
            mem_visual_path=schedule_image_path,
            VisaulizeTrainable=VisaulizeTrainable,
        )
        memory_scheduler.USE_INPLACE = use_inplace
        memory_scheduler.allocateMemory()

        outTable = (
            tf_convertor.outputTables if hasattr(tf_convertor, "outputTables") else []
        )
        code_generator = CodeGenerator(
            memsche=memory_scheduler,
            inplace=memory_scheduler.USE_INPLACE,
            unsigned_input=False,
            patch_params=None,
            FP_output=False,
            profile_mode=False,
            fp_requantize=True,
            tflite_op=False,
            dummy_address=False,
            outputTables=outTable,
        )
        # set detection outputs before codegen if any
        code_generator.codeGeneration()

        sram_i_guees = memory_scheduler.buffers["input_output"]
        sram, flash = memory_scheduler.profileResult()
        # codegen_flash = (
        #     code_generator.MemSche.flash
        # )  # NOTE: this is the same as the flash value above

        return sram_i_guees, sram, flash


def count_parameters(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def count_net_flops(model, data_shape):
    model = copy.deepcopy(model)
    rm_bn_from_net(model)
    total_macs = profile_macs(model, torch.randn(*data_shape).to(get_net_device(model)))
    del model
    return 2 * total_macs  # FLOPS == 2 * MACS
