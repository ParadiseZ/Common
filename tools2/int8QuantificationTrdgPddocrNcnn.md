# 一、Yolo 11 量化
```python
ncnnoptimize model.ncnn.param model.ncnn.bin model.ncnn.opt.param model.ncnn.opt.bin 0
listImgName.py
ncnn2table model.ncnn.opt.param model.ncnn.opt.bin imageNamelist.txt mobilenet.table mean=[0,0,0] norm=[0.0039,0.0039,0.0039] shape=[640,640,3] pixel=RGB thread=8 method=aciq
ncnn2int8 model.ncnn.opt.param model.ncnn.opt.bin ./int8/model.ncnn.param ./int8/model.ncnn.bin mobilenet.table
pnnx ./ch_PP-OCRv4_rec_infer.onnx inputshape=[1,3,48,320] inputshape2=[1,3,48,480] optlevel=0 fp16=0
pnnx ./ch_PP-OCRv4_rec_infer.pt inputshape=[1,3,48,320] inputshape2=[1,3,48,480]
```
# 二、PP-OCR → NCNN

**工具：PaddleOCR2Pytorch【python 3.7.16】、pnnx【python 3.12.8】**

以下操作在**PaddleOCR2Pytorch【项目】**下进行。

## 1、pdparams --> pth

```python
#需要训练模型
#v3
python ./converter/ch_ppocr_v3_rec_converter.py --src_model_path D:/Database/Project/ch_PP-OCRv3_rec_train
#v4
python ./converter/ch_ppocr_v4_rec_converter.py --yaml_path ./configs/rec/PP-OCRv4/ch_PP-OCRv4_rec.yml --src_model_path ch_PP-OCRv4_rec_train_dir
```

## 2、pth --> pt

```python
#v3
python ./pth_to_ptv3.py --pth_path ./ch_ptocr_v3_rec_infer.pth --output_path ./ch_ptocr_v3_rec_infer.pt --out_channels 6625
#v4
python ./pth_to_pt.py
```

### pth_to_ptv3.py

```python
import argparse
import os
import sys
import torch
import numpy as np

# Add the project root directory to sys.path to find 'pytorchocr'
# Assumes pth_to_ptv3.py is in the project root and pytorchocr is a subdirectory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pytorchocr.base_ocr_v20 import BaseOCRV20

def get_out_channels_from_pth(pth_file_path):
    """
    Infers out_channels from the .pth file by looking for the final classification layer's weights/bias.
    This typically corresponds to 'head.ctc_head.fc.bias' or 'head.ctc_head.fc.weight'.
    """
    state_dict = torch.load(pth_file_path, map_location=torch.device('cpu'))

    # Potential keys for the final layer of CTCHead
    # Bias shape directly gives out_channels. Weight shape[0] also gives out_channels.
    potential_bias_key_suffix = 'head.ctc_head.fc.bias'
    potential_weight_key_suffix = 'head.ctc_head.fc.weight'

    for key in state_dict.keys():
        if key.endswith(potential_bias_key_suffix):
            return state_dict[key].shape[0]
        if key.endswith(potential_weight_key_suffix):
            return state_dict[key].shape[0]

    raise ValueError(
        f"Could not automatically infer out_channels from '{pth_file_path}'. "
        f"Ensure the model's final classification layer (e.g., ending with '{potential_bias_key_suffix}' or '{potential_weight_key_suffix}') "
        f"is present in the state_dict, or provide --out_channels manually."
    )

def main():
    parser = argparse.ArgumentParser(description="Convert .pth PyTorch model to .pt (TorchScript) model for PNNX.")
    parser.add_argument("--pth_path", type=str, required=True, help="Path to the input .pth model file.")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save the output .pt TorchScript model.")
    parser.add_argument("--out_channels", type=int, default=None,
                        help="Number of output channels (classes) for the model's head. "
                             "If not provided, the script will try to infer it from the .pth file.")
    parser.add_argument("--input_height", type=int, default=48, help="Input image height for the model (default: 48 for PP-OCRv3 Rec). ")
    parser.add_argument("--input_width", type=int, default=320, help="Input image width for the model (default: 320 for PP-OCRv3 Rec). ")

    args = parser.parse_args()

    if args.out_channels is None:
        try:
            out_channels = get_out_channels_from_pth(args.pth_path)
            print(f"Successfully inferred out_channels: {out_channels}")
        except ValueError as e:
            print(f"Error: {e}")
            print("Please specify the --out_channels argument.")
            sys.exit(1)
    else:
        out_channels = args.out_channels
        print(f"Using provided out_channels: {out_channels}")

    # Model configuration for PP-OCRv3 Recognition (CRNN with SVTR Neck)
    # This configuration MUST match the one used to generate the .pth file.
    cfg = {
        'model_type': 'rec',
        'algorithm': 'CRNN', # BaseOCRV20 determines specific model from Backbone/Neck names
        'Transform': None,
        'Backbone': {
            'name': 'MobileNetV1Enhance',
            'scale': 0.5,
            'last_conv_stride': [1, 2],
            'last_pool_type': 'avg'
        },
        'Neck': {
            'name': 'SequenceEncoder',
            'encoder_type': 'svtr', # Specific to PP-OCRv3
            'dims': 64,
            'depth': 2,
            'hidden_dims': 120,
            'use_guide': True
        },
        'Head': {
            'name': 'CTCHead',
            'fc_decay': 2e-05,
            # out_channels will be set here from inferred or provided value
        }
    }

    #cfg['Head']['out_channels'] = out_channels // This line will be removed

    print("Initializing PyTorch model structure...")
    # BaseOCRV20 constructor uses `out_channels` from kwargs for RecModel's CTCHead.
    model_wrapper = BaseOCRV20(config=cfg, out_channels=out_channels)
    pytorch_model = model_wrapper.net

    print(f"Loading weights from: {args.pth_path}")
    state_dict = torch.load(args.pth_path, map_location=torch.device('cpu'))

    # Remove 'module.' prefix if model was saved using DataParallel
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v

    pytorch_model.load_state_dict(new_state_dict)
    pytorch_model.eval()
    print("Weights loaded successfully into the model.")

    # Create a dummy input tensor for tracing
    dummy_input = torch.randn(1, 3, args.input_height, args.input_width)
    print(f"Using dummy input of shape: {list(dummy_input.shape)}")

    print("Tracing the model with torch.jit.trace...")
    try:
        # Ensure the model is on CPU for tracing if it was moved to GPU during init
        pytorch_model.cpu()
        traced_script_module = torch.jit.trace(pytorch_model, dummy_input.cpu())
    except Exception as e:
        print(f"Error during torch.jit.trace: {e}")
        print("This can happen if the model architecture defined in the script \n"
              "does not perfectly match the one used to create the .pth file, \n"
              "or if the dummy input shape is incompatible.")
        sys.exit(1)

    print("Model traced successfully.")

    # Save the TorchScript model
    traced_script_module.save(args.output_path)
    print(f"TorchScript model saved to: {args.output_path}")
    print("Conversion to .pt format complete.")

if __name__ == '__main__':
    # Example of how to run from command line:
    # python pth_to_ptv3.py --pth_path ./ch_ptocr_v3_rec_infer.pth --output_path ./ch_ptocr_v3_rec_infer.pt
    # If out_channels cannot be inferred:
    # python pth_to_ptv3.py --pth_path ./model.pth --output_path ./model.pt --out_channels 6625
    from collections import OrderedDict # Added for new_state_dict, ensure it's imported if not already
    main()
```

### pth_to_ptv4.py

```Python
import torch
from pytorchocr.base_ocr_v20 import BaseOCRV20
import yaml
import os

# Function to load configuration from YAML file
def load_config_from_yaml(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def main():
    # Define paths relative to the script or project root
    # Assuming the script is run from the project root d:\Database\Project\PaddleOCR2Pytorch
    project_root = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(project_root, 'configs/rec/PP-OCRv4/ch_PP-OCRv4_rec.yml')
    weights_path = os.path.join(project_root, 'ch_ptocr_v4_rec_infer.pth')
    output_pt_path = os.path.join(project_root, "ch_ptocr_v4_rec_infer.pt")

    # Load configuration from YAML
    # Check if config file exists
    if not os.path.exists(config_path):
        print(f"Error: Config file not found at {os.path.abspath(config_path)}")
        return
    full_config = load_config_from_yaml(config_path)

    # Extract character_dict_path and use_space_char from Global config
    global_config = full_config.get('Global', {})
    character_dict_path_rel = global_config.get('character_dict_path', 'ppocr/utils/ppocr_keys_v1.txt') # Default if not found
    use_space_char = global_config.get('use_space_char', True)

    # Construct absolute path for character_dict_path
    # Assuming character_dict_path is relative to the project root or a standard location within pytorchocr
    # For this example, let's assume it's relative to the project root if not absolute
    if not os.path.isabs(character_dict_path_rel):
        # Try to construct path relative to where common dicts might be, or project root
        # This part might need adjustment based on actual dict file location in PaddleOCR structure
        # A common pattern is 'ppocr/utils/char_dict.txt'
        # For PP-OCRv4, it's often 'ppocr/utils/ppocr_keys_v1.txt'
        # Let's assume it's relative to the project root for now if not found in a 'ppocr/utils' style path
        potential_dict_path = os.path.join(project_root, character_dict_path_rel)
        if not os.path.exists(potential_dict_path):
            # Fallback or error if dict path is crucial and not found
            # Try another common location if specific to this model series
            # Example: 'pytorchocr/utils/dict/chinese_cht_dict.txt' for some models
            # For ch_PP-OCRv4_rec.yml, the dict is 'ppocr/utils/ppocr_keys_v1.txt'
            # We need to ensure this path is correct relative to where the script expects it or where it's stored.
            # The config itself might store it like './ppocr/utils/ppocr_keys_v1.txt'
            # Let's assume the path in YAML is relative to the config file's directory or project root.
            # If config_path is './configs/rec/PP-OCRv4/ch_PP-OCRv4_rec.yml'
            # and character_dict_path is 'ppocr/utils/ppocr_keys_v1.txt'
            # then the path could be project_root + 'ppocr/utils/ppocr_keys_v1.txt'
            character_dict_path = os.path.join(os.path.dirname(config_path), '..', '..', '..', character_dict_path_rel) # Adjust based on actual structure
            character_dict_path = os.path.normpath(character_dict_path)
            if not os.path.exists(character_dict_path):
                 # Try direct relative path from project root as specified in default
                character_dict_path = os.path.join(project_root, character_dict_path_rel)
                if not os.path.exists(character_dict_path):
                    print(f"Error: Character dictionary file not found at {character_dict_path} or {potential_dict_path}")
                    return
        else:
            character_dict_path = potential_dict_path
    else:
        character_dict_path = character_dict_path_rel

    if not os.path.exists(character_dict_path):
        print(f"Error: Character dictionary file not found at {os.path.abspath(character_dict_path)}")
        return

    # Read character dictionary and calculate out_channels
    with open(character_dict_path, 'r', encoding='utf-8') as f:
        characters = [line.strip() for line in f]
    num_characters = len(characters)

    # out_channels = num_characters + 1 (for blank) + (1 if use_space_char else 0)
    # For CTC head, it's num_classes (chars + space if used) + 1 (blank)
    # If use_space_char is true, space is already in the dict or handled by the model structure
    # The 'out_channels' in config usually means num_classes + 1 (blank)
    # Let's verify how ppocr_keys_v1.txt handles space. It includes space.
    out_channels = num_characters + 2 # +1 for blank token, +1 to match checkpoint expectation
    # If use_space_char is true and space is NOT in dict, then it would be num_characters + 1 (space) + 1 (blank)
    # But ppocr_keys_v1.txt includes space, so num_characters already accounts for it if use_space_char is true.

    # Get Architecture config
    arch_config = full_config['Architecture']
    # Update out_channels_list in Head config
    if 'Head' in arch_config and isinstance(arch_config['Head'], dict):
        # The head class (e.g., MultiHead, or specific heads like CTCHead) expects out_channels_list
        arch_config['Head']['out_channels_list'] = {'CTCLabelDecode': out_channels}
        # model_type is already part of arch_config as arch_config is full_config['Architecture']
    else:
        print("Error: 'Head' configuration is missing or not a dictionary in Architecture.")
        return

    # Initialize the model using the modified Architecture configuration
    model = BaseOCRV20(arch_config)

    # Check if weights file exists
    if not os.path.exists(weights_path):
        print(f"Error: Weights file not found at {os.path.abspath(weights_path)}")
        return
    # Load the pre-trained weights
    state_dict = torch.load(weights_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.net.eval()

    # Create a dummy input with the specified dimensions (1, 3, 48, 320)
    dummy_input = torch.randn(1, 3, 48, 320)

    # Trace the model
    try:
        traced_script_module = torch.jit.trace(model.net, dummy_input)
    except Exception as e:
        print(f"Error during model tracing: {e}")
        print("Please ensure the model architecture defined in the YAML matches the weights and is compatible with TorchScript tracing.")
        return

    # Save the traced model
    try:
        traced_script_module.save(output_pt_path)
        print(f"转换完成，已保存为 {os.path.abspath(output_pt_path)}")
    except Exception as e:
        print(f"Error saving traced model: {e}")

if __name__ == '__main__':
    main()
```

## 3、pt --> ncnn【pnnx 环境中进行】

```python
pnnx ./ch_ptocr_v3_rec_infer.pt inputshape=[1,3,48,320] inputshape2=[1,3,48,480] optlevel=2 fp16=1
pnnx ./pp_ptocr_v5_rec_infer.pt inputshape=[1,3,32,320] inputshape2=[1,3,32,480]
#optlevel=2 fp16=1
```

# 三、PadddleOCR 训练数据集准备（尝试 v4 失败）

## 数据集准备

- 项目[TextRecognitionDataGenerator](https://github.com/Belval/TextRecognitionDataGenerator)
- 生成中文命令

```python
trdg -dt ./trdg/dicts/cn.txt -l cn -c 2 -r -w 25 -r -f 48 -t 8 -e png -b 0  -na 2 -tc "#FF0000,#00FFFF" -sw 0
#帮助命令
trdg -h
```

- 数据集格式
  PaddleOCR-release-2.10/tain_data
- 标签格式(\t notpad++扩展符号)
  001.png\t 你说什么

## 训练环境准备

- [PaddleOCR-release-2.10](https://github.com/PaddlePaddle/PaddleOCR/tree/release/2.10)。release 分支更稳定。
- Python=3.12.8
- [PaddlePaddle-release-2.6](https://github.com/PaddlePaddle/Paddle/tree/release/2.6)。release 分支更稳定。

## 配置文件准备

v4：PaddleOCR-release-2.10/configs/rec/PP-OCRv4/ch_PP-OCRv4_rec.yml

- 注意是否使用 GPU

## 开始训练

```python
#单卡训练（训练周期长，不建议）
python tools/train.py -c configs/rec/PP-OCRv3/ch_PP-OCRv4_rec.yml -o Global.pretrained_model=./pretrain_models/ch_PP-OCRv4_rec_train/student
```
